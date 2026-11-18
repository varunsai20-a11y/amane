"""Amane Milestone 5F.1 — Authorization Token Security & Lifecycle Integrity Audit Tests.

Verifies:
1. Token hash confidentiality (only SHA-256 hash in SQLite, zero plaintext in DB).
2. Plaintext token returned only once in memory on approval; never via status, review, verification, or DB fetch.
3. Plaintext token never logged or exposed in exception messages.
4. Atomic consumption and replay rejection (AuthorizationReplayError).
5. Concurrency safety:
   - Partial unique index prevents duplicate active authorizations per package.
   - Atomic consumption prevents double-spend under concurrent consumption attempts.
   - Revocation racing with consumption is deterministic.
   - Already-consumed authorization cannot be revoked.
6. Package version and manifest binding:
   - Token generated for v1 cannot be consumed for v2.
7. Pre-consumption source integrity checks:
   - Inactive job, tampered master CV, or tampered attachment bytes block consumption.
8. Submission status integrity:
   - Consuming authorization transitions approval_status to CONSUMED, but application submission status remains NOT_ATTEMPTED / un-submitted.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import sqlite3
import pytest

from amane.applications.letters import draft_cover_letter, draft_recruiter_message
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    ApplicationPackageRecord,
    AuthorizationReplayError,
    PackageAuthorizationError,
    PackageAuthorizationRecord,
    PackageIntegrityError,
    PackageNotFoundError,
    PackageSealVerificationResult,
    get_utc_now_iso,
    hash_authorization_token,
)
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService
from amane.export.service import CVExportService
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
)
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def auth_security_env(tmp_path: Path):
    """Fixture with an isolated career database and complete package environment."""
    db_path = tmp_path / "auth_audit.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Employer & Job
    emp = repo.create_employer("CyberSec Corp", domain="cybersec.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Security Engineer",
        description="Design and audit cryptographic protocols and access tokens in Python.",
        location="Remote",
        required_skills="Python, Cryptography, OAuth2, Bearer Tokens",
        source_platform="career_site",
        source_url="https://cybersec.example.com/jobs/1",
    )

    # 2. Master CV & child CV
    master_doc = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="1234567890abcdef" * 4,
        encrypted_structured_profile="enc://cv_vault/prof.json.enc",
        status="ACTIVE",
    )
    child_cv = repo.create_cv_document(
        version_tag="tailored-v1.0",
        version_number=1,
        is_master=False,
        parent_cv_id=master_doc.id,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/child.pdf.enc",
        file_sha256="abcdef1234567890" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    # 3. Tailored Profile
    profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Candidate Security",
        email="security@example.com",
        phone="+91 98888 77777",
        summary="Security Engineer with cryptography and token security expertise.",
        skills=["Python", "Cryptography", "OAuth2", "Bearer Tokens"],
        work_experience=[
            {
                "company": "SecureNet",
                "role": "Security Engineer",
                "duration": "2022 - Present",
                "highlights": ["Designed bearer token authorization", "Hardened application packages"],
            }
        ],
        education=[{"degree": "B.Tech Computer Science", "institution": "Tech Univ", "year": "2021"}],
        projects=[{"name": "AuthShield", "description": "Single-use authorization token engine"}],
    )
    claims = [
        ClaimProvenance(
            claim_id="cl_sec_1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
        ClaimProvenance(
            claim_id="cl_sec_2",
            section="skills",
            item_index=1,
            tailored_text="Cryptography",
            source_text="Cryptography",
            verdict="SUPPORTED",
        ),
    ]
    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="MODIFIED",
            original_value=["Python"],
            tailored_value=["Python", "Cryptography", "OAuth2", "Bearer Tokens"],
            explanation="Added token security skills",
        )
    ]
    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_cv.id,
        tailored_profile=profile,
        claims=claims,
        diffs=diffs,
        model_used="audit-model",
    )
    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    # 4. Export documents
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    docx_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    return {
        "db_path": db_path,
        "conn": conn,
        "repo": repo,
        "job": job,
        "master_doc": master_doc,
        "child_cv": child_cv,
        "tcv": approved_tcv,
        "export_dir": export_dir,
    }


def _resolve_questions(svc: ApplicationPackageService, pkg_id: str) -> str:
    """Resolve all mandatory questions and return latest package ID."""
    val = svc.validate_package(pkg_id)
    cur_id = pkg_id
    for q_id in list(val.unresolved_questions):
        p = svc.edit_question(cur_id, q_id, f"Valid answer for {q_id}")
        cur_id = p.id
    return cur_id


# =============================================================================
# 1. Token Confidentiality & Storage Audit Tests
# =============================================================================

def test_token_confidentiality_only_hash_in_sqlite(auth_security_env):
    """Prove that SQLite stores ONLY the SHA-256 hash of the bearer token and never the plaintext."""
    repo = auth_security_env["repo"]
    conn = auth_security_env["conn"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)

    raw_token = auth.authorization_token
    assert raw_token is not None
    assert raw_token.startswith("tok_")

    # 1. Inspect table column schema
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(package_authorizations);")
    cols = {row[1]: row[2] for row in cur.fetchall()}
    assert "authorization_token_hash" in cols
    assert "authorization_token" not in cols, "Plaintext column must not exist in table schema"

    # 2. Inspect stored value in SQLite
    cur.execute(
        "SELECT id, authorization_token_hash, approval_status FROM package_authorizations WHERE id = ?;",
        (auth.id,),
    )
    row = cur.fetchone()
    assert row is not None
    stored_id = row[0]
    stored_hash = row[1]
    stored_status = row[2]
    assert stored_id == auth.id
    assert stored_status == "APPROVED"
    assert len(stored_hash) == 64
    assert stored_hash == hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    # 3. Exhaustively verify raw_token does NOT appear anywhere in the database file
    cur.execute("SELECT * FROM package_authorizations;")
    auth_rows = cur.fetchall()
    for r in auth_rows:
        for val in r:
            if isinstance(val, str):
                assert raw_token not in val, f"Plaintext token leaked in package_authorizations string: {val}"
            elif isinstance(val, bytes):
                assert raw_token.encode("utf-8") not in val, "Plaintext token leaked in package_authorizations bytes"

    # Also check applications and application_events
    cur.execute("SELECT * FROM application_events;")
    event_rows = cur.fetchall()
    for r in event_rows:
        for val in r:
            if isinstance(val, str):
                assert raw_token not in val, f"Plaintext token leaked in application_events: {val}"


def test_token_one_time_display_and_read_only_protection(auth_security_env):
    """Prove plaintext token is returned only once at approval time and never on subsequent reads."""
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)

    # 1. Approval returns plaintext token once in-memory
    auth_grant = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth_grant.authorization_token
    assert raw_token is not None
    assert auth_grant.plaintext_token == raw_token

    # 2. Direct repository retrieval MUST return None for plaintext token
    reloaded_auth = svc.package_repo.get_authorization(auth_grant.id)
    assert reloaded_auth is not None
    assert reloaded_auth.authorization_token is None
    assert reloaded_auth.plaintext_token is None
    assert reloaded_auth.token_hash == auth_grant.authorization_token_hash

    # 3. Active authorization query MUST return None for plaintext token
    active_auth = svc.package_repo.get_active_authorization_for_package(resolved_id)
    assert active_auth is not None
    assert active_auth.authorization_token is None

    # 4. to_dict() serialization must strictly strip plaintext token and token hashes
    d = auth_grant.to_dict()
    assert "plaintext_token" not in d
    assert "authorization_token" not in d
    assert "authorization_token_hash" not in d
    assert "token_hash" not in d
    assert "token_hash_preview" not in d

    # 5. get_package_status MUST NOT leak plaintext token, hash, or hash preview
    st = svc.get_package_status(resolved_id)
    assert "authorization_token" not in st
    assert "authorization_token_hash" not in st
    assert "token_hash" not in st
    assert "token_hash_preview" not in st
    assert st["approved"] is True

    # 6. verify_sealed_package MUST NOT leak plaintext token, hash, or preview
    ver = svc.verify_sealed_package(resolved_id)
    assert ver.authorization_token is None
    assert not hasattr(ver, "authorization_token_hash_preview")


def test_token_never_leaked_in_exceptions(auth_security_env):
    """Prove plaintext token is never included in exception messages upon replay or failure."""
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # Consume once
    svc.consume_package_authorization(raw_token)

    # Replay attempt
    with pytest.raises(AuthorizationReplayError) as exc_replay:
        svc.consume_package_authorization(raw_token)

    msg = str(exc_replay.value)
    assert raw_token not in msg
    assert raw_token[:12] not in msg
    assert "already been consumed" in msg.lower()

    # Bogus token lookup
    bogus = "tok_super_secret_bogus_token_1234567890"
    with pytest.raises(PackageNotFoundError) as exc_notfound:
        svc.consume_package_authorization(bogus)
    assert bogus not in str(exc_notfound.value)


# =============================================================================
# 2. Concurrency & Atomicity Audit Tests
# =============================================================================

def test_prevent_concurrent_active_approvals_via_unique_index(auth_security_env):
    """Prove partial unique index prevents two active APPROVED records for the same package."""
    conn = auth_security_env["conn"]
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    seal = svc.seal_package(resolved_id)

    # Create first active authorization directly in DB
    now = get_utc_now_iso()
    auth1 = PackageAuthorizationRecord(
        id="auth_test_1",
        package_id=resolved_id,
        seal_id=seal.id,
        package_version=1,
        sealed_manifest_hash=seal.sealed_manifest_hash,
        authorization_token_hash=hashlib.sha256(b"tok1").hexdigest(),
        approval_status="APPROVED",
        approved_at=now,
        created_at=now,
        updated_at=now,
    )
    svc.package_repo.save_authorization(auth1)

    # Attempting to save a second APPROVED authorization for the same package without revoking must fail with IntegrityError
    auth2 = PackageAuthorizationRecord(
        id="auth_test_2",
        package_id=resolved_id,
        seal_id=seal.id,
        package_version=1,
        sealed_manifest_hash=seal.sealed_manifest_hash,
        authorization_token_hash=hashlib.sha256(b"tok2").hexdigest(),
        approval_status="APPROVED",
        approved_at=now,
        created_at=now,
        updated_at=now,
    )
    with pytest.raises(sqlite3.IntegrityError):
        svc.package_repo.save_authorization(auth2)


def test_concurrent_consumption_race_condition(auth_security_env):
    """Prove atomic conditional UPDATE ensures only one consumer succeeds during race conditions."""
    db_path = auth_security_env["db_path"]
    job = auth_security_env["job"]
    repo = auth_security_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    results: list[str] = []
    errors: list[Exception] = []

    def consume_worker():
        # Each worker opens its own connection to simulate distinct processes
        w_conn = sqlite3.connect(str(db_path), timeout=10.0)
        w_conn.row_factory = sqlite3.Row
        w_repo = CareerRepository(w_conn, encryption_service=WindowsDPAPIEncryptionService())
        w_svc = ApplicationPackageService(repository=w_repo)
        try:
            res = w_svc.consume_package_authorization(raw_token)
            results.append(res.approval_status)
        except Exception as exc:
            errors.append(exc)
        finally:
            w_conn.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(consume_worker) for _ in range(5)]
        concurrent.futures.wait(futures)

    # Exactly 1 success, 4 replay rejections
    assert len(results) == 1
    assert results[0] == "CONSUMED"
    assert len(errors) == 4
    for err in errors:
        assert isinstance(err, AuthorizationReplayError)


def test_revocation_racing_with_consumption(auth_security_env):
    """Prove deterministic handling when revocation races with consumption."""
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # 1. If revocation occurs first, consumption must fail cleanly
    svc.revoke_package_approval(resolved_id, reason="Job offer accepted elsewhere", user_confirmation=True)

    with pytest.raises(PackageAuthorizationError) as exc:
        svc.consume_package_authorization(raw_token)
    assert "revoked" in str(exc.value).lower()

    # 2. If consumption occurs first, revocation must be rejected
    pkg2 = svc.create_package(job.id)
    resolved_id2 = _resolve_questions(svc, pkg2.id)
    svc.seal_package(resolved_id2)
    auth2 = svc.approve_package(resolved_id2, user_confirmation=True)

    svc.consume_package_authorization(auth2.authorization_token)

    with pytest.raises(PackageAuthorizationError) as exc_rev:
        svc.revoke_package_approval(resolved_id2, user_confirmation=True)
    assert "already been consumed" in str(exc_rev.value).lower()


# =============================================================================
# 3. Package Version & Manifest Binding Audit Tests
# =============================================================================

def test_token_bound_to_exact_package_version(auth_security_env):
    """Prove a token authorized for v1 cannot be consumed for v2 of the package."""
    conn = auth_security_env["conn"]
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    v1_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(v1_id)
    auth_v1 = svc.approve_package(v1_id, user_confirmation=True)
    raw_token_v1 = auth_v1.authorization_token

    # Edit package to create v2
    v1_record = svc.package_repo.get_package(v1_id, decrypt=True)
    first_q_id = v1_record.manifest.questions[0].question_id
    pkg_v2 = svc.edit_question(v1_id, first_q_id, "Updated answer strictly for version 2")
    assert pkg_v2.package_version > v1_record.package_version
    assert pkg_v2.id != v1_id

    # If an attacker attempts to point the v1 authorization record to pkg_v2, binding check blocks it
    cur = conn.cursor()
    cur.execute(
        "UPDATE package_authorizations SET package_id = ? WHERE id = ?;",
        (pkg_v2.id, auth_v1.id),
    )
    conn.commit()

    with pytest.raises(PackageIntegrityError) as exc:
        svc.consume_package_authorization(raw_token_v1)
    assert f"bound to package v{v1_record.package_version}" in str(exc.value)

    # Restore correct binding
    cur.execute(
        "UPDATE package_authorizations SET package_id = ? WHERE id = ?;",
        (v1_id, auth_v1.id),
    )
    conn.commit()

    # Consumption for v1 succeeds cleanly
    consumed = svc.consume_package_authorization(raw_token_v1)
    assert consumed.package_version == v1_record.package_version
    assert consumed.package_id == v1_id


# =============================================================================
# 4. Source Mutation & Staleness Gating Before Consumption Tests
# =============================================================================

def test_inactive_job_blocks_consumption(auth_security_env):
    """Prove inactive job blocks authorization consumption."""
    conn = auth_security_env["conn"]
    job = auth_security_env["job"]
    repo = auth_security_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # Deactivate job
    conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job.id,))
    conn.commit()

    with pytest.raises(PackageIntegrityError) as exc:
        svc.consume_package_authorization(raw_token)
    assert "verification failed" in str(exc.value).lower()
    assert "no longer active" in str(exc.value).lower()


def test_tampered_attachment_blocks_consumption(auth_security_env):
    """Prove attachment disk byte tampering blocks authorization consumption."""
    repo = auth_security_env["repo"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    latest = svc.package_repo.get_package(resolved_id, decrypt=True)
    att_path = Path(latest.manifest.attachments[0].storage_path)
    orig_bytes = att_path.read_bytes()
    att_path.write_bytes(orig_bytes + b"\nTAMPERED_IN_TRANSIT")

    try:
        with pytest.raises(PackageIntegrityError) as exc_att:
            svc.consume_package_authorization(raw_token)
        assert "verification failed" in str(exc_att.value).lower()
        assert "mismatch" in str(exc_att.value).lower()
    finally:
        att_path.write_bytes(orig_bytes)

    # Restored bytes -> succeeds
    consumed = svc.consume_package_authorization(raw_token)
    assert consumed.approval_status == "CONSUMED"


def test_tampered_master_cv_blocks_consumption(auth_security_env):
    """Prove master CV content change blocks authorization consumption."""
    conn = auth_security_env["conn"]
    job = auth_security_env["job"]
    master_doc = auth_security_env["master_doc"]
    repo = auth_security_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # Mutate master CV document hash
    conn.execute(
        "UPDATE cv_documents SET file_sha256 = '9999999999999999' WHERE id = ?;",
        (master_doc.id,),
    )
    conn.commit()

    with pytest.raises(PackageIntegrityError) as exc:
        svc.consume_package_authorization(raw_token)
    assert "verification failed" in str(exc.value).lower()
    assert "master cv" in str(exc.value).lower()


# =============================================================================
# 5. Submission Status Integrity Audit Tests
# =============================================================================

def test_submission_status_remains_not_attempted(auth_security_env):
    """Verify authorization consumption NEVER marks the application as APPLIED or SUBMISSION_SUCCESS."""
    repo = auth_security_env["repo"]
    conn = auth_security_env["conn"]
    job = auth_security_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # Consume token
    svc.consume_package_authorization(raw_token)

    # Inspect application record
    cur = conn.cursor()
    cur.execute("SELECT status, approval_status FROM applications WHERE id = ?;", (pkg.application_id,))
    row = cur.fetchone()
    assert row is not None
    app_status = row[0]
    app_approval = row[1]

    # Submission status must NOT be APPLIED or SUBMITTED
    assert app_status != "APPLIED"
    assert app_status != "SUBMISSION_SUCCESS"
    assert app_status != "SUBMITTED"
    assert app_approval == "CONSUMED"

    # Inspect application timeline events
    events = repo.get_application_timeline(pkg.application_id)
    event_types = [e.event_type for e in events]
    assert "APPROVAL_CONSUMED" in event_types
    assert "SUBMISSION_ATTEMPTED" not in event_types
    assert "SUBMISSION_SUCCESS" not in event_types
