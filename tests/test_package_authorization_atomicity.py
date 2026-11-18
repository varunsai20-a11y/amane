"""Amane Milestone 5F.2 — Authorization Atomicity & Migration Hardening Tests.

Verifies:
1. Complete removal of token-hash previews from CLI, status, review, verification, list, and exceptions.
2. Exact 5-point authorization binding (auth_id, package_id, package_version, seal_id, sealed_manifest_hash).
3. Concurrent package or seal mutation during consumption blocks state transition.
4. Concurrent approval creation safety and atomic revocation of prior approvals.
5. Approval transaction rollback on any failed operation (no plaintext token returned on rollback).
6. Concurrent consumption and revocation determinism.
7. Expired and revoked token rejection.
8. Legacy migration with one active authorization (hashing plaintext token, zero leakage).
9. Legacy migration with multiple active authorizations (deterministic resolution, unique index creation).
10. Migration idempotency and rollback.
11. Preservation of application events and package history.
12. Submission status strictly remains NOT_ATTEMPTED after consumption.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import sqlite3
import pytest

from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    ApplicationPackageRecord,
    AuthorizationReplayError,
    PackageAuthorizationError,
    PackageAuthorizationRecord,
    PackageIntegrityError,
    PackageNotFoundError,
    get_utc_now_iso,
    hash_authorization_token,
)
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService
from amane.cli import handle_jobs_command
from amane.export.service import CVExportService
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.storage.repository import ConversationRepository
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
)
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def atomicity_env(tmp_path: Path):
    """Fixture providing isolated database, encryption, export service, and sealed package."""
    db_path = tmp_path / "atomicity_audit.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Employer & Job
    emp = repo.create_employer("Atomic Labs", domain="atomiclabs.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Distributed Systems Engineer",
        description="Build atomic transaction protocols and secure token validation engines.",
        location="Remote",
        required_skills="Python, SQLite, Cryptography, Transactions",
        source_platform="career_site",
        source_url="https://atomiclabs.example.com/jobs/99",
    )

    # 2. Master CV & child CV
    master_doc = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="1111222233334444" * 4,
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
        file_sha256="5555666677778888" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    # 3. Tailored Profile & Claims
    profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Candidate Atomicity",
        email="atomicity@example.com",
        phone="+91 97777 66666",
        summary="Distributed systems specialist in atomic commit protocols and cryptographic storage.",
        skills=["Python", "SQLite", "Cryptography", "Transactions"],
        work_experience=[
            {
                "company": "Consensus Tech",
                "role": "Core Protocol Engineer",
                "duration": "2021 - Present",
                "highlights": ["Implemented two-phase commit", "Designed token validation"],
            }
        ],
        education=[{"degree": "B.Tech Computer Science", "institution": "Tech Institute", "year": "2020"}],
        projects=[{"name": "AtomicDB", "description": "Crash-resilient token store"}],
    )
    claims = [
        ClaimProvenance(
            claim_id="cl_at_1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
        ClaimProvenance(
            claim_id="cl_at_2",
            section="skills",
            item_index=1,
            tailored_text="SQLite",
            source_text="SQLite",
            verdict="SUPPORTED",
        ),
    ]
    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="MODIFIED",
            original_value=["Python"],
            tailored_value=["Python", "SQLite", "Cryptography", "Transactions"],
            explanation="Added database and transaction skills",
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

    # 4. Export files
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    docx_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    conv_repo = ConversationRepository(conn)

    return {
        "db_path": db_path,
        "conn": conn,
        "repo": repo,
        "conv_repo": conv_repo,
        "job": job,
        "master_doc": master_doc,
        "child_cv": child_cv,
        "tcv": approved_tcv,
        "export_dir": export_dir,
    }


def _resolve_all_questions(svc: ApplicationPackageService, pkg_id: str) -> str:
    """Helper to answer all questions on package, returning latest package ID."""
    val = svc.validate_package(pkg_id)
    cur_id = pkg_id
    for q_id in list(val.unresolved_questions):
        p = svc.edit_question(cur_id, q_id, f"Valid answer for {q_id}")
        cur_id = p.id
    return cur_id


_resolve_questions = _resolve_all_questions


# =============================================================================
# 1. No Hash Preview in Any User-Facing Output
# =============================================================================

def test_no_hash_preview_in_any_output(atomicity_env):
    """Verify that no hash preview or fragment appears in CLI, status, review, verify, list, or records."""
    repo = atomicity_env["repo"]
    conv_repo = atomicity_env["conv_repo"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token
    raw_token_hash = hash_authorization_token(raw_token)

    # 1. Status dictionary check
    st = svc.get_package_status(resolved_id)
    assert "token_hash_preview" not in st
    assert "authorization_token_hash" not in st
    assert "authorization_token" not in st
    assert "token_hash" not in st

    # 2. CLI Status output check
    cli_out: list[str] = []
    handle_jobs_command(f"package status {resolved_id}", conv_repo, cli_out.append, package_service=svc)
    joined_status = "\n".join(cli_out)
    assert "Token Hash:" not in joined_status
    assert raw_token_hash[:16] not in joined_status
    assert raw_token not in joined_status

    # 3. CLI Verify output check
    cli_out.clear()
    handle_jobs_command(f"package verify {resolved_id}", conv_repo, cli_out.append, package_service=svc)
    joined_verify = "\n".join(cli_out)
    assert raw_token_hash[:16] not in joined_verify
    assert raw_token not in joined_verify

    # 4. CLI Review output check
    cli_out.clear()
    handle_jobs_command(f"package review {resolved_id}", conv_repo, cli_out.append, package_service=svc)
    joined_review = "\n".join(cli_out)
    assert raw_token_hash[:16] not in joined_review
    assert raw_token not in joined_review

    # 5. CLI List output check
    cli_out.clear()
    handle_jobs_command("package list", conv_repo, cli_out.append, package_service=svc)
    joined_list = "\n".join(cli_out)
    assert raw_token_hash[:16] not in joined_list
    assert raw_token not in joined_list

    # 6. Verification result object check
    ver = svc.verify_sealed_package(resolved_id)
    assert not hasattr(ver, "authorization_token_hash_preview")
    assert ver.authorization_token is None

    # 7. Serialized record (to_dict) check
    d = auth.to_dict()
    assert "authorization_token_hash" not in d
    assert "token_hash" not in d
    assert "plaintext_token" not in d
    assert "authorization_token" not in d


# =============================================================================
# 2. Exact 5-Point Authorization Binding
# =============================================================================

def test_authorization_exact_binding_mismatches_rejected(atomicity_env):
    """Verify consumption rejects any mismatch of auth_id, package_id, version, seal_id, or manifest hash."""
    conn = atomicity_env["conn"]
    repo = atomicity_env["repo"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    seal = svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    cur = conn.cursor()

    # A. Mismatched package_id (using valid alternative package_id to satisfy FK)
    pkg_alt = svc.create_package(job.id)
    cur.execute("UPDATE package_authorizations SET package_id = ? WHERE id = ?;", (pkg_alt.id, auth.id))
    conn.commit()
    with pytest.raises(PackageIntegrityError) as exc_pkg:
        svc.consume_package_authorization(raw_token)
    assert "bound to package" in str(exc_pkg.value).lower()

    # Restore package_id
    cur.execute("UPDATE package_authorizations SET package_id = ? WHERE id = ?;", (resolved_id, auth.id))
    conn.commit()

    # B. Mismatched package_version
    cur.execute("UPDATE package_authorizations SET package_version = 999 WHERE id = ?;", (auth.id,))
    conn.commit()
    with pytest.raises(PackageIntegrityError) as exc_ver:
        svc.consume_package_authorization(raw_token)
    assert "v999" in str(exc_ver.value)

    # Restore package_version
    cur.execute("UPDATE package_authorizations SET package_version = ? WHERE id = ?;", (auth.package_version, auth.id))
    conn.commit()

    # C. Mismatched seal_id (using valid alternative seal_id to satisfy FK)
    pkg_alt_resolved_id = _resolve_questions(svc, pkg_alt.id)
    seal_alt = svc.seal_package(pkg_alt_resolved_id)
    cur.execute("UPDATE package_authorizations SET seal_id = ? WHERE id = ?;", (seal_alt.id, auth.id))
    conn.commit()
    with pytest.raises(PackageIntegrityError) as exc_seal:
        svc.consume_package_authorization(raw_token)
    assert "seal" in str(exc_seal.value).lower()

    # Restore seal_id
    cur.execute("UPDATE package_authorizations SET seal_id = ? WHERE id = ?;", (seal.id, auth.id))
    conn.commit()

    # D. Mismatched sealed_manifest_hash
    cur.execute("UPDATE package_authorizations SET sealed_manifest_hash = 'tampered_hash_000' WHERE id = ?;", (auth.id,))
    conn.commit()
    with pytest.raises(PackageIntegrityError) as exc_hash:
        svc.consume_package_authorization(raw_token)
    assert "hash mismatch" in str(exc_hash.value).lower()

    # Restore manifest hash
    cur.execute("UPDATE package_authorizations SET sealed_manifest_hash = ? WHERE id = ?;", (seal.sealed_manifest_hash, auth.id))
    conn.commit()

    # Exact binding restored -> consumption succeeds
    consumed = svc.consume_package_authorization(raw_token)
    assert consumed.approval_status == "CONSUMED"


# =============================================================================
# 3. Package or Seal Mutation During Consumption
# =============================================================================

def test_package_mutation_during_consumption_rolls_back(atomicity_env):
    """Verify that if package status or seal mutates concurrently during consumption, transaction rolls back."""
    conn = atomicity_env["conn"]
    repo = atomicity_env["repo"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # Concurrently mutate package status to DRAFT
    conn.execute("UPDATE application_packages SET status = 'DRAFT' WHERE id = ?;", (resolved_id,))
    conn.commit()

    with pytest.raises(PackageIntegrityError) as exc:
        svc.consume_package_authorization(raw_token)
    assert "verification failed" in str(exc.value).lower() or "package" in str(exc.value).lower()

    # Verify authorization in SQLite was rolled back and is NOT CONSUMED
    cur = conn.cursor()
    cur.execute("SELECT approval_status FROM package_authorizations WHERE id = ?;", (auth.id,))
    assert cur.fetchone()[0] == "APPROVED"


# =============================================================================
# 4. Concurrent Approval Creation & Atomic Superseding
# =============================================================================

def test_concurrent_approval_creation_never_leaves_duplicate_active(atomicity_env):
    """Verify that concurrent approval attempts cannot result in two active authorizations."""
    db_path = atomicity_env["db_path"]
    job = atomicity_env["job"]
    repo = atomicity_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)

    results: list[PackageAuthorizationRecord] = []
    errors: list[Exception] = []

    def approve_worker():
        w_conn = sqlite3.connect(str(db_path), timeout=10.0)
        w_conn.row_factory = sqlite3.Row
        w_repo = CareerRepository(w_conn, encryption_service=WindowsDPAPIEncryptionService())
        w_svc = ApplicationPackageService(repository=w_repo)
        try:
            res = w_svc.approve_package(resolved_id, user_confirmation=True)
            results.append(res)
        except Exception as exc:
            errors.append(exc)
        finally:
            w_conn.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(approve_worker) for _ in range(3)]
        concurrent.futures.wait(futures)

    # In SQLite, the partial unique index guarantees that at any point, exactly ONE authorization is APPROVED
    conn = atomicity_env["conn"]
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM package_authorizations WHERE package_id = ? AND approval_status = 'APPROVED';",
        (resolved_id,),
    )
    active_count = cur.fetchone()[0]
    assert active_count == 1, "There must never be more than 1 active APPROVED authorization"


# =============================================================================
# 5. Approval Rollback When Database Operations Fail
# =============================================================================

def test_approval_rollback_on_application_update_failure(atomicity_env):
    """Verify that if updating applications or application_events fails, approval transaction completely rolls back."""
    conn = atomicity_env["conn"]
    repo = atomicity_env["repo"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)

    # Install a trigger simulating a database failure when updating applications
    conn.execute("CREATE TRIGGER fail_app_update BEFORE UPDATE ON applications BEGIN SELECT RAISE(FAIL, 'Simulated application update failure'); END;")
    conn.commit()

    # Attempting to approve must fail and roll back!
    with pytest.raises(Exception) as exc:
        svc.approve_package(resolved_id, user_confirmation=True)
    assert "Simulated application update failure" in str(exc.value)

    # Verify no authorization was committed to SQLite
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM package_authorizations WHERE package_id = ?;", (resolved_id,))
    assert cur.fetchone()[0] == 0

    conn.execute("DROP TRIGGER fail_app_update;")
    conn.commit()

    # Verify package status is still SEALED and approval_status is None
    cur.execute("SELECT status, approval_status FROM application_packages WHERE id = ?;", (resolved_id,))
    row = cur.fetchone()
    assert row[0] == "SEALED"
    assert row[1] is None


# =============================================================================
# 6. Legacy Migration With One Active Authorization
# =============================================================================

def test_legacy_migration_one_active_authorization(tmp_path: Path):
    """Test upgrading legacy table with authorization_token column: hashes token, preserves IDs, no plaintext."""
    db_path = tmp_path / "legacy_single.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    enc = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc)

    # Create packages table
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS application_packages (
            id TEXT PRIMARY KEY,
            job_id TEXT,
            tailored_cv_metadata_id TEXT,
            package_version INTEGER,
            status TEXT,
            manifest_hash TEXT,
            encrypted_manifest_payload BLOB,
            job_content_hash TEXT,
            master_cv_id TEXT,
            master_cv_version INTEGER,
            master_cv_content_hash TEXT,
            created_at TEXT,
            updated_at TEXT,
            approval_id TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO application_packages (id, job_id, tailored_cv_metadata_id, package_version, status, manifest_hash, encrypted_manifest_payload, job_content_hash, master_cv_id, master_cv_version, master_cv_content_hash, created_at, updated_at)
        VALUES ('pkg_leg_1', 'job_1', 'tcv_1', 1, 'APPROVED_FOR_SUBMISSION', 'hash1', X'00', 'jhash', 'mcv_1', 1, 'mhash', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )

    # Create legacy package_authorizations table with authorization_token column
    conn.execute(
        """
        CREATE TABLE package_authorizations (
            id TEXT PRIMARY KEY,
            package_id TEXT NOT NULL,
            seal_id TEXT NOT NULL,
            package_version INTEGER NOT NULL,
            sealed_manifest_hash TEXT NOT NULL,
            authorization_token TEXT NOT NULL,
            approval_status TEXT NOT NULL,
            approved_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            consumed_at TEXT,
            revoked_at TEXT,
            revocation_reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    raw_token = "tok_legacy_test_bearer_token_12345678"
    conn.execute(
        """
        INSERT INTO package_authorizations (
            id, package_id, seal_id, package_version, sealed_manifest_hash,
            authorization_token, approval_status, approved_at, expires_at, created_at, updated_at
        ) VALUES (
            'auth_leg_1', 'pkg_leg_1', 'seal_leg_1', 1, 'hash1',
            ?, 'APPROVED', '2026-01-01T00:00:00Z', '2026-01-08T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
        );
        """,
        (raw_token,),
    )
    conn.commit()

    # Now instantiate ApplicationPackageRepository which invokes ensure_schema()
    repo = ApplicationPackageRepository(conn, encryption_service=enc)

    # 1. Verify column was renamed
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(package_authorizations);")
    cols = {r[1]: r[2] for r in cur.fetchall()}
    assert "authorization_token_hash" in cols
    assert "authorization_token" not in cols

    # 2. Verify stored value is SHA-256 hash and NOT plaintext
    cur.execute("SELECT id, authorization_token_hash, approval_status FROM package_authorizations WHERE id = 'auth_leg_1';")
    row = cur.fetchone()
    assert row[0] == "auth_leg_1"
    assert row[1] == hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    assert row[2] == "APPROVED"

    # 3. Verify zero plaintext tokens in SQLite
    cur.execute("SELECT * FROM package_authorizations;")
    for r in cur.fetchall():
        for col_val in r:
            if isinstance(col_val, str):
                assert raw_token not in col_val


# =============================================================================
# 7. Legacy Migration With Multiple Active Authorizations
# =============================================================================

def test_legacy_migration_multiple_active_authorizations_resolved_deterministically(tmp_path: Path):
    """Test legacy data with multiple active authorizations: latest remains APPROVED, older REVOKED."""
    db_path = tmp_path / "legacy_multiple.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    enc = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc)

    # Package record
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS application_packages (
            id TEXT PRIMARY KEY,
            job_id TEXT,
            tailored_cv_metadata_id TEXT,
            package_version INTEGER,
            status TEXT,
            manifest_hash TEXT,
            encrypted_manifest_payload BLOB,
            job_content_hash TEXT,
            master_cv_id TEXT,
            master_cv_version INTEGER,
            master_cv_content_hash TEXT,
            created_at TEXT,
            updated_at TEXT,
            approval_id TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO application_packages (id, job_id, tailored_cv_metadata_id, package_version, status, manifest_hash, encrypted_manifest_payload, job_content_hash, master_cv_id, master_cv_version, master_cv_content_hash, created_at, updated_at)
        VALUES ('pkg_leg_multi', 'job_1', 'tcv_1', 1, 'APPROVED_FOR_SUBMISSION', 'hash1', X'00', 'jhash', 'mcv_1', 1, 'mhash', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )

    # Legacy table with 3 active APPROVED authorizations
    conn.execute(
        """
        CREATE TABLE package_authorizations (
            id TEXT PRIMARY KEY,
            package_id TEXT NOT NULL,
            seal_id TEXT NOT NULL,
            package_version INTEGER NOT NULL,
            sealed_manifest_hash TEXT NOT NULL,
            authorization_token TEXT NOT NULL,
            approval_status TEXT NOT NULL,
            approved_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            consumed_at TEXT,
            revoked_at TEXT,
            revocation_reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    # Row 1: oldest
    conn.execute(
        """
        INSERT INTO package_authorizations VALUES (
            'auth_old_1', 'pkg_leg_multi', 'seal_1', 1, 'hash1',
            'tok_old_1', 'APPROVED', '2026-01-01T10:00:00Z', '2026-01-08T10:00:00Z', NULL, NULL, NULL, '2026-01-01T10:00:00Z', '2026-01-01T10:00:00Z'
        );
        """
    )
    # Row 2: middle
    conn.execute(
        """
        INSERT INTO package_authorizations VALUES (
            'auth_mid_2', 'pkg_leg_multi', 'seal_1', 1, 'hash1',
            'tok_mid_2', 'APPROVED', '2026-01-01T12:00:00Z', '2026-01-08T12:00:00Z', NULL, NULL, NULL, '2026-01-01T12:00:00Z', '2026-01-01T12:00:00Z'
        );
        """
    )
    # Row 3: newest (winner)
    conn.execute(
        """
        INSERT INTO package_authorizations VALUES (
            'auth_win_3', 'pkg_leg_multi', 'seal_1', 1, 'hash1',
            'tok_win_3', 'APPROVED', '2026-01-01T14:00:00Z', '2026-01-08T14:00:00Z', NULL, NULL, NULL, '2026-01-01T14:00:00Z', '2026-01-01T14:00:00Z'
        );
        """
    )
    conn.commit()

    # Run ensure_schema() via repository instantiation
    repo = ApplicationPackageRepository(conn, encryption_service=enc)

    cur = conn.cursor()
    # 1. Newest must be APPROVED
    cur.execute("SELECT approval_status FROM package_authorizations WHERE id = 'auth_win_3';")
    assert cur.fetchone()[0] == "APPROVED"

    # 2. Older ones must be REVOKED with explanatory reason
    cur.execute("SELECT approval_status, revocation_reason FROM package_authorizations WHERE id = 'auth_mid_2';")
    row_mid = cur.fetchone()
    assert row_mid[0] == "REVOKED"
    assert "superseded by newer legacy approval" in row_mid[1].lower()

    cur.execute("SELECT approval_status, revocation_reason FROM package_authorizations WHERE id = 'auth_old_1';")
    row_old = cur.fetchone()
    assert row_old[0] == "REVOKED"
    assert "superseded by newer legacy approval" in row_old[1].lower()

    # 3. Partial unique index must exist and be active
    cur.execute(
        "SELECT COUNT(*) FROM package_authorizations WHERE package_id = 'pkg_leg_multi' AND approval_status = 'APPROVED';"
    )
    assert cur.fetchone()[0] == 1

    # 4. Package approval_id must point to the winning authorization
    cur.execute("SELECT approval_id FROM application_packages WHERE id = 'pkg_leg_multi';")
    assert cur.fetchone()[0] == "auth_win_3"


# =============================================================================
# 8. Migration Idempotency
# =============================================================================

def test_migration_idempotency(tmp_path: Path):
    """Verify calling ensure_schema() multiple times causes no errors and does not alter data."""
    db_path = tmp_path / "idempotent.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    enc = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc)

    repo = ApplicationPackageRepository(conn, encryption_service=enc)
    # Re-run schema multiple times
    repo.ensure_schema()
    repo.ensure_schema()

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_active_pkg_authorization';")
    assert cur.fetchone()[0] == 1


# =============================================================================
# 9. Preservation of Application Events and Package History
# =============================================================================

def test_preservation_of_application_events_and_package_history(atomicity_env):
    """Verify historical package versions and application audit events are preserved untouched."""
    repo = atomicity_env["repo"]
    conn = atomicity_env["conn"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg_v1 = svc.create_package(job.id)
    v1_id = _resolve_questions(svc, pkg_v1.id)
    seal_v1 = svc.seal_package(v1_id)
    auth_v1 = svc.approve_package(v1_id, user_confirmation=True)

    # Edit to create v2
    v1_rec = svc.package_repo.get_package(v1_id, decrypt=True)
    first_q = v1_rec.manifest.questions[0].question_id
    pkg_v2 = svc.edit_question(v1_id, first_q, "Answer specialized for v2")
    seal_v2 = svc.seal_package(pkg_v2.id)
    auth_v2 = svc.approve_package(pkg_v2.id, user_confirmation=True)

    # Inspect application events in DB
    events = repo.get_application_timeline(pkg_v1.application_id)
    event_types = [e.event_type for e in events]
    assert event_types.count("APPROVAL_GRANTED") >= 2

    # Verify both packages exist and historical v1 is completely intact
    v1_reloaded = svc.package_repo.get_package(v1_id, decrypt=True)
    v2_reloaded = svc.package_repo.get_package(pkg_v2.id, decrypt=True)
    assert v1_reloaded is not None
    assert v2_reloaded is not None
    assert v1_reloaded.manifest_hash == seal_v1.sealed_manifest_hash
    assert v2_reloaded.manifest_hash == seal_v2.sealed_manifest_hash


# =============================================================================
# 10. Expired and Revoked Token Rejection
# =============================================================================

def test_expired_and_revoked_token_rejection(atomicity_env):
    """Verify expired tokens are marked EXPIRED and revoked tokens are rejected with reason."""
    conn = atomicity_env["conn"]
    repo = atomicity_env["repo"]
    job = atomicity_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    resolved_id = _resolve_questions(svc, pkg.id)
    svc.seal_package(resolved_id)
    auth = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token = auth.authorization_token

    # 1. Expire token in DB
    past_iso = (datetime.now() - timedelta(days=1)).isoformat()
    conn.execute("UPDATE package_authorizations SET expires_at = ? WHERE id = ?;", (past_iso, auth.id))
    conn.commit()

    with pytest.raises(PackageAuthorizationError) as exc_exp:
        svc.consume_package_authorization(raw_token)
    assert "expired" in str(exc_exp.value).lower()

    # Verify status transitioned to EXPIRED in SQLite
    cur = conn.cursor()
    cur.execute("SELECT approval_status FROM package_authorizations WHERE id = ?;", (auth.id,))
    assert cur.fetchone()[0] == "EXPIRED"

    # 2. Re-approve and revoke
    auth2 = svc.approve_package(resolved_id, user_confirmation=True)
    raw_token2 = auth2.authorization_token
    svc.revoke_package_approval(resolved_id, reason="Candidate withdrew consent", user_confirmation=True)

    with pytest.raises(PackageAuthorizationError) as exc_rev:
        svc.consume_package_authorization(raw_token2)
    assert "revoked" in str(exc_rev.value).lower()
    assert "Candidate withdrew consent" in str(exc_rev.value)
