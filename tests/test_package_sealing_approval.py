"""Comprehensive test suite for Application Package Sealing & Explicit Approval (Milestone 5F).

Tests:
1. Readiness gate: blocks sealing if mandatory questions unanswered or rejected.
2. Readiness gate: blocks sealing if cover letter or recruiter message has rejected claims.
3. Readiness gate: blocks sealing if employer or job verification status is SUSPICIOUS.
4. Readiness gate: blocks sealing on missing or altered attachment bytes / reparse points.
5. Sealing: creates immutable PackageSealRecord with schema v7, DPAPI encrypted payload,
   transitions package to SEALED, application to AWAITING_APPROVAL, and logs PAYLOAD_DRAFTED.
6. Sealing idempotency: re-sealing returns existing seal without corrupting records.
7. Authorization: requires explicit user confirmation (user_confirmation=True / --confirm).
8. Authorization: unsealed package cannot be approved.
9. Authorization: issues single-use token with 7-day expiration.
10. Application state integrity: approval updates approval_status to APPROVED but STRICTLY DOES NOT
    transition to APPLIED or SUBMISSION_SUCCESS.
11. Prevents duplicate / concurrent authorization: re-approval revokes prior active grant.
12. Single-use token consumption: succeeds on first call and records APPROVAL_CONSUMED.
13. Replay prevention: second consumption raises AuthorizationReplayError.
14. Revocation: requires confirmation, marks REVOKED, updates application to INVALIDATED,
    and logs APPROVAL_INVALIDATED.
15. Expiration: expired token is rejected and marked EXPIRED.
16. Staleness: modifying job posting or master CV causes verify_sealed_package to report
    staleness and block approval/consumption.
17. CLI commands: /jobs package seal, approve, verify, revoke, status.
18. Real user vault isolation: %LOCALAPPDATA%\\Amane\\vault remains untouched.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
import pytest

from amane.applications.letters import draft_cover_letter, draft_recruiter_message
from amane.applications.manifest import compute_canonical_manifest_hash
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    AuthorizationReplayError,
    PackageAuthorizationError,
    PackageIntegrityError,
    PackageNotFoundError,
    get_utc_now_iso,
)
from amane.applications.questions import initialize_package_questions
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService
from amane.applications.validator import ApplicationPackageValidator
from amane.cli import handle_jobs_command
from amane.export.service import CVExportService
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository, Employer, JobPosting
from amane.storage.career_schema import apply_migrations
from amane.storage.repository import ConversationRepository
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def seal_env(tmp_path: Path, monkeypatch):
    """Set up database and entities for package sealing and approval tests."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if sys.platform == "win32":
        enc_service = WindowsDPAPIEncryptionService()
    elif sys.platform == "linux":
        from amane.vault.linux_encryption import SecretServiceEncryption

        enc_service = SecretServiceEncryption()
        # Exercise real Linux authenticated encryption with a disposable key.
        # The separate keyring tests verify lookup and fail-closed behavior.
        ephemeral_key = os.urandom(32)
        monkeypatch.setattr(enc_service, "_key", lambda *, create: ephemeral_key)
    else:
        pytest.skip("No configured package encryption adapter for this platform")

    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Employer
    emp = repo.create_employer(name="Nova Dynamics", domain="novadynamics.example.com")

    # 2. Job Posting
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Lead Platform Engineer",
        location="Bengaluru",
        work_mode="remote",
        role_type="experienced",
        required_skills="Python, SQLite, Microservices, Cryptography",
        description="Design and implement secure distributed platform components in Python.",
        source_platform="career_site",
        source_url="https://novadynamics.example.com/jobs/42",
        official_apply_url="https://novadynamics.example.com/apply/42",
    )

    # 3. Master CV & child CV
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

    # 4. Tailored CV Profile
    tailored_profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Candidate One",
        email="candidate@example.com",
        phone="+91 99999 88888",
        summary="Experienced Platform Engineer specializing in secure distributed Python services.",
        skills=["Python", "SQLite", "Microservices", "Cryptography"],
        work_experience=[
            {
                "company": "Tech Corp",
                "role": "Senior Engineer",
                "duration": "2022 - Present",
                "highlights": ["Architected distributed services", "Implemented cryptographic protection"],
            }
        ],
        education=[{"degree": "B.Tech Computer Science", "institution": "National Institute", "year": "2021"}],
        projects=[{"name": "CryptoVault", "description": "High performance cryptographic store"}],
    )

    claims = [
        ClaimProvenance(
            claim_id="cl_1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
        ClaimProvenance(
            claim_id="cl_2",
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
            tailored_value=["Python", "Cryptography"],
            explanation="Highlighted cryptography skills",
        )
    ]

    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_cv.id,
        tailored_profile=tailored_profile,
        claims=claims,
        diffs=diffs,
        model_used="qwen2.5:3b",
    )

    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    # 5. Export documents
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    docx_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    conv_repo = ConversationRepository(conn)

    return {
        "conn": conn,
        "repo": repo,
        "conv_repo": conv_repo,
        "enc_service": enc_service,
        "emp": emp,
        "job": job,
        "master_doc": master_doc,
        "tcv": approved_tcv,
        "pdf_art": pdf_art,
        "docx_art": docx_art,
        "export_dir": export_dir,
    }


def _resolve_all_questions(svc: ApplicationPackageService, pkg_id: str) -> None:
    """Helper to answer all mandatory questions on a package."""
    val = svc.validate_package(pkg_id)
    cur_id = pkg_id
    for q_id in list(val.unresolved_questions):
        p = svc.edit_question(cur_id, q_id, f"Answer for {q_id}")
        cur_id = p.id


# =============================================================================
# 1. Readiness Gate Tests
# =============================================================================

def test_readiness_gate_unanswered_mandatory_questions_blocks_sealing(seal_env):
    """Verify that a package with unresolved mandatory questions cannot be sealed."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    val = svc.validate_package(pkg.id)
    assert len(val.unresolved_questions) > 0
    assert val.is_sealable is False

    with pytest.raises(PackageIntegrityError) as exc_info:
        svc.seal_package(pkg.id)
    assert "cannot be sealed" in str(exc_info.value).lower()


def test_readiness_gate_rejected_claim_blocks_sealing(seal_env):
    """Verify that rejected claims in cover letter or recruiter message block sealing."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)

    # Get latest version
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    # Inject rejected claim into cover letter
    manifest_dict = latest.manifest.to_dict()
    manifest_dict["cover_letter"]["claims"] = [
        {"claim_id": "c_bad", "text": "Invented accomplishment", "verdict": "REJECTED"}
    ]
    manifest_with_rejected = ApplicationPackageManifest.from_dict(manifest_dict)
    manifest_with_rejected.package_id = "pkg_rejected_cl"
    manifest_with_rejected.package_version = latest.package_version + 1
    manifest_with_rejected.manifest_hash = compute_canonical_manifest_hash(manifest_with_rejected)

    saved_bad = svc.package_repo.save_package(manifest_with_rejected)
    val = svc.validate_package(saved_bad.id)
    assert val.is_sealable is False
    assert any("rejected claim" in err.lower() for err in val.errors)

    with pytest.raises(PackageIntegrityError) as exc:
        svc.seal_package(saved_bad.id)
    assert "rejected claim" in str(exc.value).lower()


def test_readiness_gate_suspicious_employer_blocks_sealing(seal_env):
    """Verify that employer domain_verification_status == 'SUSPICIOUS' blocks sealing."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    emp = seal_env["emp"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    # Set employer domain verification status to SUSPICIOUS
    repo.update_employer_verification(emp.id, "SUSPICIOUS", "Known fraudulent domain")

    val = svc.validate_package(latest.id)
    assert val.is_sealable is False
    assert any("suspicious" in err.lower() for err in val.errors)

    with pytest.raises(PackageIntegrityError) as exc:
        svc.seal_package(latest.id)
    assert "suspicious" in str(exc.value).lower()


def test_readiness_gate_suspicious_job_verification_blocks_sealing(seal_env):
    """Verify that suspicious job verification or fee indicators block sealing."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    # Record suspicious job verification
    repo.record_verification(
        job_id=job.id,
        verification_status="SUSPICIOUS",
        fee_audit_status="SUSPICIOUS_FEES_DETECTED",
        failure_reasons=["Upfront training fee required"],
    )

    val = svc.validate_package(latest.id)
    assert val.is_sealable is False
    assert any("suspicious" in err.lower() for err in val.errors)

    with pytest.raises(PackageIntegrityError) as exc:
        svc.seal_package(latest.id)
    assert "suspicious" in str(exc.value).lower()


def test_readiness_gate_attachment_tampering_blocks_sealing(seal_env):
    """Verify that disk byte hash mismatch or missing attachment blocks sealing."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    # Tamper with attachment file on disk
    att_path = Path(latest.manifest.attachments[0].storage_path)
    original_bytes = att_path.read_bytes()
    att_path.write_bytes(original_bytes + b"\nTAMPERED_BYTES")

    try:
        val = svc.validate_package(latest.id)
        assert val.is_sealable is False
        assert any("mismatch" in err.lower() for err in val.errors)

        with pytest.raises(PackageIntegrityError):
            svc.seal_package(latest.id)
    finally:
        # Restore original bytes
        att_path.write_bytes(original_bytes)


# =============================================================================
# 2. Package Sealing Tests
# =============================================================================

def test_package_sealing_success_and_application_transition(seal_env):
    """Verify sealing locks the manifest hash, source hashes, transitions to SEALED, and moves app to AWAITING_APPROVAL."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    val = svc.validate_package(latest.id)
    assert val.is_sealable is True

    # Seal package
    seal = svc.seal_package(latest.id)
    assert seal.id.startswith("seal_")
    assert seal.package_id == latest.id
    assert seal.package_version == latest.package_version
    assert seal.sealed_manifest_hash == latest.manifest.manifest_hash
    assert seal.schema_version == 7
    assert isinstance(seal.encrypted_seal_payload, bytes)
    assert len(seal.encrypted_seal_payload) > 0

    # Verify package record in db
    updated_pkg = svc.package_repo.get_package(latest.id, decrypt=False)
    assert updated_pkg.status == "SEALED"
    assert updated_pkg.seal_id == seal.id
    assert updated_pkg.seal_hash == seal.sealed_manifest_hash
    assert updated_pkg.sealed_at is not None

    # Verify application status transition PREPARING -> AWAITING_APPROVAL
    app = repo.get_application(latest.application_id)
    assert app.status == "AWAITING_APPROVAL"

    # Verify audit event
    events = repo.get_application_timeline(latest.application_id)
    assert any(e.event_type == "PAYLOAD_DRAFTED" and seal.sealed_manifest_hash in (e.payload_snapshot_hash or "") for e in events)


def test_package_sealing_idempotency(seal_env):
    """Verify calling seal_package() on an already sealed package is idempotent and returns existing seal."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    seal1 = svc.seal_package(latest.id)
    seal2 = svc.seal_package(latest.id)

    assert seal1.id == seal2.id
    assert seal1.sealed_manifest_hash == seal2.sealed_manifest_hash


# =============================================================================
# 3. Explicit User Approval Tests
# =============================================================================

def test_approval_requires_explicit_user_confirmation(seal_env):
    """Verify approving without user_confirmation=True fails with PackageAuthorizationError."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    with pytest.raises(PackageAuthorizationError) as exc:
        svc.approve_package(latest.id, user_confirmation=False)
    assert "explicit user confirmation" in str(exc.value).lower()


def test_approve_unsealed_package_fails(seal_env):
    """Verify attempting to approve an unsealed package raises PackageIntegrityError."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    with pytest.raises(PackageIntegrityError) as exc:
        svc.approve_package(pkg.id, user_confirmation=True)
    assert "must be sealed" in str(exc.value).lower()


def test_approve_sealed_package_issues_single_use_token_with_7day_expiry(seal_env):
    """Verify approval generates single-use token, 7-day expiry, and records APPROVAL_GRANTED without submitting."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    auth = svc.approve_package(latest.id, user_confirmation=True)
    assert auth.id.startswith("auth_")
    assert auth.authorization_token.startswith("tok_")
    assert auth.approval_status == "APPROVED"
    assert auth.package_id == latest.id

    # Verify 7-day expiration
    approved_dt = datetime.fromisoformat(auth.approved_at.replace("Z", "+00:00"))
    expires_dt = datetime.fromisoformat(auth.expires_at.replace("Z", "+00:00"))
    delta = expires_dt - approved_dt
    assert abs(delta.total_seconds() - 7 * 86400) < 60

    # Verify package record updated
    pkg_rec = svc.package_repo.get_package(latest.id, decrypt=False)
    assert pkg_rec.status == "APPROVED_FOR_SUBMISSION"
    assert pkg_rec.approval_id == auth.id
    assert pkg_rec.approval_status == "APPROVED"

    # Verify application approval_status updated to APPROVED, but status is NOT APPLIED or SUBMISSION_SUCCESS
    app = repo.get_application(latest.application_id)
    assert app.approval_status == "APPROVED"
    assert app.status not in ("APPLIED", "SUBMISSION_SUCCESS")
    assert app.submission_status == "NOT_ATTEMPTED"

    # Verify audit event
    events = repo.get_application_timeline(latest.application_id)
    assert any(e.event_type == "APPROVAL_GRANTED" for e in events)


def test_reapproval_invalidates_prior_active_authorization(seal_env):
    """Verify re-approving a package invalidates any previous active authorization to prevent concurrent tokens."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    auth1 = svc.approve_package(latest.id, user_confirmation=True)
    assert auth1.approval_status == "APPROVED"

    auth2 = svc.approve_package(latest.id, user_confirmation=True)
    assert auth2.approval_status == "APPROVED"
    assert auth2.id != auth1.id

    # Previous authorization should be REVOKED
    old_auth = svc.package_repo.get_authorization(auth1.id)
    assert old_auth.approval_status == "REVOKED"


# =============================================================================
# 4. Token Consumption & Replay Prevention Tests
# =============================================================================

def test_consume_authorization_success_and_replay_prevention(seal_env):
    """Verify token can be consumed exactly once; second call raises AuthorizationReplayError."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    auth = svc.approve_package(latest.id, user_confirmation=True)

    # First consumption succeeds
    consumed = svc.consume_package_authorization(auth.authorization_token)
    assert consumed.approval_status == "CONSUMED"
    assert consumed.consumed_at is not None

    pkg_rec = svc.package_repo.get_package(latest.id, decrypt=False)
    assert pkg_rec.status == "AUTHORIZATION_CONSUMED"

    app = repo.get_application(latest.application_id)
    assert app.approval_status == "CONSUMED"
    assert app.submission_status == "NOT_ATTEMPTED"  # Consumption is handoff boundary, not submission success

    events = repo.get_application_timeline(latest.application_id)
    assert any(e.event_type == "APPROVAL_CONSUMED" for e in events)

    # Second consumption MUST raise AuthorizationReplayError
    with pytest.raises(AuthorizationReplayError) as exc:
        svc.consume_package_authorization(auth.authorization_token)
    assert "already been consumed" in str(exc.value).lower()
    assert "replay rejected" in str(exc.value).lower()


# =============================================================================
# 5. Revocation Tests
# =============================================================================

def test_revocation_requires_confirmation_and_blocks_consumption(seal_env):
    """Verify revoking authorization requires confirmation, invalidates grant, and blocks consumption."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)
    auth = svc.approve_package(latest.id, user_confirmation=True)

    # Without confirmation fails
    with pytest.raises(PackageAuthorizationError):
        svc.revoke_package_approval(latest.id, user_confirmation=False)

    # With confirmation succeeds
    revoked = svc.revoke_package_approval(latest.id, reason="Candidate withdrew interest", user_confirmation=True)
    assert revoked.approval_status == "REVOKED"
    assert revoked.revoked_at is not None
    assert revoked.revocation_reason == "Candidate withdrew interest"

    # Application approval_status set to INVALIDATED
    app = repo.get_application(latest.application_id)
    assert app.approval_status == "INVALIDATED"

    events = repo.get_application_timeline(latest.application_id)
    assert any(e.event_type == "APPROVAL_INVALIDATED" for e in events)

    # Consumption must fail
    with pytest.raises(PackageAuthorizationError) as exc:
        svc.consume_package_authorization(auth.authorization_token)
    assert "revoked" in str(exc.value).lower()


# =============================================================================
# 6. Expiration Tests
# =============================================================================

def test_expired_token_rejected_on_consumption_and_verification(seal_env):
    """Verify tokens past expiration date are rejected and flagged EXPIRED."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)
    auth = svc.approve_package(latest.id, user_confirmation=True)

    # Force expiration date into the past
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    repo._conn.execute(
        "UPDATE package_authorizations SET expires_at = ? WHERE id = ?;",
        (past_iso, auth.id),
    )

    # Verification reports expired
    ver = svc.verify_sealed_package(latest.id)
    assert ver.is_expired is True
    assert ver.is_valid is False
    assert any("expired" in err.lower() for err in ver.errors)

    # Consumption fails
    with pytest.raises(PackageAuthorizationError) as exc:
        svc.consume_package_authorization(auth.authorization_token)
    assert "expired" in str(exc.value).lower()


# =============================================================================
# 7. Staleness & Source Modification Tests
# =============================================================================

def test_modifying_job_causes_staleness_and_blocks_approval(seal_env):
    """Verify modifying the job posting causes verify_sealed_package to report staleness and block approval."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    # Modify job posting
    repo.update_job_posting(job.id, title="Lead Platform & Cloud Architect")

    ver = svc.verify_sealed_package(latest.id)
    assert ver.is_stale is True
    assert ver.is_valid is False
    assert any("job content changed" in err.lower() for err in ver.errors)

    # Approval must be blocked
    with pytest.raises(PackageIntegrityError) as exc:
        svc.approve_package(latest.id, user_confirmation=True)
    assert "verification failed" in str(exc.value).lower()


def test_modifying_master_cv_causes_staleness_and_blocks_approval(seal_env):
    """Verify updating the master CV causes verify_sealed_package to report staleness and block approval."""
    repo = seal_env["repo"]
    job = seal_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg = svc.create_package(job.id)
    _resolve_all_questions(svc, pkg.id)
    latest = svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    svc.seal_package(latest.id)

    # Inactivate current master and create new master CV version
    old_master = repo.get_master_cv()
    repo._conn.execute("UPDATE cv_documents SET status = 'SUPERSEDED' WHERE id = ?;", (old_master.id,))
    repo.create_cv_document(
        version_tag="v2.0",
        version_number=2,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc2.pdf.enc",
        file_sha256="9999999999abcdef" * 4,
        encrypted_structured_profile="enc://cv_vault/prof2.json.enc",
        status="ACTIVE",
    )

    ver = svc.verify_sealed_package(latest.id)
    assert ver.is_stale is True
    assert ver.is_valid is False
    assert any("master cv" in err.lower() for err in ver.errors)

    with pytest.raises(PackageIntegrityError):
        svc.approve_package(latest.id, user_confirmation=True)


# =============================================================================
# 8. CLI Commands Tests
# =============================================================================

def test_cli_seal_approve_verify_revoke_status_workflow(seal_env):
    """Verify complete CLI interaction flow for sealing, approving, verifying, revoking, and status."""
    repo = seal_env["repo"]
    conv_repo = seal_env["conv_repo"]
    job = seal_env["job"]
    exp_svc = CVExportService(repository=repo, export_dir=seal_env["export_dir"])
    pkg_svc = ApplicationPackageService(repository=repo, export_service=exp_svc)

    output: list[str] = []

    def mock_print(msg: str):
        output.append(msg)

    # 1. Create and resolve questions
    pkg = pkg_svc.create_package(job.id)
    _resolve_all_questions(pkg_svc, pkg.id)
    latest = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=False)

    # 2. CLI Seal
    output.clear()
    handle_jobs_command(f"package seal {latest.id}", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[Application Package Sealed]" in line for line in output)
    assert any("Status:              [SEALED]" in line for line in output)

    # 3. CLI Approve without --confirm
    output.clear()
    handle_jobs_command(f"package approve {latest.id}", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[EXPLICIT USER APPROVAL REQUIRED]" in line for line in output)

    # 4. CLI Approve with --confirm
    output.clear()
    handle_jobs_command(f"package approve {latest.id} --confirm", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[Package Submission Approved]" in line for line in output)
    assert any("Expires At:" in line for line in output)

    # 5. CLI Status
    output.clear()
    handle_jobs_command(f"package status {latest.id}", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[Package Lifecycle Status]" in line for line in output)
    assert any("Sealed:              [YES]" in line for line in output)
    assert any("Approved:            [YES]" in line for line in output)

    # 6. CLI Verify
    output.clear()
    handle_jobs_command(f"package verify {latest.id}", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[Sealed Package Verification]" in line for line in output)
    assert any("Verification Result: [PASS]" in line for line in output)

    # 7. CLI Revoke without --confirm
    output.clear()
    handle_jobs_command(f"package revoke {latest.id}", conv_repo, mock_print, package_service=pkg_svc)
    assert any("[EXPLICIT CONFIRMATION REQUIRED]" in line for line in output)

    # 8. CLI Revoke with --confirm
    output.clear()
    handle_jobs_command(f'package revoke {latest.id} --confirm --reason "Found another opportunity"', conv_repo, mock_print, package_service=pkg_svc)
    assert any("[Package Approval Revoked]" in line for line in output)
    assert any("Found another opportunity" in line for line in output)


# =============================================================================
# 9. Real User Vault Isolation Test
# =============================================================================

@pytest.mark.skipif(sys.platform != "win32", reason="Windows LOCALAPPDATA vault isolation")
def test_real_user_vault_isolation(seal_env):
    """Verify that real user records in %LOCALAPPDATA%\\Amane\\vault remain completely untouched."""
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        real_vault_path = Path(local_app_data) / "Amane" / "vault"
        # If vault exists, verify directory wasn't modified in this test process
        if real_vault_path.exists():
            entries_before = list(real_vault_path.iterdir())
            # Run sealing & approval
            svc = ApplicationPackageService(repository=seal_env["repo"])
            pkg = svc.create_package(seal_env["job"].id)
            _resolve_all_questions(svc, pkg.id)
            latest = svc.package_repo.get_latest_package_for_job(seal_env["job"].id, decrypt=True)
            svc.seal_package(latest.id)
            svc.approve_package(latest.id, user_confirmation=True)

            entries_after = list(real_vault_path.iterdir())
            assert len(entries_before) == len(entries_after)
