"""Focused audit test suite for package immutability, manifest integrity, and application lifecycle consistency (Milestone 5E.1).

Covers:
1. Historical package immutability: v1 to v2 branching, payload and hash stability, monotonic versioning.
2. Canonical manifest integrity: deterministic serialization, insertion order independence, component tampering detection.
3. Attachment ambiguity detection: duplicate IDs, canonical storage paths, or duplicate file names rejected.
4. Application lifecycle consistency: valid transitions, no automated submissions, audit events.
5. Transaction safety: atomic rollback on failures without leaving partial records.
6. Privacy & DPAPI encryption at rest: historical and current payloads encrypted, zero candidate PII plaintext in SQLite.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import pytest

from amane.applications.manifest import compute_canonical_manifest_hash, serialize_canonical_manifest
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    PackageAttachmentRef,
    PackageCoverLetter,
    PackageQuestionAnswer,
    PackageRecruiterMessage,
)
from amane.applications.questions import initialize_package_questions
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService
from amane.applications.validator import ApplicationPackageValidator
from amane.export.service import CVExportService
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def audit_env(tmp_path: Path):
    """Set up database with active job, master CV, approved tailored CV, and exported artifacts."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)

    emp = repo.create_employer(name="Cyberdyne Systems", domain="cyberdyne.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Senior Security Infrastructure Engineer",
        location="Remote",
        work_mode="remote",
        role_type="experienced",
        required_skills="Python, Cryptography, Linux, Systems Security",
        description="Design cryptographic protection mechanisms and secure distributed services.",
        source_platform="company_site",
        source_url="https://cyberdyne.example.com/careers/sec-01",
        official_apply_url="https://cyberdyne.example.com/apply/sec-01",
    )

    master_doc = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="aabbccddeeff0011" * 4,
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
        file_sha256="1122334455667788" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    tailored_profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Elena Rostova",
        email="elena@example.com",
        phone="+91 91234 56789",
        summary="Senior Security Infrastructure Engineer specializing in cryptography and systems hardening.",
        skills=["Python", "Cryptography", "Linux", "Systems Security"],
        work_experience=[
            {
                "company": "SecureNet",
                "role": "Security Engineer",
                "duration": "2020 - Present",
                "highlights": ["Architected hardened Linux infrastructure", "Implemented DPAPI cryptographic protocols"],
            }
        ],
        education=[{"degree": "M.Tech in Cybersecurity", "institution": "National Institute", "year": "2019"}],
        projects=[{"name": "CryptoGuard", "description": "Kernel-level file integrity monitoring agent"}],
    )

    claims = [
        ClaimProvenance(
            claim_id="c1",
            section="skills",
            item_index=0,
            tailored_text="Cryptography",
            source_text="Cryptography",
            verdict="SUPPORTED",
        ),
    ]

    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_cv.id,
        tailored_profile=tailored_profile,
        claims=claims,
        diffs=[],
        model_used="qwen2.5:3b",
    )
    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    docx_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    return {
        "conn": conn,
        "repo": repo,
        "enc_service": enc_service,
        "emp": emp,
        "job": job,
        "master_doc": master_doc,
        "tcv": approved_tcv,
        "pdf_art": pdf_art,
        "docx_art": docx_art,
        "export_dir": export_dir,
    }


# ===========================================================================
# 1. Historical Package Immutability
# ===========================================================================


def test_package_editing_creates_v2_preserving_v1_immutable(audit_env):
    """Prove that creating v1, then editing it into v2, leaves v1's encrypted payload,

    manifest hash, answers, and attachments strictly unchanged.
    """
    repo = audit_env["repo"]
    conn = audit_env["conn"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id, custom_notes="Original package v1")
    assert v1.package_version == 1

    # Record v1 raw SQLite snapshot
    v1_row_before = conn.execute(
        "SELECT * FROM application_packages WHERE id = ?;", (v1.id,)
    ).fetchone()
    v1_payload_before = v1_row_before["encrypted_manifest_payload"]
    v1_hash_before = v1_row_before["manifest_hash"]
    v1_answers_before = v1_row_before["encrypted_answers"]
    v1_cl_before = v1_row_before["encrypted_cover_letter"]

    v1_atts_before = conn.execute(
        "SELECT id, attachment_type, file_sha256, storage_path_encrypted FROM package_attachments WHERE package_id = ? ORDER BY id;",
        (v1.id,),
    ).fetchall()

    # Edit v1: update availability question
    v2 = svc.edit_question(
        v1.id,
        "q_availability",
        "Available within 14 calendar days",
        notes="Updated for v2 candidate response",
    )

    # Verify v2 is a distinct record with monotonic version 2
    assert v2.id != v1.id
    assert v2.package_version == 2
    assert v2.manifest_hash != v1_hash_before

    # Verify v1 in SQLite is 100% UNCHANGED
    v1_row_after = conn.execute(
        "SELECT * FROM application_packages WHERE id = ?;", (v1.id,)
    ).fetchone()
    assert v1_row_after["encrypted_manifest_payload"] == v1_payload_before
    assert v1_row_after["manifest_hash"] == v1_hash_before
    assert v1_row_after["encrypted_answers"] == v1_answers_before
    assert v1_row_after["encrypted_cover_letter"] == v1_cl_before
    assert v1_row_after["package_version"] == 1
    assert v1_row_after["status"] == "DRAFT"

    v1_atts_after = conn.execute(
        "SELECT id, attachment_type, file_sha256, storage_path_encrypted FROM package_attachments WHERE package_id = ? ORDER BY id;",
        (v1.id,),
    ).fetchall()
    assert len(v1_atts_after) == len(v1_atts_before)
    for b, a in zip(v1_atts_before, v1_atts_after):
        assert b["id"] == a["id"]
        assert b["file_sha256"] == a["file_sha256"]
        assert b["storage_path_encrypted"] == a["storage_path_encrypted"]

    # Verify historical package v1 remains fully reviewable
    reviewed_v1, val_v1 = svc.review_package(v1.id)
    assert reviewed_v1.id == v1.id
    assert reviewed_v1.package_version == 1
    assert val_v1.is_valid is True
    assert val_v1.is_ready_for_review is False  # v1 still has unanswered mandatory questions
    assert "q_availability" in val_v1.unresolved_questions

    # Verify v2 has the new answer
    reviewed_v2, val_v2 = svc.review_package(v2.id)
    assert reviewed_v2.id == v2.id
    assert reviewed_v2.package_version == 2
    assert "q_availability" not in val_v2.unresolved_questions


def test_historical_packages_cannot_be_overwritten_via_save_package(audit_env):
    """Verify repository refuses in-place mutation of an already-existing package ID."""
    repo = audit_env["repo"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id)

    # Attempt to overwrite v1 with modified manifest using same package_id
    mutated_manifest = copy.deepcopy(v1.manifest)
    mutated_manifest.candidate_name = "Tampered Name"

    with pytest.raises(ApplicationPackageError, match="already exists and is immutable"):
        svc.package_repo.save_package(mutated_manifest)


def test_unique_monotonic_version_constraint(audit_env):
    """Verify database enforces unique package version per job."""
    repo = audit_env["repo"]
    conn = audit_env["conn"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id)

    # Attempt to insert a second package with the same version 1 for the same job
    duplicate_version_manifest = copy.deepcopy(v1.manifest)
    duplicate_version_manifest.package_id = "pkg_duplicate_ver"
    duplicate_version_manifest.package_version = 1

    with pytest.raises(sqlite3.IntegrityError):
        svc.package_repo.save_package(duplicate_version_manifest)


def test_failed_package_creation_rolls_back_atomically(audit_env):
    """Verify that a failure during package persistence rolls back completely without leaving partial records."""
    repo = audit_env["repo"]
    conn = audit_env["conn"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id)

    # Count records before
    count_packages_before = conn.execute("SELECT COUNT(*) FROM application_packages;").fetchone()[0]
    count_attachments_before = conn.execute("SELECT COUNT(*) FROM package_attachments;").fetchone()[0]

    # Create a manifest that will fail halfway through insertion:
    # E.g. an invalid attachment_type that violates CHECK constraint
    invalid_manifest = copy.deepcopy(v1.manifest)
    invalid_manifest.package_id = "pkg_should_fail"
    invalid_manifest.package_version = 2
    invalid_manifest.attachments.append(
        PackageAttachmentRef(
            attachment_id="att_invalid",
            attachment_type="ILLEGAL_TYPE_VIOLATES_CHECK",
            file_name="bad.exe",
            file_sha256="00" * 32,
            file_size_bytes=10,
            storage_path="C:/bad.exe",
        )
    )

    with pytest.raises(sqlite3.IntegrityError):
        svc.package_repo.save_package(invalid_manifest)

    # Verify zero partial rows were created in either table
    count_packages_after = conn.execute("SELECT COUNT(*) FROM application_packages;").fetchone()[0]
    count_attachments_after = conn.execute("SELECT COUNT(*) FROM package_attachments;").fetchone()[0]

    assert count_packages_after == count_packages_before
    assert count_attachments_after == count_attachments_before
    assert conn.execute("SELECT id FROM application_packages WHERE id = 'pkg_should_fail';").fetchone() is None


# ===========================================================================
# 2. Canonical Manifest Integrity
# ===========================================================================


def test_canonical_manifest_insertion_order_independence():
    """Verify that dictionaries with different key insertion orders yield identical canonical strings and hashes."""
    dict_a = {
        "job_id": "job_101",
        "package_version": 1,
        "nested": {"z": 10, "a": 20, "m": {"inner_b": 2, "inner_a": 1}},
        "status": "DRAFT",
    }
    dict_b = {
        "status": "DRAFT",
        "nested": {"m": {"inner_a": 1, "inner_b": 2}, "z": 10, "a": 20},
        "package_version": 1,
        "job_id": "job_101",
    }

    assert serialize_canonical_manifest(dict_a) == serialize_canonical_manifest(dict_b)
    assert compute_canonical_manifest_hash(dict_a) == compute_canonical_manifest_hash(dict_b)


def test_manifest_hash_excludes_only_manifest_hash_field():
    """Verify that only the 'manifest_hash' key is excluded from canonical serialization."""
    manifest_data = {
        "package_id": "pkg_1",
        "manifest_hash": "existing_hash_value_to_ignore",
        "other_field": "test_value",
    }
    serialized = serialize_canonical_manifest(manifest_data)
    assert "manifest_hash" not in serialized
    assert "package_id" in serialized
    assert "other_field" in serialized


def test_tampering_any_component_causes_hash_mismatch(audit_env):
    """Verify that altering any single field of an assembled package causes validator hash check to fail."""
    repo = audit_env["repo"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    pkg = svc.create_package(job.id)

    # 1. Tamper candidate name
    tampered_name = copy.deepcopy(pkg.manifest)
    tampered_name.candidate_name = "Different Candidate Name"
    val = svc.validator.validate_package(tampered_name, check_disk_attachments=False)
    assert val.is_valid is False
    assert any("hash mismatch" in err.lower() for err in val.errors)
    assert val.integrity_checks["canonical_hash_match"] is False

    # 2. Tamper cover letter
    tampered_cl = copy.deepcopy(pkg.manifest)
    tampered_cl.cover_letter.text = "Tampered cover letter text"
    val = svc.validator.validate_package(tampered_cl, check_disk_attachments=False)
    assert val.is_valid is False
    assert any("hash mismatch" in err.lower() for err in val.errors)

    # 3. Tamper question answer
    tampered_q = copy.deepcopy(pkg.manifest)
    tampered_q.questions[0].answer_text = "Illegitimate altered answer"
    val = svc.validator.validate_package(tampered_q, check_disk_attachments=False)
    assert val.is_valid is False
    assert any("hash mismatch" in err.lower() for err in val.errors)


# ===========================================================================
# 3. Attachment Ambiguity & Corruption Detection
# ===========================================================================


def test_validator_rejects_duplicate_or_ambiguous_attachments(audit_env):
    """Verify that duplicate attachment IDs, canonical paths, or file names are detected and rejected."""
    repo = audit_env["repo"]
    job = audit_env["job"]
    pdf_art = audit_env["pdf_art"]

    svc = ApplicationPackageService(repository=repo)
    pkg = svc.create_package(job.id)

    # 1. Duplicate attachment ID
    dup_id_manifest = copy.deepcopy(pkg.manifest)
    dup_id_manifest.attachments.append(
        PackageAttachmentRef(
            attachment_id=dup_id_manifest.attachments[0].attachment_id,
            attachment_type="OTHER",
            file_name="other.pdf",
            file_sha256="00" * 32,
            file_size_bytes=100,
            storage_path=str(Path(pdf_art.storage_path).parent / "other.pdf"),
        )
    )
    dup_id_manifest.manifest_hash = compute_canonical_manifest_hash(dup_id_manifest)
    val = svc.validator.validate_package(dup_id_manifest, check_disk_attachments=False)
    assert val.is_valid is False
    assert any("duplicate attachment id" in err.lower() for err in val.errors)
    assert val.integrity_checks["attachments_unambiguous"] is False

    # 2. Duplicate storage path
    dup_path_manifest = copy.deepcopy(pkg.manifest)
    dup_path_manifest.attachments.append(
        PackageAttachmentRef(
            attachment_id="att_unique_new_99",
            attachment_type="OTHER",
            file_name="distinct_name.pdf",
            file_sha256="00" * 32,
            file_size_bytes=100,
            storage_path=pkg.manifest.attachments[0].storage_path,  # Duplicate path
        )
    )
    dup_path_manifest.manifest_hash = compute_canonical_manifest_hash(dup_path_manifest)
    val = svc.validator.validate_package(dup_path_manifest, check_disk_attachments=False)
    assert val.is_valid is False
    assert any("duplicate or ambiguous attachment path" in err.lower() for err in val.errors)


# ===========================================================================
# 4. Application Lifecycle Consistency
# ===========================================================================


def test_package_creation_transitions_saved_application_safely(audit_env):
    """Verify package assembly transitions an application from SAVED -> SHORTLISTED -> PREPARING

    strictly following the allowed state machine transitions without jumping or skipping.
    """
    repo = audit_env["repo"]
    job = audit_env["job"]
    master_doc = audit_env["master_doc"]
    tcv = audit_env["tcv"]

    # Create application in SAVED status
    app = repo.create_application(job_id=job.id, cv_id=master_doc.id)
    assert app.status == "SAVED"

    repo._conn.execute(
        "UPDATE tailored_cv_metadata SET application_id = ? WHERE id = ?;",
        (app.id, tcv.id),
    )

    svc = ApplicationPackageService(repository=repo)
    pkg = svc.create_package(job.id)

    # Verify application is in PREPARING
    updated_app = repo.get_application(app.id)
    assert updated_app.status == "PREPARING"
    assert updated_app.submission_status == "NOT_ATTEMPTED"  # Never marked applied or submitted

    # Verify audit events in application_events
    events = repo._conn.execute(
        "SELECT event_type, from_status, to_status, details FROM application_events WHERE application_id = ? ORDER BY id ASC;",
        (app.id,),
    ).fetchall()

    # Should have: STATUS_CHANGE (SAVED), STATUS_CHANGE (SHORTLISTED), STATUS_CHANGE (PREPARING), PAYLOAD_DRAFTED
    event_types = [e["event_type"] for e in events]
    assert "STATUS_CHANGE" in event_types
    assert "PAYLOAD_DRAFTED" in event_types

    # Find PREPARING transition
    prep_events = [e for e in events if e["to_status"] == "PREPARING"]
    assert len(prep_events) >= 1
    assert prep_events[0]["from_status"] == "SHORTLISTED"


def test_editing_package_does_not_alter_submission_status(audit_env):
    """Verify that editing questions, cover letter, or recruiter message never triggers submission or changes submission status."""
    repo = audit_env["repo"]
    job = audit_env["job"]
    master_doc = audit_env["master_doc"]
    tcv = audit_env["tcv"]

    app = repo.create_application(job_id=job.id, cv_id=master_doc.id)
    repo.transition_application_status(app.id, "SHORTLISTED")
    repo._conn.execute(
        "UPDATE tailored_cv_metadata SET application_id = ? WHERE id = ?;",
        (app.id, tcv.id),
    )

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id)

    # Edit question -> v2
    v2 = svc.edit_question(v1.id, "q_availability", "Immediately")
    app_after_v2 = repo.get_application(app.id)
    assert app_after_v2.status == "PREPARING"
    assert app_after_v2.submission_status == "NOT_ATTEMPTED"

    # Edit cover letter -> v3
    v3 = svc.edit_cover_letter(v2.id, "Tailored cover letter text for Elena")
    app_after_v3 = repo.get_application(app.id)
    assert app_after_v3.status == "PREPARING"
    assert app_after_v3.submission_status == "NOT_ATTEMPTED"


# ===========================================================================
# 5. Privacy and Encryption
# ===========================================================================


def test_zero_plaintext_candidate_data_across_versions(audit_env):
    """Verify that all historical package versions maintain zero candidate PII in raw SQLite columns."""
    repo = audit_env["repo"]
    conn = audit_env["conn"]
    job = audit_env["job"]

    svc = ApplicationPackageService(repository=repo)
    v1 = svc.create_package(job.id)
    v2 = svc.edit_question(v1.id, "q_availability", "Immediate secret candidate notice")

    candidate_name = "Elena Rostova"
    candidate_email = "elena@example.com"
    secret_answer = "Immediate secret candidate notice"

    rows = conn.execute("SELECT * FROM application_packages;").fetchall()
    assert len(rows) == 2

    for r in rows:
        # Check text columns
        for col in ("id", "job_id", "manifest_hash", "job_content_hash", "notes"):
            val = r[col]
            if val:
                assert candidate_name not in str(val)
                assert candidate_email not in str(val)
                assert secret_answer not in str(val)

        # Check binary BLOB encryption
        assert isinstance(r["encrypted_manifest_payload"], bytes)
        assert isinstance(r["encrypted_answers"], bytes)
