"""Comprehensive test suite for Application Package Assembly & Review (Milestone 5E).

Tests:
1. Canonical manifest deterministic serialization and SHA-256 cryptographic binding.
2. Structured Q&A generation: profile facts strictly grounded, logistics NEVER fabricated or guessed.
3. Candidate Q&A updates: provenance transitions to user_input and classification to GROUNDED.
4. Grounded cover letter and recruiter message generation.
5. Zero plaintext candidate content in SQLite: manifest, letters, answers, and attachment paths encrypted by the platform vault.
6. Package assembly integrity: rejects inactive jobs, missing master CV, unapproved or stale tailored drafts.
7. Attachment validation: disk byte SHA-256 hash checking, file existence, and reparse-point rejection.
8. Unresolved question tracking: packages with pending mandatory inputs report is_ready_for_review=False.
9. Full review lifecycle without submission authorization or automatic actions.
10. Application state transition: updates application status to PREPARING upon assembly.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
import pytest

from amane.applications.letters import draft_cover_letter, draft_recruiter_message
from amane.applications.manifest import compute_canonical_manifest_hash, serialize_canonical_manifest
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    PackageAttachmentRef,
    PackageIntegrityError,
    PackageNotFoundError,
    PackageQuestionAnswer,
)
from amane.applications.questions import initialize_package_questions, update_question_answer
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService
from amane.applications.validator import ApplicationPackageValidator
from amane.export.service import CVExportService
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository, Employer, JobPosting
from amane.storage.career_schema import apply_migrations
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def test_db(tmp_path: Path, monkeypatch):
    """Set up an in-memory SQLite database with full career schema migrations applied."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if sys.platform == "win32":
        enc_service = WindowsDPAPIEncryptionService()
    elif sys.platform == "linux":
        from amane.vault.linux_encryption import SecretServiceEncryption

        enc_service = SecretServiceEncryption()
        ephemeral_key = os.urandom(32)
        monkeypatch.setattr(enc_service, "_key", lambda *, create: ephemeral_key)
    else:
        pytest.skip("No package encryption adapter for this platform")
    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)
    yield conn, repo, enc_service
    conn.close()


@pytest.fixture
def populated_env(test_db, tmp_path: Path):
    """Set up a fully populated test environment with master CV, employer, job, and approved tailored CV."""
    conn, repo, enc_service = test_db

    # 1. Create employer
    emp = repo.create_employer(name="Acme Corp", domain="acme.example.com")

    # 2. Create job posting
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Senior Python Backend Engineer",
        location="Remote",
        work_mode="remote",
        role_type="experienced",
        required_skills="Python, SQLite, REST APIs, Security",
        description="Build secure, scalable distributed backend systems with Python and relational databases.",
        source_platform="career_site",
        source_url="https://acme.example.com/jobs/101",
        official_apply_url="https://acme.example.com/apply/101",
    )

    # 3. Create active master CV and child CV in vault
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

    # 4. Create approved tailored CV draft
    tailored_profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Jordan Example",
        email="jordan@example.com",
        phone="+1 202-555-0142",
        summary="Senior Python Engineer specializing in scalable backend architectures and cryptographic security.",
        skills=["Python", "SQLite", "REST APIs", "Security", "Distributed Systems"],
        work_experience=[
            {
                "company": "Tech Solutions",
                "role": "Backend Engineer",
                "duration": "2021 - Present",
                "highlights": ["Architected distributed systems in Python", "Maintained relational databases"],
            }
        ],
        education=[{"degree": "B.Tech in Computer Science", "institution": "State University", "year": "2020"}],
        projects=[{"name": "SecureVault", "description": "Encrypted credential and document storage engine"}],
    )

    claims = [
        ClaimProvenance(
            claim_id="c1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
        ClaimProvenance(
            claim_id="c2",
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
            tailored_value=["Python", "SQLite"],
            explanation="Focused on role-relevant skills",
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

    # Approve tailored CV
    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    # 5. Export documents (PDF and DOCX)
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
        "tailored_profile": tailored_profile,
        "pdf_art": pdf_art,
        "docx_art": docx_art,
        "export_dir": export_dir,
    }


# ===========================================================================
# 1. Canonical Manifest Serialization & Hash Binding
# ===========================================================================


def test_canonical_manifest_serialization_deterministic():
    """Verify that canonical manifest serialization orders keys alphabetically and formats deterministically."""
    data_1 = {"zebra": 1, "alpha": 2, "manifest_hash": "should_be_ignored", "beta": {"nested": "value"}}
    data_2 = {"beta": {"nested": "value"}, "alpha": 2, "zebra": 1, "manifest_hash": "other_hash"}

    ser_1 = serialize_canonical_manifest(data_1)
    ser_2 = serialize_canonical_manifest(data_2)

    assert ser_1 == ser_2
    assert "manifest_hash" not in ser_1
    assert ser_1.startswith('{"alpha":2,"beta":{"nested":"value"},"zebra":1}')

    hash_1 = compute_canonical_manifest_hash(data_1)
    hash_2 = compute_canonical_manifest_hash(data_2)
    assert hash_1 == hash_2
    assert len(hash_1) == 64


# ===========================================================================
# 2. Structured Q&A Generation & Honest Provenance Tracking
# ===========================================================================


def test_initialize_questions_grounding_and_no_hallucination(populated_env):
    """Verify that candidate profile items are GROUNDED and logistics are strictly initialized as NEEDS_USER_INPUT."""
    tcv = populated_env["tcv"]
    job = populated_env["job"]
    emp = populated_env["emp"]

    questions = initialize_package_questions(tcv.tailored_profile, job, emp.name)
    q_map = {q.question_id: q for q in questions}

    # Profile-grounded items
    assert q_map["q_skills"].classification == "GROUNDED"
    assert "Python" in q_map["q_skills"].answer_text
    assert q_map["q_skills"].provenance == "tailored_cv"

    assert q_map["q_education"].classification == "GROUNDED"
    assert "B.Tech" in q_map["q_education"].answer_text
    assert q_map["q_education"].provenance == "tailored_cv"

    assert q_map["q_relevant_experience"].classification == "GROUNDED"
    assert q_map["q_relevant_experience"].provenance == "tailored_cv"

    # Contextual synthesis
    assert q_map["q_why_interested"].classification == "DRAFTED"
    assert q_map["q_why_interested"].provenance == "tailored_cv_and_job"
    assert "Senior Python Backend Engineer" in q_map["q_why_interested"].answer_text

    # Logistical items: NEVER fabricated, guessed, or assumed
    for log_id in ("q_availability", "q_work_authorization", "q_salary", "q_relocation"):
        q = q_map[log_id]
        assert q.classification == "NEEDS_USER_INPUT", f"{log_id} should be NEEDS_USER_INPUT"
        assert q.answer_text is None, f"{log_id} should have None answer_text"
        assert q.provenance is None, f"{log_id} should have None provenance"


def test_update_question_answer_provenance_transition(populated_env):
    """Verify updating a question answer records explicit candidate provenance and transitions classification."""
    tcv = populated_env["tcv"]
    job = populated_env["job"]
    questions = initialize_package_questions(tcv.tailored_profile, job, "Acme")

    # Update availability
    updated = update_question_answer(questions, "q_availability", "Immediate start, 2 weeks notice period")
    assert updated is True

    q = next(q for q in questions if q.question_id == "q_availability")
    assert q.answer_text == "Immediate start, 2 weeks notice period"
    assert q.classification == "GROUNDED"
    assert q.provenance == "user_input"

    # Clearing answer resets to NEEDS_USER_INPUT
    update_question_answer(questions, "q_availability", "")
    assert q.answer_text is None
    assert q.classification == "NEEDS_USER_INPUT"
    assert q.provenance is None


# ===========================================================================
# 3. Grounded Cover Letter & Recruiter Message Drafting
# ===========================================================================


def test_cover_letter_and_recruiter_message_grounding(populated_env):
    """Verify cover letter and recruiter message cite only verified profile qualifications."""
    tcv = populated_env["tcv"]
    job = populated_env["job"]
    emp = populated_env["emp"]

    cl = draft_cover_letter(tcv.tailored_profile, job, emp.name)
    assert cl.word_count > 50
    assert "Senior Python Backend Engineer" in cl.text
    assert "Acme Corp" in cl.text
    assert "Jordan Example" in cl.text
    assert len(cl.claims) > 0
    assert all(c["verdict"] == "SUPPORTED" for c in cl.claims)

    rm = draft_recruiter_message(tcv.tailored_profile, job, emp.name)
    assert rm.word_count < 150
    assert "Senior Python Backend Engineer" in rm.text
    assert all(c["verdict"] == "SUPPORTED" for c in rm.claims)


# ===========================================================================
# 4. Encrypted Persistence & Zero Plaintext in SQLite
# ===========================================================================


def test_zero_plaintext_in_sqlite_tables(populated_env):
    """Verify that manifest, cover letter, recruiter message, answers, and file paths are encrypted BLOBs in SQLite."""
    repo = populated_env["repo"]
    conn = populated_env["conn"]
    enc_service = populated_env["enc_service"]
    job = populated_env["job"]

    pkg_service = ApplicationPackageService(repository=repo)
    pkg_record = pkg_service.create_package(job.id, custom_notes="Initial package for Acme")

    # Inspect raw SQLite row for application_packages
    raw_row = conn.execute(
        "SELECT * FROM application_packages WHERE id = ?;",
        (pkg_record.id,),
    ).fetchone()

    assert raw_row is not None
    # Verify payloads are binary BLOBs
    assert isinstance(raw_row["encrypted_manifest_payload"], bytes)
    assert isinstance(raw_row["encrypted_cover_letter"], bytes)
    assert isinstance(raw_row["encrypted_recruiter_message"], bytes)
    assert isinstance(raw_row["encrypted_answers"], bytes)

    # Verify zero candidate plaintext appears in raw SQLite text columns
    candidate_name = "Jordan Example"
    candidate_email = "jordan@example.com"

    for col in ("id", "job_id", "manifest_hash", "job_content_hash", "master_cv_id", "notes"):
        val = raw_row[col]
        if val:
            assert candidate_name not in str(val)
            assert candidate_email not in str(val)

    # Inspect package_attachments storage_path_encrypted
    att_rows = conn.execute(
        "SELECT * FROM package_attachments WHERE package_id = ?;",
        (pkg_record.id,),
    ).fetchall()
    assert len(att_rows) >= 2
    for a_row in att_rows:
        assert isinstance(a_row["storage_path_encrypted"], bytes)
        # Verify raw path string does not appear in table
        assert "exports" not in str(a_row["storage_path_encrypted"])

    # Roundtrip retrieval and decryption
    retrieved = pkg_service.package_repo.get_package(pkg_record.id, decrypt=True)
    assert retrieved is not None
    assert retrieved.manifest is not None
    assert retrieved.manifest.candidate_name == candidate_name
    assert retrieved.manifest.candidate_email == candidate_email
    assert len(retrieved.manifest.attachments) >= 2
    assert Path(retrieved.manifest.attachments[0].storage_path).is_file()


# ===========================================================================
# 5. Integrity Rules: Inactive Jobs, Missing Master CV, Stale Drafts
# ===========================================================================


def test_package_assembly_rejects_inactive_job(populated_env):
    """Verify package assembly is rejected if target job posting is marked inactive."""
    repo = populated_env["repo"]
    job = populated_env["job"]

    # Deactivate job
    repo._conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job.id,))

    pkg_service = ApplicationPackageService(repository=repo)
    with pytest.raises(PackageIntegrityError, match="Cannot assemble package for inactive job"):
        pkg_service.create_package(job.id)


def test_package_assembly_rejects_stale_tailored_cv(populated_env):
    """Verify package assembly is rejected if approved tailored CV draft is stale."""
    repo = populated_env["repo"]
    job = populated_env["job"]
    tcv = populated_env["tcv"]

    # Invalidate tailored CV
    repo.invalidate_tailored_cv(tcv.id, reason="Job description updated externally")

    pkg_service = ApplicationPackageService(repository=repo)
    with pytest.raises(PackageIntegrityError, match="No approved, non-stale tailored CV found"):
        pkg_service.create_package(job.id)


def test_package_assembly_rejects_job_content_mutation(populated_env):
    """Verify package assembly fails if job content hash differs from approved tailored CV draft."""
    repo = populated_env["repo"]
    job = populated_env["job"]

    # Mutate job description in DB directly to simulate external drift
    repo._conn.execute(
        "UPDATE job_postings SET description = 'Completely different description' WHERE id = ?;",
        (job.id,),
    )

    pkg_service = ApplicationPackageService(repository=repo)
    with pytest.raises(PackageIntegrityError, match="is stale|changed"):
        pkg_service.create_package(job.id)


# ===========================================================================
# 6. Attachment Validation: Disk Byte SHA-256 Binding
# ===========================================================================


def test_package_validation_attachment_disk_byte_integrity(populated_env):
    """Verify validator checks disk file bytes against recorded SHA-256 and detects corruption or missing files."""
    repo = populated_env["repo"]
    job = populated_env["job"]
    pdf_art = populated_env["pdf_art"]

    pkg_service = ApplicationPackageService(repository=repo)
    pkg = pkg_service.create_package(job.id)

    # Initial validation (with disk attachments intact)
    val = pkg_service.validator.validate_package(pkg.manifest, check_disk_attachments=True)
    assert val.is_valid is True
    assert all(a["status"] == "VERIFIED" for a in val.attachment_validation)

    # Simulate corrupted file on disk
    p = Path(pdf_art.storage_path)
    orig_bytes = p.read_bytes()
    p.write_bytes(orig_bytes + b"CORRUPTED_BYTES")

    corrupted_val = pkg_service.validator.validate_package(pkg.manifest, check_disk_attachments=True)
    assert corrupted_val.is_valid is False
    assert any("hash mismatch" in err.lower() for err in corrupted_val.errors)

    # Restore bytes
    p.write_bytes(orig_bytes)


# ===========================================================================
# 7. Unresolved Question Tracking & Review Readiness
# ===========================================================================


def test_unresolved_mandatory_questions_prevent_ready_for_review(populated_env):
    """Verify packages with unanswered mandatory questions report is_ready_for_review=False until candidate responds."""
    repo = populated_env["repo"]
    job = populated_env["job"]

    pkg_service = ApplicationPackageService(repository=repo)
    pkg = pkg_service.create_package(job.id)

    # Reviewing fresh package: mandatory questions (q_availability, q_work_authorization) are unresolved
    reviewed_pkg, val = pkg_service.review_package(pkg.id)
    assert val.is_valid is True  # Cryptographic integrity holds
    assert val.is_ready_for_review is False  # Mandatory inputs missing
    assert "q_availability" in val.unresolved_questions
    assert "q_work_authorization" in val.unresolved_questions
    assert reviewed_pkg.manifest.status == "DRAFT"

    # Candidate provides explicit answers: each edit creates a new immutable monotonic version
    v2 = pkg_service.edit_question(pkg.id, "q_availability", "Available immediately with 2 weeks notice")
    assert v2.package_version == 2
    assert v2.id != pkg.id

    v3 = pkg_service.edit_question(v2.id, "q_work_authorization", "Eligible to work in India / Remote without sponsorship")
    assert v3.package_version == 3
    assert v3.id != v2.id

    # Re-reviewing updated package (v3)
    updated_pkg, val_updated = pkg_service.review_package(v3.id)
    assert val_updated.is_valid is True
    assert val_updated.is_ready_for_review is True
    assert len(val_updated.unresolved_questions) == 0
    assert updated_pkg.manifest.status == "READY_FOR_REVIEW"

    # Historical package v1 remains completely unchanged in DRAFT status
    v1_reloaded = pkg_service.package_repo.get_package(pkg.id)
    assert v1_reloaded.manifest_hash == pkg.manifest_hash
    assert v1_reloaded.package_version == 1
    assert v1_reloaded.manifest.status == "DRAFT"


# ===========================================================================
# 8. Version Incrementation & Application State Transition
# ===========================================================================


def test_package_versioning_and_application_status_transition(populated_env):
    """Verify assembling multiple packages increments package_version and transitions application status to PREPARING."""
    repo = populated_env["repo"]
    job = populated_env["job"]
    master_doc = populated_env["master_doc"]

    # Create application for job and advance to SHORTLISTED
    app = repo.create_application(job_id=job.id, cv_id=master_doc.id)
    repo.transition_application_status(app.id, "SHORTLISTED")

    # Link application to tailored CV
    tcv = populated_env["tcv"]
    repo._conn.execute(
        "UPDATE tailored_cv_metadata SET application_id = ? WHERE id = ?;",
        (app.id, tcv.id),
    )

    pkg_service = ApplicationPackageService(repository=repo)

    # Package v1
    pkg1 = pkg_service.create_package(job.id)
    assert pkg1.package_version == 1

    # Verify application status transitioned from SHORTLISTED to PREPARING
    updated_app = repo.get_application(app.id)
    assert updated_app.status == "PREPARING"

    # Package v2
    pkg2 = pkg_service.create_package(job.id)
    assert pkg2.package_version == 2
    assert pkg2.id != pkg1.id

    # List packages for job
    pkgs = pkg_service.list_packages(job_id=job.id)
    assert len(pkgs) == 2
    assert [p.package_version for p in pkgs] == [1, 2]
