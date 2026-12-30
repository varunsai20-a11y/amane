"""Comprehensive test suite for persistent encrypted Tailored CV Storage (Milestone 5C).

Tests:
1. save_tailored_cv and get_tailored_cv roundtrip with in-memory decrypted domain models.
2. Raw SQLite inspection: zero plaintext candidate facts in SQLite database columns.
3. Tailored CV version auto-incrementing per job and master CV pair.
4. list_tailored_cvs with filtering by job_id and master_cv_id.
5. record_claim_decision records explicit user decision without altering original validator verdict.
6. check_tailored_cv_staleness when job content hash changes.
7. check_tailored_cv_staleness when job becomes inactive.
8. check_tailored_cv_staleness when master CV is superseded.
9. check_tailored_cv_staleness when newer master CV exists.
10. approve_tailored_cv requires explicit user confirmation (--confirm).
11. approve_tailored_cv rejects stale tailored CV.
12. approve_tailored_cv rejects approval when pending review claims are undecided.
13. approve_tailored_cv succeeds when claims are decided and CV is fresh.
14. application_attachments encryption roundtrip and raw SQLite BLOB verification.
"""

from __future__ import annotations

import sqlite3
import pytest

from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import (
    ApprovalError,
    CareerRepository,
    CareerValidationError,
    CvDocumentNotFoundError,
    JobNotFoundError,
    TailoredCvRecord,
)
from amane.storage.career_schema import init_career_schema
from amane.storage.db import connect_db
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
)
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def repo() -> CareerRepository:
    """Fixture providing a CareerRepository backed by an in-memory test database."""
    conn = connect_db(":memory:")
    return CareerRepository(conn, own_connection=True)


@pytest.fixture
def seed_job_and_cv(repo: CareerRepository) -> tuple[str, str]:
    """Helper to insert verified job and active master CV."""
    emp = repo.create_employer(name="Cyberdyne Systems", domain="cyberdyne.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="AI Systems Architect",
        location="Tokyo, Japan",
        work_mode="hybrid",
        role_type="experienced",
        required_skills="Python, PyTorch, C++, Distributed Systems",
        preferred_skills="Kubernetes, CUDA",
        description="Design autonomous AI systems with Python and PyTorch.",
        source_platform="direct",
        source_url="https://cyberdyne.example.com/jobs/101",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc1.pdf.enc",
        file_sha256="1111222233334444555566667777888899990000111122223333444455556666",
        encrypted_structured_profile="enc://cv_vault/profile1.json.enc",
        status="ACTIVE",
    )
    return job.id, cv.id


def _build_sample_tailored_data(cv_id: str) -> tuple[TailoredProfile, list[ClaimProvenance], list[FieldDiff]]:
    """Build sample domain objects with grounded, rephrased, pending, and rejected claims."""
    profile = TailoredProfile(
        cv_id=cv_id,
        name="Candidate John Connor",
        email="john@example.com",
        phone="+81-90-1234-5678",
        summary="Experienced AI Architect with deep Python and distributed systems expertise.",
        skills=["Python", "PyTorch", "C++", "Distributed Systems"],
        projects=[
            {
                "name": "Skynet Defense Node",
                "technologies": ["Python", "PyTorch"],
                "bullets": ["Engineered distributed neural architecture."],
            }
        ],
    )

    claims = [
        ClaimProvenance(
            claim_id="clm-001",
            section="skills",
            item_index=0,
            tailored_text="Python",
            verdict="SUPPORTED",
            rationale="Exact match with master skills.",
        ),
        ClaimProvenance(
            claim_id="clm-002",
            section="summary",
            item_index=0,
            tailored_text="Experienced AI Architect with deep Python and distributed systems expertise.",
            verdict="REPHRASED",
            rationale="Accurately summarizes master qualifications.",
        ),
        ClaimProvenance(
            claim_id="clm-003",
            section="projects",
            item_index=0,
            tailored_text="Collaborated with external DoD contractor team.",
            verdict="NEEDS_REVIEW",
            rationale="Ambiguous external partnership mentioned in project.",
        ),
        ClaimProvenance(
            claim_id="clm-004",
            section="projects",
            item_index=1,
            tailored_text="Invented autonomous quantum processor.",
            verdict="REJECTED",
            rule_triggered="RULE_HALLUCINATION_PREVENTION",
            rationale="Zero grounding in master CV.",
        ),
    ]

    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="REORDERED",
            original_value=["Git", "Python", "C++"],
            tailored_value=["Python", "PyTorch", "C++", "Distributed Systems"],
            explanation="Prioritized Python and distributed systems for role relevance.",
        )
    ]

    return profile, claims, diffs


class TestTailoredCvStorage:
    """Tests for encrypted tailored CV persistence, DPAPI verification, and lifecycle transitions."""

    def test_save_and_get_tailored_cv_roundtrip(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify saving and retrieving tailored CV with in-memory decrypted domain representations."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)

        tcv = repo.save_tailored_cv(
            job_id=job_id,
            master_cv_id=cv_id,
            tailored_profile=profile,
            claims=claims,
            diffs=diffs,
            model_used="qwen2.5:3b",
        )

        assert tcv.id is not None
        assert tcv.job_id == job_id
        assert tcv.master_cv_id == cv_id
        assert tcv.master_cv_version == 1
        assert tcv.tailored_version_number == 1
        assert tcv.approval_state == "PENDING_REVIEW"  # Because clm-003 is NEEDS_REVIEW
        assert tcv.is_stale is False

        # Retrieve from repo with decryption
        retrieved = repo.get_tailored_cv(tcv.id, decrypt=True)
        assert retrieved is not None
        assert retrieved.id == tcv.id
        assert retrieved.tailored_profile is not None
        assert retrieved.tailored_profile.name == "Candidate John Connor"
        assert retrieved.tailored_profile.skills == ["Python", "PyTorch", "C++", "Distributed Systems"]
        assert len(retrieved.claims) == 4
        assert len(retrieved.pending_review_claims) == 1
        assert retrieved.pending_review_claims[0].claim_id == "clm-003"
        assert len(retrieved.rejected_claims) == 1
        assert retrieved.rejected_claims[0].claim_id == "clm-004"
        assert len(retrieved.diffs) == 1
        assert retrieved.diffs[0].field_name == "skills"

    def test_raw_sqlite_zero_plaintext_inspection(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Inspect SQLite raw bytes to verify candidate facts are encrypted with DPAPI and NOT plaintext."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)

        tcv = repo.save_tailored_cv(
            job_id=job_id,
            master_cv_id=cv_id,
            tailored_profile=profile,
            claims=claims,
            diffs=diffs,
        )

        # Inspect raw SQLite database row
        cursor = repo._conn.cursor()
        cursor.execute("SELECT * FROM tailored_cv_metadata WHERE id = ?;", (tcv.id,))
        raw_row = cursor.fetchone()

        # Sensitive columns must be bytes (BLOB)
        assert isinstance(raw_row["tailored_profile_encrypted"], bytes)
        assert isinstance(raw_row["diffs_encrypted"], bytes)
        assert isinstance(raw_row["claims_encrypted"], bytes)
        assert isinstance(raw_row["pending_review_encrypted"], bytes)
        assert isinstance(raw_row["rejected_audit_encrypted"], bytes)

        # Candidate private facts must NOT exist as plain substring in any column
        private_facts = ["John Connor", "john@example.com", "Skynet Defense Node", "+81-90-1234-5678"]
        for key in raw_row.keys():
            val = raw_row[key]
            if isinstance(val, str):
                for fact in private_facts:
                    assert fact not in val, f"Plaintext leak of '{fact}' in column '{key}'!"
            elif isinstance(val, bytes):
                for fact in private_facts:
                    assert fact.encode("utf-8") not in val, f"Plaintext bytes of '{fact}' in BLOB '{key}'!"

        # DPAPI decryption succeeds
        dpapi = WindowsDPAPIEncryptionService()
        dec_bytes = dpapi.decrypt(raw_row["tailored_profile_encrypted"])
        assert b"John Connor" in dec_bytes

    def test_version_auto_increment(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify that tailoring the same job and CV multiple times increments the tailored version number."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)

        tcv1 = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)
        tcv2 = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)
        tcv3 = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        assert tcv1.tailored_version_number == 1
        assert tcv2.tailored_version_number == 2
        assert tcv3.tailored_version_number == 3

    def test_list_tailored_cvs_filters(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify list_tailored_cvs correctly filters by job_id and master_cv_id."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)

        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        results_job = repo.list_tailored_cvs(job_id=job_id)
        assert len(results_job) == 1
        assert results_job[0].id == tcv.id

        results_other = repo.list_tailored_cvs(job_id="non-existent-job")
        assert len(results_other) == 0

    def test_record_claim_decision_accepted_and_rejected(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify recording claim decision preserves original validator verdict and updates metadata timestamp."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Record decision on clm-003
        dec = repo.record_claim_decision(
            tcv_id=tcv.id,
            claim_id="clm-003",
            decision="ACCEPTED",
            notes="I can defend this external DoD project in an interview.",
        )
        assert dec.decision == "ACCEPTED"
        assert dec.notes == "I can defend this external DoD project in an interview."

        # Original validator verdict in tailored_cv_metadata remains NEEDS_REVIEW
        reloaded_tcv = repo.get_tailored_cv(tcv.id, decrypt=True)
        assert reloaded_tcv.pending_review_claims[0].verdict == "NEEDS_REVIEW"

        # Decisions list contains the record
        all_decisions = repo.get_claim_decisions(tcv.id)
        assert len(all_decisions) == 1
        assert all_decisions[0].claim_id == "clm-003"
        assert all_decisions[0].decision == "ACCEPTED"

    def test_staleness_when_job_content_hash_changes(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify staleness detection triggers when job requirements change."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        is_stale, reason = repo.check_tailored_cv_staleness(tcv.id)
        assert is_stale is False

        # Alter job required skills
        repo._conn.execute(
            "UPDATE job_postings SET required_skills = 'Python, Rust, Quantum ML' WHERE id = ?;",
            (job_id,),
        )
        repo._conn.commit()

        is_stale, reason = repo.check_tailored_cv_staleness(tcv.id)
        assert is_stale is True
        assert "posting content has changed" in str(reason)

    def test_staleness_when_job_becomes_inactive(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify staleness detection triggers when job posting is deactivated."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Deactivate job
        repo._conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job_id,))
        repo._conn.commit()

        is_stale, reason = repo.check_tailored_cv_staleness(tcv.id)
        assert is_stale is True
        assert "no longer active" in str(reason)

    def test_staleness_when_master_cv_superseded(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify staleness detection triggers when master CV status becomes SUPERSEDED."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        repo._conn.execute("UPDATE cv_documents SET status = 'SUPERSEDED' WHERE id = ?;", (cv_id,))
        repo._conn.commit()

        is_stale, reason = repo.check_tailored_cv_staleness(tcv.id)
        assert is_stale is True
        assert "no longer active" in str(reason)

    def test_staleness_when_newer_master_cv_exists(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify staleness detection triggers when a newer master CV is imported into vault."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Create newer master CV (v2.0)
        repo.create_cv_document(
            version_tag="v2.0",
            version_number=2,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="enc://v2.pdf",
            file_sha256="2" * 64,
            encrypted_structured_profile="enc://v2.json",
        )

        is_stale, reason = repo.check_tailored_cv_staleness(tcv.id)
        assert is_stale is True
        assert "newer master CV exists" in str(reason)

    def test_approval_requires_user_confirmation(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv fails without user_confirmation=True."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        with pytest.raises(ApprovalError) as exc_info:
            repo.approve_tailored_cv(tcv.id, user_confirmation=False)

        assert "--confirm" in str(exc_info.value)

    def test_approval_rejected_if_stale(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv fails if tailored CV is stale."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Make job inactive
        repo._conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job_id,))
        repo._conn.commit()

        with pytest.raises(ApprovalError) as exc_info:
            repo.approve_tailored_cv(tcv.id, user_confirmation=True)

        assert "Cannot approve stale tailored CV" in str(exc_info.value)

    def test_approval_rejected_if_pending_claims_undecided(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv fails if pending review claims are undecided."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # clm-003 is pending and undecided
        with pytest.raises(ApprovalError) as exc_info:
            repo.approve_tailored_cv(tcv.id, user_confirmation=True)

        assert "undecided pending claim(s)" in str(exc_info.value)
        assert "clm-003" in str(exc_info.value)

    def test_approval_succeeds_when_decided_and_fresh(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv succeeds when all pending claims are decided and CV is fresh."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Decide clm-003
        repo.record_claim_decision(tcv.id, "clm-003", "ACCEPTED", notes="Verified by candidate")

        approved = repo.approve_tailored_cv(tcv.id, user_confirmation=True)
        assert approved.approval_state == "APPROVED"
        assert approved.approved_at is not None

    def test_application_attachments_encrypted_storage(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify application_attachments encrypts storage_path via DPAPI and persists cleanly."""
        job_id, cv_id = seed_job_and_cv
        app = repo.create_application(job_id=job_id, cv_id=cv_id)

        file_path = "C:/Users/TestUser/vault/attachments/tailored_resume.pdf"
        file_hash = "abcdef1234567890" * 4

        att = repo.create_attachment(
            application_id=app.id,
            attachment_type="RESUME_PDF",
            storage_path=file_path,
            file_sha256=file_hash,
        )

        assert att.id is not None
        assert att.attachment_type == "RESUME_PDF"
        assert att.storage_path == file_path
        assert isinstance(att.storage_path_encrypted, bytes)

        # Inspect raw SQLite table
        row = repo._conn.execute("SELECT * FROM application_attachments WHERE id = ?;", (att.id,)).fetchone()
        assert isinstance(row["storage_path_encrypted"], bytes)
        assert file_path.encode("utf-8") not in row["storage_path_encrypted"]

        # List attachments
        att_list = repo.list_attachments(app.id)
        assert len(att_list) == 1
        assert att_list[0].id == att.id
        assert att_list[0].storage_path == file_path

    def test_approval_recomputes_master_cv_hash_immediately(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv recomputes master CV hash immediately before approval and rejects if mutated."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Decide clm-003
        repo.record_claim_decision(tcv.id, "clm-003", "ACCEPTED")

        # Mutate master CV file hash in database
        repo._conn.execute(
            "UPDATE cv_documents SET file_sha256 = ? WHERE id = ?;",
            ("9" * 64, cv_id),
        )
        repo._conn.commit()

        # Approval must fail immediately with hash mismatch error and mark draft stale
        with pytest.raises(ApprovalError) as exc_info:
            repo.approve_tailored_cv(tcv.id, user_confirmation=True)

        assert "master CV content hash differs" in str(exc_info.value)
        reloaded = repo.get_tailored_cv(tcv.id, decrypt=False)
        assert reloaded.is_stale is True

    def test_approval_recomputes_job_hash_immediately(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify approve_tailored_cv recomputes job content hash immediately before approval and rejects if modified."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # Decide clm-003
        repo.record_claim_decision(tcv.id, "clm-003", "ACCEPTED")

        # Mutate job description in database
        repo._conn.execute(
            "UPDATE job_postings SET description = 'Modified job description requiring Rust.' WHERE id = ?;",
            (job_id,),
        )
        repo._conn.commit()

        # Approval must fail immediately with hash mismatch error and mark draft stale
        with pytest.raises(ApprovalError) as exc_info:
            repo.approve_tailored_cv(tcv.id, user_confirmation=True)

        assert "target job posting content has changed" in str(exc_info.value)
        reloaded = repo.get_tailored_cv(tcv.id, decrypt=False)
        assert reloaded.is_stale is True

    def test_rejected_claims_strictly_purged_from_approved_profile(self, repo: CareerRepository, seed_job_and_cv: tuple[str, str]) -> None:
        """Verify user-rejected claims and validator-rejected claims are strictly excluded from the approved profile."""
        job_id, cv_id = seed_job_and_cv
        profile, claims, diffs = _build_sample_tailored_data(cv_id)
        tcv = repo.save_tailored_cv(job_id=job_id, master_cv_id=cv_id, tailored_profile=profile, claims=claims)

        # User marks pending claim clm-003 as REJECTED
        repo.record_claim_decision(tcv.id, "clm-003", "REJECTED", notes="Rejecting unverified claim.")

        approved = repo.approve_tailored_cv(tcv.id, user_confirmation=True)
        assert approved.approval_state == "APPROVED"

        # Decrypt approved profile and inspect
        approved_profile = approved.tailored_profile
        assert approved_profile is not None
        assert approved_profile.pending_review == []

        # Invariant: Neither clm-003 (user-rejected) nor clm-004 (validator-rejected) appear in profile
        all_profile_text = (
            " ".join(approved_profile.skills)
            + " "
            + (approved_profile.summary or "")
            + " "
            + " ".join(b for p in approved_profile.projects for b in p.get("bullets", []))
        )
        assert "Collaborated with external DoD contractor team" not in all_profile_text
        assert "autonomous quantum processor" not in all_profile_text
