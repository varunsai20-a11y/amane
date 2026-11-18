"""Comprehensive test suite for Interactive Tailoring Review, Decision & Approval CLI (Milestone 5C).

Tests:
1. /jobs tailor <job_id> generates and persists draft, reporting draft ID and review instructions.
2. /jobs tailor review <tcv_id> displays in-memory decrypted comparison, verdicts, pending claims, and rejected audit.
3. /jobs tailor review with invalid ID displays graceful error.
4. /jobs tailor decide records explicit decision and optional note, preserving validator verdict.
5. /jobs tailor decide validates decision argument (accept / reject).
6. /jobs tailor approve without --confirm displays warning.
7. /jobs tailor approve --confirm fails when pending review claims are undecided.
8. /jobs tailor approve --confirm fails when tailored CV is stale.
9. /jobs tailor approve --confirm succeeds when all pending claims are decided and CV is fresh.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock
import pytest

from amane.cli import handle_jobs_command
from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
)
from amane.tailoring.service import CVTailoringService
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from amane.vault.service import CVVaultService


@pytest.fixture
def repo() -> CareerRepository:
    """Fixture providing an in-memory repository with career schema initialized."""
    conn = connect_db(":memory:")
    return CareerRepository(conn, own_connection=True)


@pytest.fixture
def test_setup(repo: CareerRepository) -> tuple[str, str]:
    """Helper fixture creating employer, job, and master CV document."""
    emp = repo.create_employer(name="Acme Robotics", domain="acme.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Autonomous Systems Engineer",
        location="Bengaluru, India",
        work_mode="onsite",
        role_type="experienced",
        required_skills="Python, ROS, Computer Vision, Docker",
        preferred_skills="C++, SLAM",
        description="Develop autonomous robotic navigation systems using Python, ROS, and Computer Vision.",
        source_platform="lever",
        source_url="https://jobs.lever.co/acme/101",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="1234567890abcdef" * 4,
        encrypted_structured_profile="enc://cv_vault/prof.json.enc",
        status="ACTIVE",
    )
    return job.id, cv.id


def _create_mock_tailoring_service(
    repo: CareerRepository,
    job_id: str,
    cv_id: str,
    include_pending: bool = True,
    include_rejected: bool = True,
) -> MagicMock:
    """Helper creating mock tailoring service returning predictable TailoringResult."""
    profile = TailoredProfile(
        cv_id=cv_id,
        name="Candidate Jane Doe",
        summary="Experienced robotics engineer specializing in autonomous systems with Python and ROS.",
        skills=["Python", "ROS", "Computer Vision", "Docker"],
        projects=[
            {
                "name": "RoboNav SLAM",
                "technologies": ["Python", "ROS"],
                "bullets": ["Implemented real-time visual navigation pipeline."],
            }
        ],
    )

    claims = [
        ClaimProvenance(
            claim_id="clm-1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            verdict="SUPPORTED",
            rationale="Direct match with master profile.",
        ),
        ClaimProvenance(
            claim_id="clm-2",
            section="summary",
            item_index=0,
            tailored_text="Experienced robotics engineer specializing in autonomous systems with Python and ROS.",
            verdict="REPHRASED",
            rationale="Accurate rephrasing of master facts.",
        ),
    ]

    if include_pending:
        claims.append(
            ClaimProvenance(
                claim_id="clm-3",
                section="projects",
                item_index=0,
                tailored_text="Achieved zero-collision navigation across 100 test runs.",
                verdict="NEEDS_REVIEW",
                rationale="Unverified benchmark metric requiring candidate confirmation.",
            )
        )

    if include_rejected:
        claims.append(
            ClaimProvenance(
                claim_id="clm-4",
                section="skills",
                item_index=4,
                tailored_text="Quantum Computing",
                verdict="REJECTED",
                rule_triggered="RULE_HALLUCINATION_PREVENTION",
                rationale="Not present in master CV facts.",
            )
        )

    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="REORDERED",
            original_value=["Git", "Python", "ROS"],
            tailored_value=["Python", "ROS", "Computer Vision", "Docker"],
            explanation="Reordered skills for target job alignment.",
        )
    ]

    mock_svc = MagicMock(spec=CVTailoringService)

    # When tailor_for_job is called, persist to repo and return result
    def _tailor(jid: str, persist: bool = True):
        from amane.matching.extractor import compute_job_matching_content_hash
        from amane.tailoring.models import TailoringResult

        job = repo.get_job_posting(jid)
        h = compute_job_matching_content_hash(job)
        tcv = repo.save_tailored_cv(
            job_id=jid,
            master_cv_id=cv_id,
            tailored_profile=profile,
            claims=claims,
            diffs=diffs,
            model_used="qwen2.5:3b",
        )
        return TailoringResult(
            job_id=jid,
            job_content_hash=h,
            master_cv_id=cv_id,
            master_cv_version=1,
            tailored_profile=profile,
            claims=claims,
            diffs=diffs,
            model_used="qwen2.5:3b",
            generation_summary="Generated successfully.",
            generation_status="SUCCESS",
            tailored_cv_id=tcv.id,
        )

    mock_svc.tailor_for_job.side_effect = _tailor
    return mock_svc


class TestInteractiveTailoringCLI:
    """Test suite for CLI interaction with tailored CV drafts, review, decide, and approval."""

    def test_01_tailor_command_generates_and_persists_draft(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify /jobs tailor <job_id> outputs draft ID and guidance for review/decide/approve."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor {job_id}",
            repository=mock_repo_holder,
            print_fn=output.append,
            tailoring_service=t_svc,
        )

        full_output = "\n".join(output)
        assert "[CV Tailoring Engine] Tailored Profile for Autonomous Systems Engineer" in full_output
        assert "Tailored CV ID:" in full_output
        assert "Next Steps:" in full_output
        assert "/jobs tailor review" in full_output
        assert "/jobs tailor decide" in full_output
        assert "/jobs tailor approve" in full_output

        # Verify persisted in repo
        tailored_records = repo.list_tailored_cvs(job_id=job_id)
        assert len(tailored_records) == 1

    def test_02_tailor_review_command(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify /jobs tailor review <tcv_id> decrypts in-memory and displays review details."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)

        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id
        assert tcv_id is not None

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor review {tcv_id}",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert f"[Tailored CV Review] Autonomous Systems Engineer (ID: {tcv_id})" in full_output
        assert "Approval State:      [PENDING_REVIEW]" in full_output
        assert "Staleness Status:    [CURRENT]" in full_output
        assert "Target Job:          Autonomous Systems Engineer at Acme Robotics" in full_output
        assert "[Section Diffs & Adjustments]" in full_output
        assert "skills: [REORDERED]" in full_output
        assert "[Pending Review Claims (1) - Isolated from Usable Draft]:" in full_output
        assert "Claim ID: clm-3 [AWAITING DECISION]" in full_output
        assert "[Rejected Audit Log (1 ungrounded claims purged)]:" in full_output
        assert "Quantum Computing" in full_output

    def test_03_tailor_review_not_found(self, repo: CareerRepository) -> None:
        """Verify /jobs tailor review with unknown ID reports clean error."""
        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg="tailor review non-existent-tcv-id",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Jobs Tailoring Error] Tailored CV 'non-existent-tcv-id' not found." in full_output

    def test_04_tailor_decide_records_decision_and_updates_review(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify /jobs tailor decide records decision and subsequent review shows DECIDED."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        # Decide accept on clm-3
        handle_jobs_command(
            cmd_arg=f"tailor decide {tcv_id} clm-3 accept Confirmed from test logs",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Tailored CV Decision Recorded]" in full_output
        assert "Claim ID:        clm-3" in full_output
        assert "Decision:        [ACCEPTED]" in full_output

        # Now review again: should display DECIDED: ACCEPTED and user note
        output.clear()
        handle_jobs_command(
            cmd_arg=f"tailor review {tcv_id}",
            repository=mock_repo_holder,
            print_fn=output.append,
        )
        rev_output = "\n".join(output)
        assert "Claim ID: clm-3 [DECIDED: ACCEPTED]" in rev_output
        assert "User Note: Confirmed from test logs" in rev_output

    def test_05_tailor_decide_validates_decision_argument(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify /jobs tailor decide rejects invalid decision arguments."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor decide {tcv_id} clm-3 maybe",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "Decision must be 'accept' or 'reject'" in full_output

    def test_06_tailor_approve_without_confirm_warns(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify /jobs tailor approve requires --confirm flag."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor approve {tcv_id}",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Approval Warning] Approving tailored CV" in full_output
        assert "--confirm" in full_output

    def test_07_tailor_approve_fails_with_undecided_claims(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify approval is rejected if pending claims remain undecided."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor approve {tcv_id} --confirm",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Jobs Tailoring Error] Approval rejected:" in full_output
        assert "undecided pending claim(s)" in full_output

    def test_08_tailor_approve_fails_if_stale(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify approval is rejected if target job or master CV is stale."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        # Decide clm-3
        repo.record_claim_decision(tcv_id, "clm-3", "ACCEPTED")

        # Deactivate job
        repo._conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job_id,))
        repo._conn.commit()

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor approve {tcv_id} --confirm",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Jobs Tailoring Error] Approval rejected: Cannot approve stale tailored CV" in full_output

    def test_09_tailor_approve_succeeds_happy_path(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify approval succeeds when all pending claims are decided and CV is fresh."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        # Decide clm-3
        repo.record_claim_decision(tcv_id, "clm-3", "ACCEPTED", notes="Verified")

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        handle_jobs_command(
            cmd_arg=f"tailor approve {tcv_id} --confirm",
            repository=mock_repo_holder,
            print_fn=output.append,
        )

        full_output = "\n".join(output)
        assert "[Tailored CV Approved]" in full_output
        assert "Approval State:  [APPROVED]" in full_output
        assert "Approved At:" in full_output
        assert "Status:          Approved for application packaging and downstream workflows." in full_output

        # Verify state in database
        tcv = repo.get_tailored_cv(tcv_id, decrypt=False)
        assert tcv.approval_state == "APPROVED"
        assert tcv.approved_at is not None

    def test_10_review_never_approves_draft(self, repo: CareerRepository, test_setup: tuple[str, str]) -> None:
        """Verify viewing /jobs tailor review repeatedly leaves draft state unapproved (read-only)."""
        job_id, cv_id = test_setup
        t_svc = _create_mock_tailoring_service(repo, job_id, cv_id)
        res = t_svc.tailor_for_job(job_id)
        tcv_id = res.tailored_cv_id

        output: list[str] = []
        mock_repo_holder = MagicMock()
        mock_repo_holder._conn = repo._conn

        # Review multiple times
        for _ in range(3):
            handle_jobs_command(
                cmd_arg=f"tailor review {tcv_id}",
                repository=mock_repo_holder,
                print_fn=output.append,
            )

        # Invariant: approval_state must remain PENDING_REVIEW and approved_at must remain None
        tcv = repo.get_tailored_cv(tcv_id, decrypt=False)
        assert tcv.approval_state == "PENDING_REVIEW"
        assert tcv.approved_at is None
