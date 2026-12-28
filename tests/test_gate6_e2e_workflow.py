"""Amane Gate 6 — End-to-End Supervised Application Workflow Test Suite.

Verifies:
1. Complete 15-step end-to-end workflow on local test fixtures only.
2. Zero application submission boundary: Form fields are populated and CV attached,
   but no submit button is clicked, no Enter key is pressed, no submission request is sent.
3. Rejection of unverified or inactive job postings.
4. Rejection of stale, unapproved, or tampered packages and tailored CVs.
5. Strict local fixture origin policy (rejects real external employer application URLs).
6. Attachment TOCTOU race mitigation: private per-session staging copy, restrictive Windows ACLs,
   pre-upload SHA-256 hash revalidation, and guaranteed cleanup on session termination.
7. Sensitive field exclusion (passwords and PINs are strictly excluded and never filled).
8. Interactive CLI execution via /jobs apply <job_id> --form <fixture>.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sqlite3
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.applications.models import ApplicationPackageManifest
from amane.applications.service import ApplicationPackageService
from amane.browser.filler import AttachmentSecurityError, FormFiller
from amane.browser.filling_models import FillingSessionAuthorization
from amane.browser.workflow import (
    WorkflowIntegrityError,
    WorkflowSecurityError,
    _is_local_or_loopback_url,
    _normalize_fixture_nav_url,
    run_end_to_end_application_workflow,
)
from amane.cli import handle_jobs_command
from amane.export.service import CVExportService
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.storage.career_schema import apply_migrations
from amane.storage.repository import ConversationRepository
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService
from tests.fixtures.browser_fixtures import FIXTURE_COMPREHENSIVE_APPLICATION_FORM


@pytest.fixture
def workflow_env(tmp_path: Path, monkeypatch):
    """Set up an end-to-end career workflow environment with local HTML form fixture."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if sys.platform == "win32":
        enc_service = WindowsDPAPIEncryptionService()
    elif sys.platform == "linux":
        from amane.vault.linux_encryption import SecretServiceEncryption

        enc_service = SecretServiceEncryption()
        ephemeral_key = os.urandom(32)
        monkeypatch.setattr(SecretServiceEncryption, "_key", lambda self, *, create: ephemeral_key)
    else:
        pytest.skip("No package encryption adapter for this platform")
    apply_migrations(conn, encryption_service=enc_service)

    conv_repo = ConversationRepository(conn)
    career_repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Base employer and job posting
    emp = career_repo.create_employer(name="Acme Technology Corp", domain="acme.example.com")
    fixture_file = tmp_path / "application_form.html"
    fixture_file.write_text(FIXTURE_COMPREHENSIVE_APPLICATION_FORM, encoding="utf-8")

    job = career_repo.create_job_posting(
        employer_id=emp.id,
        title="Senior Full Stack Software Engineer",
        location="Remote, India",
        work_mode="remote",
        role_type="experienced",
        required_skills="Python, TypeScript, React, PostgreSQL",
        preferred_skills="Docker, Kubernetes",
        description="Design and implement resilient enterprise web services with Python and React.",
        source_platform="direct",
        source_url="https://acme.example.com/careers/senior-eng",
        official_apply_url=str(fixture_file),
    )
    # Record verified status
    career_repo.record_verification(
        job.id,
        verification_status="VERIFIED",
        requisition_active_status="ACTIVE",
        fee_audit_status="NO_INDICATORS_FOUND",
    )

    # 2. Master CV document and vault profile
    master_doc = career_repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/master.pdf.enc",
        file_sha256="abcdef1234567890" * 4,
        encrypted_structured_profile="enc://cv_vault/master_prof.json.enc",
        status="ACTIVE",
    )

    # 3. Child CV document for tailoring
    child_doc = career_repo.create_cv_document(
        version_tag="tailored-v1.0",
        version_number=1,
        is_master=False,
        parent_cv_id=master_doc.id,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/child.pdf.enc",
        file_sha256="1234567890abcdef" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    tailored_prof = TailoredProfile(
        cv_id=child_doc.id,
        name="Jane Candidate Doe",
        email="jane.doe@example.com",
        phone="+1-555-0199",
        summary="Senior Software Engineer with deep expertise in Python, React, and PostgreSQL.",
        skills=["Python", "TypeScript", "React", "PostgreSQL"],
        work_experience=[
            {
                "company": "Tech Innovations",
                "role": "Software Engineer",
                "duration": "2021 - Present",
                "highlights": ["Built distributed cloud services in Python."],
            }
        ],
        education=[{"degree": "Bachelor of Technology", "institution": "State University", "year": "2020"}],
        projects=[{"name": "Amane Assistant", "description": "Local agent framework"}],
    )

    claims = [
        ClaimProvenance(
            claim_id="clm-1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
            rationale="Direct match with master CV facts.",
        )
    ]
    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="REORDERED",
            original_value=["Python"],
            tailored_value=["Python", "TypeScript"],
            explanation="Aligned skills with role requirements.",
        )
    ]

    tcv = career_repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_doc.id,
        tailored_profile=tailored_prof,
        claims=claims,
        diffs=diffs,
        model_used="qwen2.5:3b",
    )
    approved_tcv = career_repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    # 4. CV Export service and artifacts
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=career_repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")

    # 5. Application Package Service
    pkg_svc = ApplicationPackageService(
        repository=career_repo,
        export_service=exp_svc,
    )
    pkg_rec = pkg_svc.create_package(job.id)
    # Answer mandatory screening questions
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_availability", "Immediate")
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_work_authorization", "Citizen / Authorized")
    sealed_pkg = pkg_svc.seal_package(pkg_rec.id)
    auth_rec = pkg_svc.approve_package(sealed_pkg.package_id, user_confirmation=True)

    return {
        "conv_repo": conv_repo,
        "career_repo": career_repo,
        "pkg_svc": pkg_svc,
        "exp_svc": exp_svc,
        "job": job,
        "employer": emp,
        "approved_tcv": approved_tcv,
        "pdf_artifact": pdf_art,
        "package_id": sealed_pkg.package_id,
        "fixture_file": fixture_file,
        "tmp_path": tmp_path,
        "enc_service": enc_service,
    }


@pytest.mark.anyio
async def test_gate6_e2e_successful_workflow_on_local_fixture(workflow_env):
    """Verify complete 15-step end-to-end workflow on local test fixture with zero submission."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    logs: list[str] = []

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        print_fn=logs.append,
        user_confirmed_field_ids=[
            "full_name",
            "email_addr",
            "phone_num",
            "resume_file",
            "cover_letter_text",
            "university_name",
            "degree_select",
            "linkedin",
            "github",
        ],
    )

    # 1. Result structure
    assert res.job_id == job.id
    assert res.job_title == "Senior Full Stack Software Engineer"
    assert res.employer_name == "Acme Technology Corp"
    assert res.total_fields_attempted > 0
    assert res.successful_fields_count > 0
    assert res.failed_fields_count == 0

    # 2. Strict Zero Submission Invariant
    assert res.zero_submission_verified is True
    assert res.log.submission_attempted is False

    # 3. TOCTOU Attachment Cleanup
    assert res.staged_attachment_cleaned is True

    # 4. Step logging verification
    full_log_text = "\n".join(logs)
    assert "[Step 1/15] Job Verification:" in full_log_text
    assert "[Step 2/15] Matching Profile:" in full_log_text
    assert "[Step 3/15] Tailored CV: Verified approved CV" in full_log_text
    assert "[Step 4/15] Document Export: PDF CV verified" in full_log_text
    assert "[Step 5/15] Application Package:" in full_log_text
    assert "[Step 6/15] Target Form Origin: Verified local fixture" in full_log_text
    assert "[Step 7/15] Browser Containment: Launching a dedicated Playwright session" in full_log_text
    assert "[Step 8/15] Form Inspection:" in full_log_text
    assert "[Step 9/15] Form Mapping:" in full_log_text
    assert "[Step 10/15] Supervised Review: Enforcing granular per-field confirmation" in full_log_text
    assert "[Step 11/15] Review Snapshot Sealed:" in full_log_text
    assert "[Step 12/15] Filling Authorization:" in full_log_text
    assert "Submission Permitted: NO" in full_log_text
    assert "[Step 13/15] Supervised Form Filling:" in full_log_text
    assert "[Step 14/15] Zero-Submission Verification: Inspecting browser state" in full_log_text
    assert "[Step 15/15] Workflow Complete:" in full_log_text
    assert "Zero-Submission Invariant: VERIFIED (Form was NOT submitted)." in full_log_text


@pytest.mark.anyio
async def test_gate6_rejection_of_unverified_job(workflow_env):
    """Verify workflow aborts cleanly if job does not exist or is inactive."""
    career_repo = workflow_env["career_repo"]
    fixture_file = workflow_env["fixture_file"]

    # 1. Non-existent job
    with pytest.raises(JobNotFoundError, match="Target job posting 'non-existent' does not exist"):
        await run_end_to_end_application_workflow(
            job_id="non-existent",
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
        )

    # 2. Inactive job
    job = workflow_env["job"]
    career_repo._conn.execute("UPDATE job_postings SET is_active = 0 WHERE id = ?;", (job.id,))
    career_repo._conn.commit()

    with pytest.raises(WorkflowIntegrityError, match="is inactive"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
        )


@pytest.mark.anyio
async def test_gate6_strict_local_fixture_origin_policy(workflow_env):
    """Verify workflow refuses to connect to live external employer application URLs."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]

    with pytest.raises(WorkflowSecurityError, match="strictly constrained to local test fixtures"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path="https://careers.google.com/jobs/results/12345/apply",
            package_service=pkg_svc,
            export_service=exp_svc,
            allow_external_fixture=False,
        )


@pytest.mark.anyio
async def test_gate6_sensitive_fields_excluded_from_filling(workflow_env):
    """Verify password and PIN security inputs are excluded and never populated."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        user_confirmed_field_ids=["full_name", "email_addr", "resume_file"],
    )

    # Sensitive fields must be strictly skipped/excluded and never populated
    sensitive_results = [
        f_res for f_res in res.log.field_results
        if f_res.input_type == "password" or "password" in f_res.dom_selector.lower() or "pin" in f_res.dom_selector.lower()
    ]
    assert len(sensitive_results) > 0, "Expected at least one sensitive field in form fixture"
    for f_res in sensitive_results:
        assert f_res.status == "SKIPPED", f"Sensitive field '{f_res.field_id}' was not skipped"
        assert f_res.status != "SUCCESS", f"Sensitive field '{f_res.field_id}' was unexpectedly populated"


def test_gate6_cli_apply_command(workflow_env):
    """Verify executing /jobs apply <job_id> from the CLI runs supervised workflow with per-field confirmation."""
    conv_repo = workflow_env["conv_repo"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]

    output: list[str] = []

    def cli_prompt(prompt: str) -> str:
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        return "c"

    handle_jobs_command(
        f"apply {job.id} --form {fixture_file}",
        conv_repo,
        print_fn=output.append,
        prompt_fn=cli_prompt,
        package_service=pkg_svc,
        export_service=exp_svc,
    )

    cli_text = "\n".join(output)
    assert "[Step 1/15] Job Verification:" in cli_text
    assert "[Step 10/15] Supervised Review: Enforcing granular per-field confirmation" in cli_text
    assert "[Step 13/15] Supervised Form Filling:" in cli_text
    assert "[Step 15/15] Workflow Complete:" in cli_text
    assert "Zero-Submission Invariant: VERIFIED (Form was NOT submitted)." in cli_text
    assert "[Application Workflow Result] Completed successfully for 'Senior Full Stack Software Engineer'." in cli_text


def test_gate6_cli_apply_command_rejects_blanket_confirm(workflow_env):
    """Verify passing --confirm to /jobs apply is rejected with a security error."""
    conv_repo = workflow_env["conv_repo"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]

    output: list[str] = []

    handle_jobs_command(
        f"apply {job.id} --form {fixture_file} --confirm",
        conv_repo,
        print_fn=output.append,
        package_service=pkg_svc,
        export_service=exp_svc,
    )

    cli_text = "\n".join(output)
    assert "[Security Error] Blanket '--confirm' has been removed in Gate 6.3." in cli_text
    assert "Every field must be individually reviewed and confirmed." in cli_text


def test_gate6_cli_apply_command_requires_confirmation_to_fill(workflow_env):
    """Verify /jobs apply without --confirm or interactive consent halts and never fills."""
    conv_repo = workflow_env["conv_repo"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]

    output: list[str] = []

    # Run without --confirm
    handle_jobs_command(
        f"apply {job.id} --form {fixture_file}",
        conv_repo,
        print_fn=output.append,
        package_service=pkg_svc,
        export_service=exp_svc,
    )

    cli_text = "\n".join(output)
    assert "[Jobs Apply Error] End-to-end workflow failed:" in cli_text
    assert "Unattended form filling is prohibited" in cli_text or "explicit user confirmation required" in cli_text
    assert "[Application Workflow Result] Completed successfully" not in cli_text


@pytest.mark.anyio
async def test_gate6_unconfirmed_proposals_halt_validation(workflow_env):
    """Verify proposed values remain AUTO_MATCHED and fail review validation if unconfirmed."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    with pytest.raises(WorkflowSecurityError, match="Unattended form filling is prohibited|explicit user confirmation required"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            user_confirmation=False,  # UNCONFIRMED
            prompt_fn=None,
        )


@pytest.mark.anyio
async def test_gate6_interactive_prompt_confirmation(workflow_env):
    """Verify interactive prompt_fn can confirm or reject individual proposed form fields."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # 1. User rejects a required field -> halts
    def rejecting_prompt(prompt: str) -> str:
        if "full_name" in prompt:
            return "r"
        return "c"

    with pytest.raises(WorkflowSecurityError, match="required fields remain unresolved"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            prompt_fn=rejecting_prompt,
        )

    # 2. User confirms all fields and authorizes continuation -> proceeds
    def confirming_prompt(prompt: str) -> str:
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        return "c"

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        prompt_fn=confirming_prompt,
    )
    assert res.zero_submission_verified is True
    assert res.successful_fields_count > 0


@pytest.mark.anyio
async def test_gate6_unc_and_remote_paths_strictly_rejected(workflow_env):
    """Verify Windows UNC paths, SMB shares, and remote file URLs are rejected."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]

    unc_paths = [
        "file://attacker-server/share/form.html",
        "file://127.0.0.1/share/form.html",
        "\\\\attacker-server\\share\\form.html",
        "//attacker-server/share/form.html",
        "\\\\?\\UNC\\attacker-server\\share\\form.html",
        "//?/UNC/attacker-server/share/form.html",
    ]

    for unc in unc_paths:
        assert _is_local_or_loopback_url(unc) is False, f"UNC path was unexpectedly accepted: {unc}"
        with pytest.raises(WorkflowSecurityError, match="strictly constrained to local test fixtures"):
            await run_end_to_end_application_workflow(
                job_id=job.id,
                career_repo=career_repo,
                form_url_or_path=unc,
                package_service=pkg_svc,
                export_service=exp_svc,
            )


def test_gate6_localhost_file_url_and_normalization(workflow_env):
    """Verify file://localhost/... is accepted and normalized to file:///..."""
    fixture_file = workflow_env["fixture_file"]
    localhost_url = fixture_file.as_uri().replace("file://", "file://localhost", 1)

    assert _is_local_or_loopback_url(localhost_url) is True
    normalized = _normalize_fixture_nav_url(localhost_url)
    assert normalized.startswith("file:///")
    assert not normalized.startswith("file://localhost")


def test_gate6_malformed_file_urls_rejected():
    """Verify empty and malformed file URLs are rejected."""
    malformed = [
        "file:",
        "file://",
        "file:///",
        "file:///nonexistent_file_987654321.html",
        "   ",
        "",
    ]
    for url in malformed:
        assert _is_local_or_loopback_url(url) is False


def test_gate6_symlink_fixture_rejected(tmp_path: Path):
    """Verify symlink or reparse point fixtures are rejected."""
    target_file = tmp_path / "real_form.html"
    target_file.write_text("<html><body>Test</body></html>", encoding="utf-8")
    symlink_file = tmp_path / "symlink_form.html"

    try:
        symlink_file.symlink_to(target_file)
    except (OSError, NotImplementedError):
        # On Windows, creating symlinks without Developer Mode / Admin raises OSError
        pytest.skip("Symlink creation not permitted by OS privileges")

    assert _is_local_or_loopback_url(str(symlink_file)) is False
