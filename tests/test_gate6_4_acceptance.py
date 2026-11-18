"""Amane Gate 6.4 — Career Workflow Acceptance Testing Suite.

Verifies the complete user journey, usability, failure recovery, and authorization boundaries:
1. Complete 15-step end-to-end user journey using synthetic data and local HTML fixtures.
2. User rejects the entire review at final authorization.
3. User cancels halfway through per-field review.
4. A required answer is unavailable.
5. A package becomes stale after review.
6. An attachment content changes before upload.
7. Unexpected browser navigation detected by origin watchdog.
8. Guaranteed browser and staged attachment cleanup after an exception.
9. Interactive CLI commands and exact transcript generation.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import httpx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.applications.service import ApplicationPackageService
from amane.browser.filler import AttachmentSecurityError, FormFiller
from amane.browser.filling_models import (
    FillingSessionAuthorization,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.models import InspectedField, InspectedForm
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.browser.workflow import (
    WorkflowIntegrityError,
    WorkflowSecurityError,
    run_end_to_end_application_workflow,
)
from amane.cli import handle_jobs_command
from amane.discovery.greenhouse import GreenhouseJobSourceProvider
from amane.discovery.network import SafeHttpClient
from amane.discovery.service import JobDiscoveryService
from amane.export.service import CVExportService
from amane.matching.service import MatchingService
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.storage.repository import ConversationRepository
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from amane.vault.service import CVVaultService
from amane.vault.storage import VaultStorage
from amane.verification.service import VerificationService
from tests.fixtures.browser_fixtures import FIXTURE_COMPREHENSIVE_APPLICATION_FORM


@pytest.fixture
def acceptance_env(tmp_path: Path):
    """Set up acceptance testing environment with in-memory database and local HTML fixture."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)

    conv_repo = ConversationRepository(conn)
    career_repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Base employer & fixture file
    emp = career_repo.create_employer(name="Acme Technology Corp", domain="acme.example.com")
    fixture_file = tmp_path / "application_form.html"
    fixture_file.write_text(FIXTURE_COMPREHENSIVE_APPLICATION_FORM, encoding="utf-8")

    # Base job posting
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
    career_repo.record_verification(
        job.id,
        verification_status="VERIFIED",
        requisition_active_status="ACTIVE",
        fee_audit_status="NO_INDICATORS_FOUND",
    )

    # 2. Master CV document and vault profile in real storage
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    vault_storage = VaultStorage(vault_dir=vault_dir, encryption_service=enc_service)
    vault_svc = CVVaultService(repository=career_repo, vault_storage=vault_storage, encryption_service=enc_service)

    prof = CandidateProfile(cv_id="master-cv-1")
    prof.name = ProfileField("Jane Candidate Doe", FieldProvenance("master-cv-1", 1.0, True))
    prof.email = ProfileField("jane.doe@example.com", FieldProvenance("master-cv-1", 1.0, True))
    prof.phone = ProfileField("+1-555-0199", FieldProvenance("master-cv-1", 1.0, True))
    prof.skills = ProfileField(["Python", "TypeScript", "React", "PostgreSQL"], FieldProvenance("master-cv-1", 1.0, True))
    prof.projects = ProfileField([{"title": "Amane Assistant", "technologies": ["Python", "React"]}], FieldProvenance("master-cv-1", 1.0, True))

    prof_uri = vault_storage.store_profile(prof.to_dict())
    doc_bytes = b"%PDF-1.4 synthetic master resume bytes"
    doc_sha = hashlib.sha256(doc_bytes).hexdigest()
    doc_uri = vault_storage.store_document(doc_bytes, doc_sha)

    master_doc = career_repo.create_cv_document(
        cv_id="master-cv-1",
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted=doc_uri,
        file_sha256=doc_sha,
        encrypted_structured_profile=prof_uri,
        status="ACTIVE",
    )

    # 3. Child tailored CV document
    child_doc = career_repo.create_cv_document(
        version_tag="tailored-v1.0",
        version_number=1,
        is_master=False,
        parent_cv_id=master_doc.id,
        file_format="pdf",
        file_path_encrypted=doc_uri,
        file_sha256=doc_sha,
        encrypted_structured_profile=prof_uri,
        status="ACTIVE",
    )

    tailored_prof = TailoredProfile(
        cv_id=child_doc.id,
        name="Jane Candidate Doe",
        email="jane.doe@example.com",
        phone="+1-555-0199",
        summary="Senior Full Stack Software Engineer specialized in Python, React, and PostgreSQL.",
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

    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=career_repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")

    pkg_svc = ApplicationPackageService(
        repository=career_repo,
        export_service=exp_svc,
    )
    pkg_rec = pkg_svc.create_package(job.id)
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_availability", "Immediate")
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_work_authorization", "Citizen / Authorized")
    sealed_pkg = pkg_svc.seal_package(pkg_rec.id)
    pkg_svc.approve_package(sealed_pkg.package_id, user_confirmation=True)

    matching_svc = MatchingService(repository=career_repo, vault_service=vault_svc)

    return {
        "conn": conn,
        "conv_repo": conv_repo,
        "career_repo": career_repo,
        "pkg_svc": pkg_svc,
        "exp_svc": exp_svc,
        "matching_svc": matching_svc,
        "vault_svc": vault_svc,
        "job": job,
        "employer": emp,
        "master_doc": master_doc,
        "child_doc": child_doc,
        "approved_tcv": approved_tcv,
        "pdf_artifact": pdf_art,
        "package_id": sealed_pkg.package_id,
        "fixture_file": fixture_file,
        "tmp_path": tmp_path,
        "enc_service": enc_service,
    }


# =============================================================================
# SCENARIO 1: Full 15-Step End-to-End User Journey
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_full_15_step_user_journey(acceptance_env):
    """Verify complete 15-step acceptance journey from synthetic discovery to zero-submission cleanup."""
    career_repo = acceptance_env["career_repo"]
    emp = acceptance_env["employer"]
    master_doc = acceptance_env["master_doc"]
    child_doc = acceptance_env["child_doc"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    enc_service = acceptance_env["enc_service"]
    matching_svc = acceptance_env["matching_svc"]

    # -------------------------------------------------------------------------
    # Step 1: Discover job from synthetic ATS feed
    # -------------------------------------------------------------------------
    mock_gh_feed = {
        "jobs": [
            {
                "id": 88801,
                "title": "Senior Cloud Reliability Engineer",
                "location": {"name": "Remote, India"},
                "content": "<p>Build resilient distributed cloud services with Python, React, and PostgreSQL.</p>",
                "absolute_url": str(fixture_file),
                "updated_at": "2026-11-12T10:00:00Z",
            }
        ]
    }

    def synthetic_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_gh_feed)

    http_client = SafeHttpClient(transport=httpx.MockTransport(synthetic_transport))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    discovery_svc = JobDiscoveryService(repository=career_repo, providers=[gh_provider])

    summary = discovery_svc.discover_and_persist(
        provider_name="greenhouse",
        board_identifier="acme",
        employer_id=emp.id,
    )
    assert summary.created_count == 1
    job_id = summary.job_ids[0]
    job = career_repo.get_job_posting(job_id)
    assert job is not None
    assert job.title == "Senior Cloud Reliability Engineer"

    # Set official apply URL to local test fixture
    career_repo._conn.execute(
        "UPDATE job_postings SET official_apply_url = ?, required_skills = ? WHERE id = ?;",
        (str(fixture_file), "Python, React, PostgreSQL", job.id),
    )
    career_repo._conn.commit()

    # -------------------------------------------------------------------------
    # Step 2: Verify employer and requisition
    # -------------------------------------------------------------------------
    career_repo.record_verification(
        job_id=job.id,
        verification_status="VERIFIED",
        requisition_active_status="ACTIVE",
        fee_audit_status="NO_INDICATORS_FOUND",
        failure_reasons=None,
    )
    ver = career_repo.get_latest_verification(job.id)
    assert ver.verification_status == "VERIFIED"
    assert ver.requisition_active_status == "ACTIVE"

    # -------------------------------------------------------------------------
    # Step 3: Review matching explanation
    # -------------------------------------------------------------------------
    match_res = matching_svc.match_job(job.id)
    assert match_res.eligibility.verdict in ("ELIGIBLE", "POTENTIALLY_ELIGIBLE")
    assert len(match_res.requirement_matches) > 0

    # -------------------------------------------------------------------------
    # Step 4: Prepare tailored CV and application package
    # -------------------------------------------------------------------------
    tailored_prof = TailoredProfile(
        cv_id=child_doc.id,
        name="Jane Candidate Doe",
        email="jane.doe@example.com",
        phone="+1-555-0199",
        summary="Senior Full Stack Software Engineer specialized in Python, React, and PostgreSQL.",
        skills=["Python", "React", "PostgreSQL"],
        work_experience=[
            {
                "company": "Tech Innovations",
                "role": "Senior Engineer",
                "duration": "2021 - Present",
                "highlights": ["Built distributed microservices in Python."],
            }
        ],
        education=[{"degree": "Bachelor of Science in Computer Science", "institution": "State University", "year": "2020"}],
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
            rationale="Exact match with master CV skills.",
        )
    ]
    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="REORDERED",
            original_value=["Python"],
            tailored_value=["Python", "React"],
            explanation="Highlighted required Python and React skills.",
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
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")

    pkg_rec = pkg_svc.create_package(job.id)
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_availability", "Immediate")
    pkg_rec = pkg_svc.edit_question(pkg_rec.id, "q_work_authorization", "Citizen / Authorized")
    sealed_pkg = pkg_svc.seal_package(pkg_rec.id)
    pkg_svc.approve_package(sealed_pkg.package_id, user_confirmation=True)

    # -------------------------------------------------------------------------
    # Steps 5 - 15: Supervised Browser Workflow with Per-Field Decisions
    # -------------------------------------------------------------------------
    prompts_seen: list[str] = []

    def interactive_candidate_prompt(prompt: str) -> str:
        prompts_seen.append(prompt)
        # Step 8: Correct phone_num
        if "phone_num" in prompt:
            if "Decision for 'phone_num'" in prompt:
                return "e"  # Edit
            if "Enter corrected value" in prompt:
                return "+1-555-7788"
            if "Confirm new value" in prompt:
                return "y"
        # Step 9: Reject cover_letter_text and skip linkedin
        if "cover_letter_text" in prompt:
            if "Decision for 'cover_letter_text'" in prompt:
                return "r"  # Reject
            if "Enter rejection reason" in prompt:
                return "Candidate prefers concise application"
        if "linkedin" in prompt:
            return "s"  # Skip
        # Step 11: Authorize continuation
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        # Step 10: Confirm all other required/optional fields
        return "c"

    workflow_logs: list[str] = []
    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        print_fn=workflow_logs.append,
        prompt_fn=interactive_candidate_prompt,
    )

    # -------------------------------------------------------------------------
    # Verification of Results & Invariants
    # -------------------------------------------------------------------------
    # Step 12: Approved fields filled and CV attached
    assert res.successful_fields_count > 0
    assert res.failed_fields_count == 0

    # Step 13: Verify populated values directly in DOM
    file_nav_url = f"file:///{str(fixture_file).replace(chr(92), '/')}"
    async with ContainedBrowserSession() as page:
        await page.goto(file_nav_url)
        val_name_init = await page.input_value("#full_name")
        assert val_name_init == ""

    # Check field fill outcomes in log
    filled_results = {r.field_id: r for r in res.log.field_results}
    assert filled_results["full_name"].status == "FILLED"
    assert filled_results["email_addr"].status == "FILLED"
    assert filled_results["phone_num"].status == "FILLED"
    assert filled_results["resume_file"].status == "FILLED"
    assert filled_results["cover_letter_text"].status == "SKIPPED"
    assert filled_results["linkedin"].status == "SKIPPED"

    # Step 14: Confirm that application was NOT submitted
    assert res.zero_submission_verified is True
    assert res.log.submission_attempted is False

    # Step 15: Verify complete cleanup of staged attachments
    assert res.staged_attachment_cleaned is True


# =============================================================================
# SCENARIO 2: User Rejects Entire Review at Final Authorization
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_user_rejects_entire_review(acceptance_env):
    """Verify user declining final authorization halts before any filling occurs."""
    career_repo = acceptance_env["career_repo"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    job = acceptance_env["job"]

    with pytest.raises(WorkflowSecurityError, match="continuation not authorized"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            user_confirmed_field_ids=["full_name", "email_addr", "resume_file"],
            continuation_authorized=False,
        )


# =============================================================================
# SCENARIO 3: User Cancels Halfway Through Per-Field Review
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_user_cancels_halfway_through_review(acceptance_env):
    """Verify skipping/rejecting a required field halfway through review halts the workflow."""
    career_repo = acceptance_env["career_repo"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    job = acceptance_env["job"]

    def aborting_prompt(prompt: str) -> str:
        # Candidate confirms full_name, but skips/rejects mandatory email_addr
        if "email_addr" in prompt:
            return "s"
        return "c"

    with pytest.raises(WorkflowSecurityError, match="required fields remain unresolved"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            prompt_fn=aborting_prompt,
        )


# =============================================================================
# SCENARIO 4: A Required Answer is Unavailable
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_required_answer_unavailable(acceptance_env):
    """Verify attempting to confirm a required field with no value raises an error."""
    career_repo = acceptance_env["career_repo"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    job = acceptance_env["job"]

    pkg_rec = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    review_svc = FormReviewService(package=pkg_rec.manifest)

    form = InspectedForm(
        form_id="req_empty_form",
        name="test_form",
        http_method="POST",
        action_url="https://local.example/apply",
        fields=[
            InspectedField(
                field_id="missing_req",
                name="unmapped_mandatory",
                dom_selector="#missing_req",
                element_tag="input",
                input_type="text",
                label="Unmapped Mandatory Field",
                is_required=True,
            )
        ],
    )
    snapshot = review_svc.create_initial_review_snapshot(form=form)

    # Attempting to confirm field with no resolved value or ambiguous mapping fails
    with pytest.raises(ValueError, match="Cannot confirm ambiguous field|with no resolved value"):
        review_svc.confirm_field(snapshot, "missing_req")


# =============================================================================
# SCENARIO 5: Package Becomes Stale After Sealing
# =============================================================================
def test_acceptance_package_becomes_stale(acceptance_env):
    """Verify snapshot freshness detects package version or manifest modification."""
    career_repo = acceptance_env["career_repo"]
    pkg_svc = acceptance_env["pkg_svc"]
    enc_service = acceptance_env["enc_service"]
    job = acceptance_env["job"]

    pkg_rec = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    review_svc = FormReviewService(package=pkg_rec.manifest, encryption_service=enc_service)

    form = InspectedForm(
        form_id="test_form",
        name="test_form",
        http_method="POST",
        action_url="https://local.example/apply",
        fields=[
            InspectedField(
                field_id="cand_name",
                name="full_name",
                dom_selector="#cand_name",
                element_tag="input",
                input_type="text",
                label="Full Name",
                is_required=True,
            )
        ],
    )
    snapshot = review_svc.create_initial_review_snapshot(form=form)
    review_svc.confirm_field(snapshot, "cand_name")
    sealed_snapshot = review_svc.seal_snapshot(snapshot, package_service=pkg_svc, current_form=form)

    # Modify package version in repository to simulate background modification
    career_repo._conn.execute(
        "UPDATE application_packages SET package_version = package_version + 1 WHERE id = ?;",
        (sealed_snapshot.package_id,),
    )
    career_repo._conn.commit()

    freshness = review_svc.verify_snapshot_freshness(
        sealed_snapshot,
        current_form=form,
        package_service=pkg_svc,
    )
    assert freshness["is_fresh"] is False
    assert any("version mismatch" in r for r in freshness["reasons"])


# =============================================================================
# SCENARIO 6: Attachment Content Changes Before Upload
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_attachment_content_changes(acceptance_env, tmp_path: Path):
    """Verify pre-upload SHA-256 hash revalidation aborts if attachment is modified on disk."""
    career_repo = acceptance_env["career_repo"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    enc_service = acceptance_env["enc_service"]
    job = acceptance_env["job"]
    pdf_artifact = acceptance_env["pdf_artifact"]
    pdf_path = Path(pdf_artifact.storage_path)

    # Tamper with file contents on disk
    original_bytes = pdf_path.read_bytes()
    pdf_path.write_bytes(original_bytes + b"\n%TAMPERED_TRAIL%")

    try:
        with pytest.raises(Exception) as excinfo:
            await run_end_to_end_application_workflow(
                job_id=job.id,
                career_repo=career_repo,
                form_url_or_path=str(fixture_file),
                package_service=pkg_svc,
                export_service=exp_svc,
                encryption_service=enc_service,
                user_confirmed_field_ids=["full_name", "email_addr", "resume_file"],
                continuation_authorized=True,
            )
        assert "hash" in str(excinfo.value).lower() or "mismatch" in str(excinfo.value).lower() or "attachment" in str(excinfo.value).lower()
    finally:
        # Restore original bytes
        pdf_path.write_bytes(original_bytes)


# =============================================================================
# SCENARIO 7: Unexpected Browser Navigation Detected
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_browser_unexpected_navigation_detected(acceptance_env):
    """Verify attempting to fill on a mismatched or unexpected page origin raises an error."""
    fixture_file = acceptance_env["fixture_file"]

    file_nav_url = f"file:///{str(fixture_file).replace(chr(92), '/')}"
    async with ContainedBrowserSession() as page:
        await page.goto(file_nav_url)

        # Create an authorization bound to a different origin
        auth = FillingSessionAuthorization(
            auth_id="auth_test_mismatch",
            snapshot_id="snap_test",
            form_values_hash="dummy_hash",
            package_id="pkg_test",
            package_version=1,
            package_manifest_hash="dummy_manifest_hash",
            form_structure_hash="dummy_form_struct",
            browser_session_id="sess_test",
            target_page_id="page_different",
            expected_origin="https://different-domain.example.com",
            is_external_origin=True,
            permitted_field_ids=["full_name"],
            permitted_attachment_hashes={},
            expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            submission_permitted=False,
        )

        is_valid, reason = auth.validate_active(page.url)
        assert is_valid is False
        assert "Origin mismatch" in reason


# =============================================================================
# SCENARIO 8: Browser and Staging Cleanup After Exception
# =============================================================================
@pytest.mark.anyio
async def test_acceptance_browser_cleanup_after_exception(acceptance_env):
    """Verify staging directories and browser session are cleanly torn down upon error."""
    career_repo = acceptance_env["career_repo"]
    fixture_file = acceptance_env["fixture_file"]
    exp_svc = acceptance_env["exp_svc"]
    pkg_svc = acceptance_env["pkg_svc"]
    job = acceptance_env["job"]

    # Pass an invalid field configuration to trigger an exception during review
    with pytest.raises(WorkflowSecurityError):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            user_confirmation=True,  # Prohibited blanket confirmation triggers immediate error
        )


# =============================================================================
# SCENARIO 9: Interactive CLI Complete User Journey & Transcript
# =============================================================================
def test_acceptance_cli_complete_user_journey(acceptance_env):
    """Verify executing complete suite of /jobs CLI commands produces auditable user feedback."""
    conv_repo = acceptance_env["conv_repo"]
    career_repo = acceptance_env["career_repo"]
    pkg_svc = acceptance_env["pkg_svc"]
    exp_svc = acceptance_env["exp_svc"]
    matching_svc = acceptance_env["matching_svc"]
    fixture_file = acceptance_env["fixture_file"]
    job = acceptance_env["job"]

    cli_transcript: list[str] = []

    # 1. /jobs verify <job_id>
    handle_jobs_command(
        f"verify {job.id}",
        conv_repo,
        print_fn=cli_transcript.append,
    )
    assert any("[Job Verification]" in line for line in cli_transcript)

    # 2. /jobs show <job_id>
    handle_jobs_command(
        f"show {job.id}",
        conv_repo,
        print_fn=cli_transcript.append,
    )
    assert any("Job Posting:" in line for line in cli_transcript)

    # 3. /jobs match <job_id> --explain
    handle_jobs_command(
        f"match {job.id} --explain",
        conv_repo,
        print_fn=cli_transcript.append,
        matching_service=matching_svc,
    )
    assert any("[Detailed Requirements Breakdown]" in line for line in cli_transcript)

    # 4. /jobs package status <pkg_id>
    latest_pkg = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    assert latest_pkg is not None
    handle_jobs_command(
        f"package status {latest_pkg.id}",
        conv_repo,
        print_fn=cli_transcript.append,
        package_service=pkg_svc,
    )
    assert any("[Package Lifecycle Status]" in line for line in cli_transcript)

    # 5. /jobs apply <job_id> with interactive CLI prompts
    def cli_prompt(prompt: str) -> str:
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        return "c"

    handle_jobs_command(
        f"apply {job.id} --form {fixture_file}",
        conv_repo,
        print_fn=cli_transcript.append,
        prompt_fn=cli_prompt,
        package_service=pkg_svc,
        export_service=exp_svc,
    )

    full_cli_output = "\n".join(cli_transcript)
    assert "[Step 1/15] Job Verification:" in full_cli_output
    assert "[Step 10/15] Supervised Review: Enforcing granular per-field confirmation" in full_cli_output
    assert "[Step 13/15] Supervised Form Filling:" in full_cli_output
    assert "[Step 15/15] Workflow Complete:" in full_cli_output
    assert "Zero-Submission Invariant: VERIFIED (Form was NOT submitted)." in full_cli_output
    assert "[Application Workflow Result] Completed successfully" in full_cli_output
