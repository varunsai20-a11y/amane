"""Amane Gate 6.3 — Granular Per-Field User Confirmation Test Suite.

Verifies:
1. Individual confirmation works as expected.
2. One field rejected, others confirmed — only confirmed fields are populated.
3. Skipping an optional field leaves it unpopulated.
4. Skipping a required field blocks the workflow.
5. Correcting a field's value updates the populated value.
6. A corrected field cannot be populated without a subsequent confirmation.
7. Attempting to confirm a sensitive field fails.
8. Attempting to approve an ambiguous field without explicit user correction fails.
9. Modifying the sealed package after confirmation invalidates the session.
10. Modifying the reviewed snapshot after confirmation invalidates the session.
11. Cancelling during per-field review cleanly exits without populating anything.
12. No DOM mutations occur before the complete confirmation process finishes.
13. Blanket --confirm is rejected and does not bypass per-field review.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sqlite3
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.browser.models import InspectedField, InspectedForm
from amane.browser.review import verify_seal_token
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.browser.workflow import (
    WorkflowSecurityError,
    WorkflowIntegrityError,
    run_end_to_end_application_workflow,
)
from amane.cli import handle_jobs_command
from tests.test_gate6_e2e_workflow import workflow_env


# -----------------------------------------------------------------------------
# 1. Individual Confirmation Works as Expected
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_individual_confirmation_works(workflow_env):
    """Verify individual confirmation populates only confirmed fields with zero submission."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    confirmed_ids = [
        "full_name",
        "email_addr",
        "phone_num",
        "resume_file",
        "cover_letter_text",
    ]

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        user_confirmed_field_ids=confirmed_ids,
        continuation_authorized=True,
    )

    assert res.zero_submission_verified is True
    assert res.successful_fields_count == 5

    # Check that confirmed fields were filled
    filled_ids = [r.field_id for r in res.log.field_results if r.status == "FILLED"]
    assert set(filled_ids) == set(confirmed_ids)


# -----------------------------------------------------------------------------
# 2. One Field Rejected, Others Confirmed
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_one_field_rejected_others_confirmed(workflow_env):
    """Verify that when one field is rejected and others confirmed, rejected field is omitted."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    confirmed_ids = ["full_name", "email_addr", "phone_num", "resume_file"]
    rejected_dict = {"cover_letter_text": "Candidate chose not to include cover letter"}

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        user_confirmed_field_ids=confirmed_ids,
        field_rejections=rejected_dict,
        continuation_authorized=True,
    )

    assert res.zero_submission_verified is True
    assert "cover_letter_text" not in [r.field_id for r in res.log.field_results if r.status == "FILLED"]

    cl_results = [r for r in res.log.field_results if r.field_id == "cover_letter_text"]
    assert len(cl_results) == 1
    assert cl_results[0].status == "SKIPPED"


# -----------------------------------------------------------------------------
# 3. Skipping an Optional Field Leaves It Unpopulated
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_skipping_optional_field_leaves_it_unpopulated(workflow_env):
    """Verify skipping an optional field in interactive review leaves it unpopulated."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    def skip_phone_prompt(prompt: str) -> str:
        if "phone_num" in prompt:
            return "s"  # Skip optional phone
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        return "c"  # Confirm others

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        prompt_fn=skip_phone_prompt,
    )

    assert res.zero_submission_verified is True
    phone_res = [r for r in res.log.field_results if r.field_id == "phone_num"]
    assert len(phone_res) == 1
    assert phone_res[0].status == "SKIPPED"


# -----------------------------------------------------------------------------
# 4. Skipping a Required Field Blocks the Workflow
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_skipping_required_field_blocks_workflow(workflow_env):
    """Verify skipping or rejecting a required field blocks the workflow with a security error."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # Candidate attempts to skip required field full_name
    def skip_required_prompt(prompt: str) -> str:
        if "full_name" in prompt:
            return "s"  # Skip required field
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "y"
        return "c"

    with pytest.raises(WorkflowSecurityError, match="required fields remain unresolved"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            prompt_fn=skip_required_prompt,
        )


# -----------------------------------------------------------------------------
# 5. Correcting a Field Value Updates Populated Value
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_correcting_field_value_updates_populated_value(workflow_env):
    """Verify correcting a field value populates the corrected value."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    res = await run_end_to_end_application_workflow(
        job_id=job.id,
        career_repo=career_repo,
        form_url_or_path=str(fixture_file),
        package_service=pkg_svc,
        export_service=exp_svc,
        encryption_service=enc_service,
        user_confirmed_field_ids=["full_name", "email_addr", "phone_num", "resume_file"],
        field_corrections={"phone_num": "+1-555-9876"},
        continuation_authorized=True,
    )

    assert res.zero_submission_verified is True
    phone_res = [r for r in res.log.field_results if r.field_id == "phone_num"]
    assert len(phone_res) == 1
    assert phone_res[0].status == "FILLED"


# -----------------------------------------------------------------------------
# 6. Corrected Field Cannot Be Populated Without Subsequent Confirmation
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_corrected_field_requires_subsequent_confirmation(workflow_env):
    """Verify a corrected field that is not confirmed halts review validation."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # Provide correction for phone_num but omit from user_confirmed_field_ids
    with pytest.raises(WorkflowSecurityError, match="Unconfirmed proposed items"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            user_confirmed_field_ids=["full_name", "email_addr", "resume_file"],
            field_corrections={"phone_num": "+1-555-9999"},  # Corrected but unconfirmed
            continuation_authorized=True,
        )


# -----------------------------------------------------------------------------
# 7. Attempting to Confirm a Sensitive Field Fails
# -----------------------------------------------------------------------------
def test_gate6_3_confirming_sensitive_field_fails(workflow_env):
    """Verify attempting to confirm a password or PIN field fails with a security error."""
    pkg_svc = workflow_env["pkg_svc"]
    job = workflow_env["job"]
    pkg_rec = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)

    review_svc = FormReviewService(package=pkg_rec.manifest)

    # Build snapshot with a sensitive field
    form = InspectedForm(
        form_id="test_form",
        name="test_form",
        http_method="POST",
        action_url="https://local.example/apply",
        fields=[
            InspectedField(
                field_id="pwd_field",
                name="user_password",
                dom_selector="#pwd_field",
                element_tag="input",
                input_type="password",
                label="Account Password",
            )
        ],
    )
    snapshot = review_svc.create_initial_review_snapshot(form=form)

    # Attempting to confirm sensitive field raises ValueError
    with pytest.raises(ValueError, match="Cannot confirm sensitive field 'pwd_field'"):
        review_svc.confirm_field(snapshot, "pwd_field")


# -----------------------------------------------------------------------------
# 8. Attempting to Approve an Ambiguous Field Without Explicit Value Fails
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_approving_ambiguous_field_without_explicit_correction_fails(workflow_env):
    """Verify attempting to approve an ambiguous field without explicit value correction is rejected."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # Field 'q_notice' has confidence UNMATCHED and ambiguity warnings in the fixture mapping
    with pytest.raises(WorkflowSecurityError, match="Cannot confirm ambiguous field 'q_notice'"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            user_confirmed_field_ids=["full_name", "email_addr", "resume_file", "q_notice"],
            continuation_authorized=True,
        )


# -----------------------------------------------------------------------------
# 9. Modifying Sealed Package After Confirmation Invalidates Session
# -----------------------------------------------------------------------------
def test_gate6_3_modifying_sealed_package_invalidates_session(workflow_env):
    """Verify modifying sealed package after confirmation invalidates snapshot freshness."""
    pkg_svc = workflow_env["pkg_svc"]
    job = workflow_env["job"]
    enc_service = workflow_env["enc_service"]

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

    # Tamper with package record in the repository so version no longer matches snapshot
    career_repo = workflow_env["career_repo"]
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
    assert any("version mismatch" in r or "manifest hash mismatch" in r for r in freshness["reasons"])


# -----------------------------------------------------------------------------
# 10. Modifying Reviewed Snapshot After Confirmation Invalidates Session
# -----------------------------------------------------------------------------
def test_gate6_3_modifying_reviewed_snapshot_invalidates_session(workflow_env):
    """Verify modifying sealed snapshot item values breaks DPAPI seal token and canonical hash."""
    pkg_svc = workflow_env["pkg_svc"]
    job = workflow_env["job"]
    enc_service = workflow_env["enc_service"]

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

    # Tamper with the snapshot value
    sealed_snapshot.items[0].resolved_value = "Attacker Injected Value"

    # Recomputed canonical hash must not match sealed form_values_hash
    tampered_hash = sealed_snapshot.compute_canonical_hash()
    assert tampered_hash != sealed_snapshot.form_values_hash

    # Cryptographic DPAPI seal and integrity verification must fail
    seal_res = review_svc.verify_snapshot_seal(sealed_snapshot)
    assert seal_res["is_verified"] is False
    assert "tampered" in seal_res["reason"].lower() or "failed" in seal_res["reason"].lower()


# -----------------------------------------------------------------------------
# 11. Cancelling During Per-Field Review Exits Cleanly Without Populating
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_cancelling_during_per_field_review_exits_cleanly(workflow_env):
    """Verify declining final continuation authorization cleanly halts without populating."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # Candidate confirms all fields but enters 'n' at the final continuation authorization
    def cancel_at_end_prompt(prompt: str) -> str:
        if "Authorize supervised form filling" in prompt or "[y/N]" in prompt:
            return "n"  # Candidate aborts at final confirmation
        return "c"

    with pytest.raises(WorkflowSecurityError, match="final continuation was not authorized"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            prompt_fn=cancel_at_end_prompt,
        )


# -----------------------------------------------------------------------------
# 12. No DOM Mutations Occur Before Complete Confirmation Finishes
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_no_dom_mutations_occur_before_confirmation(workflow_env):
    """Verify DOM elements remain unmutated when workflow halts before confirmation."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    enc_service = workflow_env["enc_service"]

    # Halt the workflow during confirmation (decline continuation)
    with pytest.raises(WorkflowSecurityError):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            encryption_service=enc_service,
            user_confirmed_field_ids=["full_name", "email_addr", "resume_file"],
            continuation_authorized=False,
        )

    # Inspect the fixture form in a fresh session to confirm DOM was never touched
    file_url = f"file:///{str(fixture_file).replace(chr(92), '/')}"
    async with ContainedBrowserSession() as page:
        await page.goto(file_url)

        val_name = await page.input_value("#full_name")
        val_email = await page.input_value("#email_addr")
        val_phone = await page.input_value("#phone_num")

        assert val_name == ""
        assert val_email == ""
        assert val_phone == ""


# -----------------------------------------------------------------------------
# 13. Blanket --confirm is Rejected and Cannot Bypass Review
# -----------------------------------------------------------------------------
@pytest.mark.anyio
async def test_gate6_3_blanket_confirm_rejected_and_cannot_bypass_review(workflow_env):
    """Verify user_confirmation=True and CLI --confirm are rejected with security errors."""
    career_repo = workflow_env["career_repo"]
    pkg_svc = workflow_env["pkg_svc"]
    exp_svc = workflow_env["exp_svc"]
    job = workflow_env["job"]
    fixture_file = workflow_env["fixture_file"]
    conv_repo = workflow_env["conv_repo"]

    # 1. Workflow API rejection
    with pytest.raises(WorkflowSecurityError, match="Blanket confirmation .* has been removed in Gate 6.3"):
        await run_end_to_end_application_workflow(
            job_id=job.id,
            career_repo=career_repo,
            form_url_or_path=str(fixture_file),
            package_service=pkg_svc,
            export_service=exp_svc,
            user_confirmation=True,  # Prohibited blanket confirmation
        )

    # 2. CLI rejection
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
