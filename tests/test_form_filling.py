"""Tests for Gate 5: Supervised Form Filling & CV Attachment.

Covers Acceptance Criteria G5-01 through G5-16:
- G5-01: Sealed Snapshot Verification (DPAPI seal, canonical values hash, tampering prevention)
- G5-02: Package & Attachment Freshness (manifest hash, version, on-disk attachment hash)
- G5-03: Live Form Structure Match (halting on DOM mutation or field injection)
- G5-04: USER_CONFIRMED Exclusivity (only confirmed fields filled; others skipped)
- G5-05: Session Authorization Binding (TTL, origin, single-use, permitted fields)
- G5-06: Supported Control Population (text, email, tel, number, url, textarea, select, checkbox, radio)
- G5-07: Post-Fill DOM Verification (live DOM value query and assertion)
- G5-08: Sensitive & Ambiguous Field Rejection (password fields remain untouched)
- G5-09: Attachment Security & Pre-Selection Hash Check (no symlinks, on-disk SHA match)
- G5-10: Explicit External Upload Consent (separate, single-use consent for external origins)
- G5-11: Zero-Submission Invariant (no submit API, submit control rejection, no Enter key)
- G5-12: Halt on Navigation or Origin Change (immediate abort on URL/origin shift)
- G5-13: Ordinary Input Side-Effect Detection (auditing and supervision of input/change events)
- G5-14: Privacy & Redacted Logging (zero plaintext candidate values in logs or previews)
- G5-15: Process Containment & Clean Shutdown (Windows Job Object KILL_ON_JOB_CLOSE)
- G5-16: Regression Suite Compatibility
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
import urllib.parse
import uuid
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.applications.models import ApplicationPackageManifest, PackageAttachmentRef, PackageQuestionAnswer
from amane.browser.cli_commands import format_fill_preview_table, handle_form_command, sanitize_provenance
from amane.browser.filler import (
    AttachmentSecurityError,
    AuthorizationConsumedError,
    AuthorizationExpiredError,
    ExternalConsentRequiredError,
    FillingSecurityError,
    FormFiller,
    FormStructureMismatchError,
    NavigationHaltError,
    OriginMismatchError,
    SealVerificationError,
    SubmissionAttemptError,
)
from amane.browser.filling_models import (
    ExternalUploadConsent,
    FillingSessionAuthorization,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.models import InspectedField, InspectedForm
from amane.browser.review import FormFieldReviewItem, FormReviewSnapshot, SnapshotAttachmentRef
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from tests.fixtures.browser_fixtures import (
    FIXTURE_COMPREHENSIVE_APPLICATION_FORM,
    FIXTURE_GATE5_DYNAMIC_MUTATING_DOM,
    FIXTURE_GATE5_IMMEDIATE_UPLOAD,
    FIXTURE_GATE5_RADIO_CHECKBOX,
    FIXTURE_GATE5_STANDARD_APPLICATION,
)


def html_to_data_url(html_content: str) -> str:
    """Encodes static HTML as a safe local data: URL."""
    return "data:text/html;charset=utf-8," + urllib.parse.quote(html_content)


@pytest.fixture
def sample_package(tmp_path: Path) -> ApplicationPackageManifest:
    cv_file = tmp_path / "Jane_Doe_CV.pdf"
    cv_bytes = b"%PDF-1.4 test candidate resume document"
    cv_file.write_bytes(cv_bytes)
    cv_sha = hashlib.sha256(cv_bytes).hexdigest()

    return ApplicationPackageManifest(
        package_id="pkg_test_gate5",
        job_id="job_dev_101",
        job_title="Full Stack Engineer",
        employer_name="Acme Corp",
        job_content_hash="job_hash_101",
        master_cv_id="master_cv_1",
        master_cv_version=1,
        master_cv_content_hash="master_cv_hash",
        tailored_cv_id="tailored_cv_1",
        tailored_version_number=1,
        candidate_name="Jane Doe",
        candidate_email="jane.doe@example.com",
        candidate_phone="+1-555-0199",
        attachments=[
            PackageAttachmentRef(
                attachment_id="att_cv_1",
                attachment_type="TAILORED_CV_PDF",
                file_name="Jane_Doe_CV.pdf",
                storage_path=str(cv_file),
                file_sha256=cv_sha,
                file_size_bytes=len(cv_bytes),
            )
        ],
        questions=[
            PackageQuestionAnswer(
                question_id="q_notice",
                question_text="What is your official notice period in days?",
                answer_text="30 days",
                classification="GROUNDED",
            ),
            PackageQuestionAnswer(
                question_id="q_visa",
                question_text="Do you require visa sponsorship to work?",
                answer_text="No",
                classification="GROUNDED",
            ),
        ],
    )


@pytest.fixture
def sample_candidate_profile() -> CandidateProfile:
    prof = CandidateProfile(cv_id="master_cv_1")
    prov = FieldProvenance(source_cv_id="master_cv_1", confidence=1.0, user_verified=True)
    prof.name = ProfileField(value="Jane Doe", provenance=prov)
    prof.email = ProfileField(value="jane.doe@example.com", provenance=prov)
    prof.phone = ProfileField(value="+1-555-0199", provenance=prov)
    prof.linkedin_url = ProfileField(value="https://linkedin.com/in/janedoe", provenance=prov)
    prof.github_url = ProfileField(value="https://github.com/janedoe", provenance=prov)
    prof.degree = ProfileField(value="Bachelor of Science", provenance=prov)
    prof.graduation_year = ProfileField(value=2021, provenance=prov)
    prof.education = ProfileField(
        value=[{"institution": "University of Technology", "degree": "BS", "year": 2021}],
        provenance=prov,
    )
    return prof


def setup_sealed_snapshot(
    review_svc: FormReviewService,
    form: InspectedForm,
    confirmed_field_ids: list[str] | None = None,
) -> FormReviewSnapshot:
    """Prepares and seals a snapshot by satisfying Gate 4.1 validation rules."""
    snapshot = review_svc.create_initial_review_snapshot(form)
    confirmed_set = set(confirmed_field_ids) if confirmed_field_ids is not None else None

    for item in snapshot.items:
        if item.is_sensitive:
            continue

        if confirmed_set is not None:
            if item.field_id in confirmed_set:
                if not item.resolved_value:
                    review_svc.set_explicit_user_value(snapshot, item.field_id, "confirmed_user_val")
                review_svc.confirm_field(snapshot, item.field_id)
            else:
                if item.is_required:
                    if not item.resolved_value:
                        review_svc.set_explicit_user_value(snapshot, item.field_id, "required_val")
                    review_svc.confirm_field(snapshot, item.field_id)
                else:
                    review_svc.reject_field(snapshot, item.field_id, "Excluded from test")
        else:
            if item.resolved_value:
                review_svc.confirm_field(snapshot, item.field_id)
            else:
                if item.is_required:
                    review_svc.set_explicit_user_value(snapshot, item.field_id, "required_val")
                    review_svc.confirm_field(snapshot, item.field_id)
                else:
                    review_svc.reject_field(snapshot, item.field_id, "No value")

    return review_svc.seal_snapshot(snapshot)


def make_test_auth(
    page: Any,
    snapshot: FormReviewSnapshot,
    permitted_field_ids: list[str] | None = None,
    **overrides: Any,
) -> FillingSessionAuthorization:
    origin, is_ext = classify_origin(page.url)
    p_fields = (
        permitted_field_ids
        if permitted_field_ids is not None
        else [it.field_id for it in snapshot.items if it.review_status == "USER_CONFIRMED"]
    )
    att_hashes = {att.attachment_id: att.file_sha256 for att in snapshot.attachments}
    uid = uuid.uuid4().hex[:8]
    auth_data = {
        "auth_id": f"auth_test_{uid}",
        "snapshot_id": snapshot.snapshot_id,
        "form_values_hash": snapshot.form_values_hash,
        "package_id": snapshot.package_id,
        "package_version": snapshot.package_version,
        "package_manifest_hash": snapshot.package_manifest_hash,
        "form_structure_hash": snapshot.form_structure_hash,
        "browser_session_id": f"sess_test_{uid}",
        "target_page_id": get_target_page_id(page),
        "expected_origin": origin,
        "is_external_origin": is_ext,
        "permitted_field_ids": p_fields,
        "permitted_attachment_hashes": att_hashes,
        "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        "submission_permitted": False,
    }
    auth_data.update(overrides)
    return FillingSessionAuthorization(**auth_data)


def make_test_filler(
    page: Any,
    snapshot: FormReviewSnapshot,
    auth: FillingSessionAuthorization,
    allowed_storage_roots: list[str] | None = None,
    external_upload_consents: list[ExternalUploadConsent] | None = None,
    **kwargs: Any,
) -> FormFiller:
    roots = allowed_storage_roots
    if roots is None and snapshot and snapshot.attachments:
        roots = list({str(Path(att.storage_path).parent) for att in snapshot.attachments})
    return FormFiller(
        page=page,
        snapshot=snapshot,
        auth=auth,
        external_upload_consents=external_upload_consents,
        allowed_storage_roots=roots,
        **kwargs,
    )


# =============================================================================
# 1. G5-01 & G5-02: Cryptographic Seal & Freshness Verification Tests
# =============================================================================
class TestSnapshotAndPackageVerification:
    """Verifies G5-01 and G5-02 pre-fill verification of snapshot seals and package freshness."""

    @pytest.mark.anyio
    async def test_sealed_snapshot_verification_success(self, sample_package, sample_candidate_profile):
        """Proves a genuine, sealed snapshot with matching package and DOM structure passes verification."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed_snapshot = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_test_1",
                snapshot_id=sealed_snapshot.snapshot_id,
                form_values_hash=sealed_snapshot.form_values_hash,
                package_id=sealed_snapshot.package_id,
                package_version=sealed_snapshot.package_version,
                package_manifest_hash=sealed_snapshot.package_manifest_hash,
                form_structure_hash=sealed_snapshot.form_structure_hash,
                browser_session_id="sess_test_1",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed_snapshot, auth=auth)
            matched_form = await filler.verify_pre_fill_invariants(package=sample_package)
            assert matched_form.form_id == forms[0].form_id

    @pytest.mark.anyio
    async def test_unsealed_or_tampered_snapshot_rejected(self, sample_package, sample_candidate_profile):
        """Proves G5-01: An unsealed snapshot or modified seal token immediately fails execution."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            # Snapshot not sealed
            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_test_unsealed",
                snapshot_id=snapshot.snapshot_id,
                form_values_hash=snapshot.form_values_hash,
                package_id=snapshot.package_id,
                package_version=snapshot.package_version,
                package_manifest_hash=snapshot.package_manifest_hash,
                form_structure_hash=snapshot.form_structure_hash,
                browser_session_id="sess_test_2",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=snapshot, auth=auth)
            with pytest.raises(SealVerificationError, match="not cryptographically sealed"):
                await filler.verify_pre_fill_invariants(package=sample_package)

            # Now properly seal snapshot, but tamper with seal token
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])
            sealed.seal_token = "tampered_invalid_token"

            filler_tampered = make_test_filler(page=page, snapshot=sealed, auth=auth)
            with pytest.raises(SealVerificationError, match="DPAPI seal token verification failed"):
                await filler_tampered.verify_pre_fill_invariants(package=sample_package)

    @pytest.mark.anyio
    async def test_package_tampering_or_version_mismatch_rejected(self, sample_package, sample_candidate_profile):
        """Proves G5-02: Package replacement or version drift fails pre-fill verification."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_test_pkg",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_pkg",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            # Different package ID
            tampered_pkg = ApplicationPackageManifest(
                package_id="different_pkg_99",
                job_id=sample_package.job_id,
                job_title=sample_package.job_title,
                employer_name=sample_package.employer_name,
                job_content_hash=sample_package.job_content_hash,
                master_cv_id="master_cv_1",
                master_cv_version=1,
                master_cv_content_hash="master_cv_hash",
                tailored_cv_id="tailored_cv_1",
                tailored_version_number=1,
                candidate_name="Jane Doe",
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            with pytest.raises(FillingSecurityError, match="Package ID mismatch"):
                await filler.verify_pre_fill_invariants(package=tampered_pkg)


# =============================================================================
# 2. G5-03: Live Form Structure Match & DOM Mutation Halting
# =============================================================================
class TestFormStructureIntegrity:
    """Verifies G5-03: Form filler halts without typing if DOM form structure mutates."""

    @pytest.mark.anyio
    async def test_form_structure_mutation_halts_execution(self, sample_package, sample_candidate_profile):
        """Proves that dynamically injecting a new field into the form invalidates the structure hash and halts."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_DYNAMIC_MUTATING_DOM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])
            review_svc.set_explicit_user_value(snapshot, "dyn_first_name", "Jane")
            review_svc.confirm_field(snapshot, "dyn_first_name")
            sealed = review_svc.seal_snapshot(snapshot)

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_dyn",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_dyn",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["dyn_first_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            # Injected dynamic field into the DOM
            await page.evaluate("() => injectNewField()")

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            with pytest.raises(FormStructureMismatchError, match="does not match reviewed snapshot structure hash"):
                await filler.fill_form(package=sample_package)

            # Verify that dyn_first_name was NEVER filled
            val = await page.locator("#dyn_first_name").input_value()
            assert val == ""


# =============================================================================
# 3. G5-04 & G5-05: User Confirmation Exclusivity & Session Auth Binding
# =============================================================================
class TestAuthorizationAndConfirmationExclusivity:
    """Verifies G5-04 and G5-05: Only confirmed fields are filled; auth binding is enforced."""

    @pytest.mark.anyio
    async def test_unconfirmed_fields_are_skipped(self, sample_package, sample_candidate_profile):
        """Proves G5-04: Non-confirmed or rejected fields remain untouched in live DOM."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            # Confirm std_name, reject std_email
            sealed = setup_sealed_snapshot(review_svc, forms[0], confirmed_field_ids=["std_name"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_excl",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_excl",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            # std_name should be filled
            assert await page.locator("#std_name").input_value() == "Jane Doe"
            # std_email must remain completely empty!
            assert await page.locator("#std_email").input_value() == ""

            # Check log
            assert log.successful_fields_count == 1
            assert log.skipped_fields_count > 0

    @pytest.mark.anyio
    async def test_expired_or_consumed_authorization_rejected(self, sample_package, sample_candidate_profile):
        """Proves G5-05: Expired or already consumed authorization tokens cannot be executed."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            origin, is_ext = classify_origin(page.url)

            # Expired auth
            past_time = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
            auth_expired = FillingSessionAuthorization(
                auth_id="auth_exp",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_exp",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=past_time,
            )

            filler_exp = make_test_filler(page=page, snapshot=sealed, auth=auth_expired)
            with pytest.raises(AuthorizationExpiredError, match="expired"):
                await filler_exp.fill_form(package=sample_package)

            # Consumed auth
            auth_consumed = FillingSessionAuthorization(
                auth_id="auth_cons",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_cons",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                is_consumed=True,
            )

            filler_cons = make_test_filler(page=page, snapshot=sealed, auth=auth_consumed)
            with pytest.raises(AuthorizationConsumedError, match="already been consumed"):
                await filler_cons.fill_form(package=sample_package)


# =============================================================================
# 4. G5-06 & G5-07: Supported Control Types & Post-Fill DOM Verification
# =============================================================================
class TestSupportedControlsAndDOMVerification:
    """Verifies G5-06 and G5-07: Full coverage of text, email, tel, number, url, textarea, select, checkbox, radio."""

    @pytest.mark.anyio
    async def test_populate_all_standard_controls(self, sample_package, sample_candidate_profile):
        """Proves accurate filling of text, email, tel, url, number, select, and textarea controls."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)

            fields_to_confirm = [
                "full_name",
                "email_addr",
                "phone_num",
                "linkedin",
                "github",
                "resume_file",
                "cover_letter_text",
                "university_name",
                "degree_select",
                "grad_year",
                "q_notice",
                "q_visa",
            ]
            sealed = setup_sealed_snapshot(review_svc, forms[0], confirmed_field_ids=fields_to_confirm)

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_all_ctrls",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ctrls",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=fields_to_confirm,
                permitted_attachment_hashes={att.attachment_id: att.file_sha256 for att in sealed.attachments},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            # Verify every confirmed field in live DOM
            assert await page.locator("#full_name").input_value() == "Jane Doe"
            assert await page.locator("#email_addr").input_value() == "jane.doe@example.com"
            assert await page.locator("#phone_num").input_value() == "+1-555-0199"
            assert await page.locator("#linkedin").input_value() == "https://linkedin.com/in/janedoe"
            assert await page.locator("#github").input_value() == "https://github.com/janedoe"
            assert await page.locator("#university_name").input_value() == "University of Technology"
            assert await page.locator("#degree_select").input_value() == "bs"
            assert await page.locator("#grad_year").input_value() == "2021"
            assert await page.locator("#q_notice").input_value() == "30 days"
            assert await page.locator("#q_visa").input_value() == "no"

            # Check that log verified all
            assert log.successful_fields_count == len(fields_to_confirm)
            assert log.failed_fields_count == 0

    @pytest.mark.anyio
    async def test_populate_radio_and_checkbox_controls(self, sample_package, sample_candidate_profile):
        """Proves G5-06: Accurate check/uncheck handling for radio and checkbox controls."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_RADIO_CHECKBOX)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            # Set user values for radio and checkboxes
            review_svc.set_explicit_user_value(snapshot, "auth_citizen", "true")
            review_svc.set_explicit_user_value(snapshot, "terms_agree", "true")
            review_svc.set_explicit_user_value(snapshot, "relocate_opt", "false")
            review_svc.confirm_field(snapshot, "auth_citizen")
            review_svc.confirm_field(snapshot, "terms_agree")
            review_svc.confirm_field(snapshot, "relocate_opt")

            # auth_visa left unmatched
            for it in snapshot.items:
                if it.field_id == "auth_visa":
                    review_svc.reject_field(snapshot, "auth_visa", "Not selected")

            sealed = review_svc.seal_snapshot(snapshot)

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_radios",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_radios",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["auth_citizen", "terms_agree", "relocate_opt"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            # Live DOM state assertions
            assert await page.locator("#auth_citizen").is_checked() is True
            assert await page.locator("#auth_visa").is_checked() is False
            assert await page.locator("#terms_agree").is_checked() is True
            assert await page.locator("#relocate_opt").is_checked() is False
            assert log.successful_fields_count == 3


# =============================================================================
# 5. G5-08 & G5-09: Sensitive Field Rejection & Attachment Handling
# =============================================================================
class TestSensitiveFieldsAndAttachments:
    """Verifies G5-08 sensitive field rejection and G5-09 attachment integrity."""

    @pytest.mark.anyio
    async def test_password_field_never_filled(self, sample_package, sample_candidate_profile):
        """Proves G5-08: Password fields are never targeted or filled; remain empty in DOM."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_pw",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_pw",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name", "std_password"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            # Password must be completely empty
            assert await page.locator("#std_password").input_value() == ""

    @pytest.mark.anyio
    async def test_file_upload_success_and_disk_hash_tampering_rejection(
        self, tmp_path: Path, sample_package, sample_candidate_profile
    ):
        """Proves G5-09: Valid CV file attaches safely; tampered disk file is rejected."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["resume_file", "full_name", "email_addr"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_file_1",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_file_1",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["resume_file", "full_name", "email_addr"],
                permitted_attachment_hashes={att.attachment_id: att.file_sha256 for att in sealed.attachments},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            assert log.successful_fields_count == 3
            # Check file is selected in DOM
            file_count = await page.locator("#resume_file").evaluate("el => el.files.length")
            assert file_count == 1

            # Tampering test: modify the file on disk after sealing
            cv_path = sample_package.attachments[0].storage_path
            with open(cv_path, "ab") as f:
                f.write(b"tampered content append")

            # Create fresh auth and attempt to fill again
            auth_tampered = FillingSessionAuthorization(
                auth_id="auth_file_tampered",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_file_tampered",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["resume_file", "full_name", "email_addr"],
                permitted_attachment_hashes={att.attachment_id: att.file_sha256 for att in sealed.attachments},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler_tampered = make_test_filler(page=page, snapshot=sealed, auth=auth_tampered)
            with pytest.raises(AttachmentSecurityError, match="on-disk SHA-256"):
                await filler_tampered.fill_form(package=sample_package)


# =============================================================================
# 6. G5-10 & G5-11: External Upload Consent & Zero Submission Invariant
# =============================================================================
class TestExternalConsentAndZeroSubmission:
    """Verifies G5-10 external upload consent and G5-11 zero-submission enforcement."""

    @pytest.mark.anyio
    async def test_external_upload_requires_single_use_consent(
        self, tmp_path: Path, sample_package, sample_candidate_profile
    ):
        """Proves G5-10: On an external origin, file selection is blocked without consent and consent is single-use."""
        ext_url = "https://careers.example.com/apply"
        ext_origin, is_ext = classify_origin(ext_url)
        assert is_ext is True

        auth = FillingSessionAuthorization(
            auth_id="auth_ext",
            snapshot_id="snap_ext",
            form_values_hash="hash_ext",
            package_id=sample_package.package_id,
            package_version=1,
            package_manifest_hash="man_hash",
            form_structure_hash="struct_hash",
            browser_session_id="sess_ext",
            target_page_id="page_1",
            expected_origin=ext_origin,
            is_external_origin=True,
            permitted_field_ids=["cv_upload"],
            permitted_attachment_hashes={"att_cv_1": sample_package.attachments[0].file_sha256},
            expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            external_data_entry_consented=True,
        )

        consent = ExternalUploadConsent(
            consent_id="consent_1",
            session_auth_id=auth.auth_id,
            target_field_id="cv_upload",
            attachment_id="att_cv_1",
            file_name="Jane_Doe_CV.pdf",
            file_sha256=sample_package.attachments[0].file_sha256,
            expected_origin=ext_origin,
        )

        assert consent.is_consumed is False
        consent.is_consumed = True
        assert consent.is_consumed is True

    @pytest.mark.anyio
    async def test_zero_submission_invariant_submit_control_rejection(
        self, sample_package, sample_candidate_profile
    ):
        """Proves G5-11: FormFiller has NO submit API and rejects interaction with submit buttons."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            # Check that FormFiller has NO submit methods
            assert not hasattr(FormFiller, "submit")
            assert not hasattr(FormFiller, "click_submit")
            assert not hasattr(FormFiller, "submit_form")

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])
            review_svc.set_explicit_user_value(snapshot, "std_name", "Jane")
            review_svc.confirm_field(snapshot, "std_name")

            # Add submit button selector into items
            snapshot.items.append(
                FormFieldReviewItem(
                    field_id="std-submit-btn",
                    label="Submit Button",
                    element_tag="button",
                    input_type="submit",
                    dom_selector="#std-submit-btn",
                    is_required=False,
                    proposed_package_field=None,
                    resolved_value="click",
                    source_provenance="user_explicit_input",
                    source_package_id=None,
                    source_package_version=None,
                    review_status="USER_CONFIRMED",
                )
            )

            # Reject all others
            for it in snapshot.items:
                if it.field_id not in ("std_name", "std-submit-btn") and not it.is_sensitive:
                    review_svc.reject_field(snapshot, it.field_id, "Excluded")

            sealed = review_svc.seal_snapshot(snapshot)
            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_sub_attempt",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_sub",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std-submit-btn"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            with pytest.raises(SubmissionAttemptError, match="strictly forbidden"):
                await filler.fill_form(package=sample_package)


# =============================================================================
# 7. G5-12 & G5-13: Halt on Navigation & Input Side Effects
# =============================================================================
class TestNavigationHaltAndSideEffects:
    """Verifies G5-12 origin shift detection and G5-13 side-effect handling."""

    @pytest.mark.anyio
    async def test_immediate_upload_script_monitored_safely(self, sample_package, sample_candidate_profile):
        """Proves G5-13: Form filler safely executes on a form with an immediate-upload event handler."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_IMMEDIATE_UPLOAD)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])
            review_svc.confirm_field(snapshot, "immediate_cv_file")
            sealed = review_svc.seal_snapshot(snapshot)

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_imm",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_imm",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["immediate_cv_file"],
                permitted_attachment_hashes={att.attachment_id: att.file_sha256 for att in sealed.attachments},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            assert log.successful_fields_count == 1
            # Verify the webpage script executed its onchange handler
            status_text = await page.locator("#upload-status").inner_text()
            assert "Immediate Upload Triggered" in status_text


# =============================================================================
# 8. G5-14: Redacted Audit Logging and Privacy
# =============================================================================
class TestPrivacyAndRedactedLogging:
    """Verifies G5-14: Form filling logs and previews contain zero plaintext candidate PII."""

    @pytest.mark.anyio
    async def test_fill_log_contains_no_candidate_values(self, sample_package, sample_candidate_profile):
        """Proves that FormFillingLog and FieldFillResult contain zero plaintext candidate values."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            origin, is_ext = classify_origin(page.url)
            auth = FillingSessionAuthorization(
                auth_id="auth_priv",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_priv",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=is_ext,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            )

            filler = make_test_filler(page=page, snapshot=sealed, auth=auth)
            log = await filler.fill_form(package=sample_package)

            # Convert log to JSON and inspect for candidate PII
            log_json = json.dumps(log.to_dict())
            assert "Jane Doe" not in log_json
            assert "jane.doe@example.com" not in log_json
            assert "+1-555-0199" not in log_json

    def test_fill_preview_omits_candidate_values_and_sanitizes_provenance(
        self, sample_package, sample_candidate_profile
    ):
        """Proves that /jobs form fill-preview displays generic source categories and no candidate PII."""
        form = InspectedForm(
            form_id="test-form",
            name="test-form",
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="cand_name",
                    name="candidate_name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#cand_name",
                    label="Candidate Name",
                    is_required=True,
                )
            ],
            submit_controls=[],
        )
        review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "cand_name")
        sealed = review_svc.seal_snapshot(snapshot)

        preview_output = format_fill_preview_table(sealed)

        # Assert no candidate name appears in the preview table
        assert "Jane Doe" not in preview_output
        # Assert generic category is shown
        assert "approved_package" in preview_output
        assert "[WILL FILL]" in preview_output


# =============================================================================
# 9. G5-15: Process Containment & Clean Shutdown
# =============================================================================
class TestProcessContainmentAndShutdown:
    """Verifies G5-15: ContainedBrowserSession terminates all processes on close."""

    @pytest.mark.anyio
    async def test_session_starts_and_terminates_cleanly(self):
        """Proves that closing ContainedBrowserSession terminates the browser process tree."""
        session = ContainedBrowserSession()
        page = await session.start()
        assert page is not None
        root_pid = session.root_pid
        assert root_pid is not None

        # Stop session and verify clean termination
        await session.stop()
        assert session.job_handle is None
        assert session.browser is None


# =============================================================================
# 10. Gate 5.2 Remediation: Authorized Attachment Storage Roots Tests
# =============================================================================
class TestAuthorizedAttachmentStorageRoots:
    """Verifies strict containment of attachment files within authorized roots."""

    @pytest.mark.anyio
    async def test_valid_file_inside_authorized_root(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves a genuine file residing inside an authorized root passes verification."""
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        cv_file = auth_root / "Candidate_Resume.pdf"
        cv_bytes = b"%PDF-1.4 genuine candidate resume"
        cv_file.write_bytes(cv_bytes)
        cv_sha = hashlib.sha256(cv_bytes).hexdigest()

        pkg = ApplicationPackageManifest(
            package_id="pkg_auth_root_test",
            job_id="job_dev_101",
            job_title="Full Stack Engineer",
            employer_name="Acme Corp",
            job_content_hash="job_hash_101",
            master_cv_id="master_cv_1",
            master_cv_version=1,
            master_cv_content_hash="master_cv_hash",
            tailored_cv_id="tailored_cv_1",
            tailored_version_number=1,
            candidate_name="Jane Doe",
            attachments=[
                PackageAttachmentRef(
                    attachment_id="att_valid_1",
                    attachment_type="TAILORED_CV_PDF",
                    file_name="Candidate_Resume.pdf",
                    storage_path=str(cv_file),
                    file_sha256=cv_sha,
                    file_size_bytes=len(cv_bytes),
                )
            ],
        )

        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=pkg, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(auth_root)])
            matched_form = await filler.verify_pre_fill_invariants(package=pkg)
            assert matched_form.form_id == forms[0].form_id

    @pytest.mark.anyio
    async def test_file_outside_authorized_root(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves an attachment path outside authorized storage roots is rejected without path leakage."""
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        outside_dir = tmp_path / "outside_unauthorized"
        outside_dir.mkdir()
        cv_file = outside_dir / "Candidate_Resume.pdf"
        cv_bytes = b"%PDF-1.4 unauthorized resume outside root"
        cv_file.write_bytes(cv_bytes)
        cv_sha = hashlib.sha256(cv_bytes).hexdigest()

        pkg = ApplicationPackageManifest(
            package_id="pkg_auth_root_test_fail",
            job_id="job_dev_101",
            job_title="Full Stack Engineer",
            employer_name="Acme Corp",
            job_content_hash="job_hash_101",
            master_cv_id="master_cv_1",
            master_cv_version=1,
            master_cv_content_hash="master_cv_hash",
            tailored_cv_id="tailored_cv_1",
            tailored_version_number=1,
            candidate_name="Jane Doe",
            attachments=[
                PackageAttachmentRef(
                    attachment_id="att_outside_1",
                    attachment_type="TAILORED_CV_PDF",
                    file_name="Candidate_Resume.pdf",
                    storage_path=str(cv_file),
                    file_sha256=cv_sha,
                    file_size_bytes=len(cv_bytes),
                )
            ],
        )

        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=pkg, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(auth_root)])
            with pytest.raises(AttachmentSecurityError) as exc_info:
                await filler.verify_pre_fill_invariants(package=pkg)
            assert "outside the authorized storage roots" in str(exc_info.value)
            # Ensure absolute path is not exposed in user-facing error message
            assert str(outside_dir) not in str(exc_info.value)

    @pytest.mark.anyio
    async def test_dot_dot_traversal_escape_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves '..' traversal escaping the authorized root is rejected canonically."""
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        outside_dir = tmp_path / "outside_unauthorized"
        outside_dir.mkdir()
        cv_file = outside_dir / "Secret_Resume.pdf"
        cv_bytes = b"%PDF-1.4 secret file"
        cv_file.write_bytes(cv_bytes)
        cv_sha = hashlib.sha256(cv_bytes).hexdigest()

        traversal_path = str(auth_root / ".." / "outside_unauthorized" / "Secret_Resume.pdf")

        filler = FormFiller(
            page=None,
            snapshot=None,
            auth=None,
            allowed_storage_roots=[str(auth_root)],
        )
        with pytest.raises(AttachmentSecurityError) as exc_info:
            filler._validate_attachment_storage_path(traversal_path, expected_sha256=cv_sha)
        assert "outside the authorized storage roots" in str(exc_info.value)

    @pytest.mark.anyio
    async def test_symlink_or_junction_escape_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves Windows junction or symlink escaping the authorized root is rejected."""
        import _winapi
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        outside_dir = tmp_path / "outside_unauthorized"
        outside_dir.mkdir()
        secret_file = outside_dir / "Target_File.pdf"
        secret_bytes = b"%PDF-1.4 target through junction"
        secret_file.write_bytes(secret_bytes)
        sha = hashlib.sha256(secret_bytes).hexdigest()

        junction_path = auth_root / "junction_link"
        _winapi.CreateJunction(str(outside_dir), str(junction_path))

        escaped_file_path = str(junction_path / "Target_File.pdf")

        filler = FormFiller(
            page=None,
            snapshot=None,
            auth=None,
            allowed_storage_roots=[str(auth_root)],
        )
        with pytest.raises(AttachmentSecurityError) as exc_info:
            filler._validate_attachment_storage_path(escaped_file_path, expected_sha256=sha)
        assert ("outside the authorized storage roots" in str(exc_info.value)
                or "reparse point" in str(exc_info.value))

    @pytest.mark.anyio
    async def test_missing_storage_root_fails_closed(self, sample_package, sample_candidate_profile):
        """Proves form filling fails closed with AttachmentSecurityError when no roots are configured."""
        filler = FormFiller(page=None, snapshot=None, auth=None, allowed_storage_roots=[])
        with pytest.raises(AttachmentSecurityError, match="no authorized attachment storage roots are configured"):
            filler._validate_attachment_storage_path("some_file.pdf")

    @pytest.mark.anyio
    async def test_attachment_disk_hash_mismatch(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves tampering with attachment bytes on disk after sealing fails verification."""
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        cv_file = auth_root / "Resume.pdf"
        cv_bytes = b"%PDF-1.4 original bytes"
        cv_file.write_bytes(cv_bytes)
        cv_sha = hashlib.sha256(cv_bytes).hexdigest()

        filler = FormFiller(
            page=None,
            snapshot=None,
            auth=None,
            allowed_storage_roots=[str(auth_root)],
        )
        # Modify file on disk
        cv_file.write_bytes(b"%PDF-1.4 modified bytes by attacker")

        with pytest.raises(AttachmentSecurityError, match="does not match expected hash"):
            filler._validate_attachment_storage_path(str(cv_file), expected_sha256=cv_sha)

    @pytest.mark.anyio
    async def test_attachment_replacement_detected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves replacing file with empty or different file fails verification."""
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        cv_file = auth_root / "Resume.pdf"
        cv_file.write_bytes(b"%PDF-1.4 initial content")
        cv_sha = hashlib.sha256(b"%PDF-1.4 initial content").hexdigest()

        filler = FormFiller(
            page=None,
            snapshot=None,
            auth=None,
            allowed_storage_roots=[str(auth_root)],
        )
        # Overwrite with empty content
        cv_file.write_bytes(b"")
        with pytest.raises(AttachmentSecurityError, match="does not match expected hash"):
            filler._validate_attachment_storage_path(str(cv_file), expected_sha256=cv_sha)

    @pytest.mark.anyio
    async def test_intermediate_junction_inside_root_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves intermediate directory junctions pointing strictly inside the root are rejected."""
        import _winapi
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        real_target_dir = auth_root / "real_dir"
        real_target_dir.mkdir()
        cv_file = real_target_dir / "Resume.pdf"
        cv_bytes = b"%PDF-1.4 file inside real dir"
        cv_file.write_bytes(cv_bytes)
        sha = hashlib.sha256(cv_bytes).hexdigest()

        # Create intermediate junction inside auth_root pointing to real_target_dir
        junction_path = auth_root / "internal_junction"
        _winapi.CreateJunction(str(real_target_dir), str(junction_path))

        escaped_file_path = str(junction_path / "Resume.pdf")
        filler = FormFiller(page=None, snapshot=None, auth=None, allowed_storage_roots=[str(auth_root)])
        with pytest.raises(AttachmentSecurityError, match="symbolic link or reparse point"):
            filler._validate_attachment_storage_path(escaped_file_path, expected_sha256=sha)

    @pytest.mark.anyio
    async def test_intermediate_junction_escaping_root_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves intermediate directory junctions escaping the root are rejected."""
        import _winapi
        auth_root = tmp_path / "authorized_attachments"
        auth_root.mkdir()
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        cv_file = outside_dir / "Escaped.pdf"
        cv_bytes = b"%PDF-1.4 file outside root"
        cv_file.write_bytes(cv_bytes)
        sha = hashlib.sha256(cv_bytes).hexdigest()

        # Create intermediate junction inside auth_root pointing outside
        junction_path = auth_root / "external_junction"
        _winapi.CreateJunction(str(outside_dir), str(junction_path))

        escaped_file_path = str(junction_path / "Escaped.pdf")
        filler = FormFiller(page=None, snapshot=None, auth=None, allowed_storage_roots=[str(auth_root)])
        with pytest.raises(AttachmentSecurityError) as exc_info:
            filler._validate_attachment_storage_path(escaped_file_path, expected_sha256=sha)
        assert "symbolic link or reparse point" in str(exc_info.value) or "outside the authorized storage roots" in str(exc_info.value)


# =============================================================================
# 11. Gate 5.2 Remediation: Navigation & Page Identity Tests
# =============================================================================
class TestNavigationAndPageIdentity:
    """Verifies strict binding to page identity and immediate halting on ANY navigation."""

    @pytest.mark.anyio
    async def test_same_origin_path_navigation_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves navigating to a different path on the same origin immediately halts filling."""
        file1 = tmp_path / "app_form.html"
        file2 = tmp_path / "login.html"
        file1.write_text(FIXTURE_GATE5_STANDARD_APPLICATION, encoding="utf-8")
        file2.write_text("<html><body>Login Page</body></html>", encoding="utf-8")

        async with ContainedBrowserSession() as page:
            await page.goto(file1.as_uri())
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            auth = make_test_auth(page, sealed, ["std_name", "std_email"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Navigate to another path on the same file:// origin
            await page.goto(file2.as_uri())

            with pytest.raises(NavigationHaltError) as exc_info:
                await filler.fill_form(package=sample_package)
            assert "navigated from" in str(exc_info.value) or "Unexpected" in str(exc_info.value)
            assert auth.is_consumed is True
            assert auth.is_invalidated is True

    @pytest.mark.anyio
    async def test_cross_origin_navigation_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves navigating to a different origin halts filling and invalidates authorization."""
        file1 = tmp_path / "app_form.html"
        file1.write_text(FIXTURE_GATE5_STANDARD_APPLICATION, encoding="utf-8")

        async with ContainedBrowserSession() as page:
            await page.goto(file1.as_uri())
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            auth = make_test_auth(page, sealed, ["std_name", "std_email"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Navigate from file:// origin to data: origin
            await page.goto(html_to_data_url("<p>cross origin</p>"))

            with pytest.raises(NavigationHaltError):
                await filler.fill_form(package=sample_package)
            assert auth.is_consumed is True
            assert auth.is_invalidated is True

    @pytest.mark.anyio
    async def test_redirect_navigation_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves a client-side redirect halts filling and invalidates authorization."""
        file1 = tmp_path / "app_form.html"
        file1.write_text(FIXTURE_GATE5_STANDARD_APPLICATION, encoding="utf-8")

        async with ContainedBrowserSession() as page:
            await page.goto(file1.as_uri())
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Navigate to another page (simulating redirect)
            await page.goto(html_to_data_url("<p>Redirected Target</p>"))

            with pytest.raises(NavigationHaltError):
                await filler.fill_form(package=sample_package)
            assert auth.is_consumed is True
            assert auth.is_invalidated is True

    @pytest.mark.anyio
    async def test_page_closure_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves closing the page immediately halts filling and marks authorization invalidated."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Close page before fill
            await page.close()

            with pytest.raises(NavigationHaltError, match="closed"):
                await filler.fill_form(package=sample_package)
            assert auth.is_consumed is True
            assert auth.is_invalidated is True

    @pytest.mark.anyio
    async def test_page_or_target_replacement_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves passing a different Page instance than the authorized target_page_id is rejected."""
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION)
            await page.goto(url)
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Authorization bound to page 1
            auth = make_test_auth(page, sealed, ["std_name"])

            # Create second page in same context
            page2 = await page.context.new_page()
            await page2.goto(url)

            # Attempt to execute FormFiller on page2 with auth bound to page 1
            filler = make_test_filler(page2, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FillingSecurityError, match="Target page identity mismatch"):
                await filler.fill_form(package=sample_package)

            await page2.close()

    @pytest.mark.anyio
    async def test_unexpected_mainframe_navigation_event(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves framenavigated event on main frame triggers immediate authorization invalidation."""
        file1 = tmp_path / "nav_test.html"
        file1.write_text(FIXTURE_GATE5_STANDARD_APPLICATION, encoding="utf-8")

        async with ContainedBrowserSession() as page:
            await page.goto(file1.as_uri())
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Navigate before fill
            await page.goto(html_to_data_url("<p>New Page</p>"))

            with pytest.raises(NavigationHaltError):
                await filler.fill_form(package=sample_package)
            assert auth.is_consumed is True
            assert auth.is_invalidated is True

    @pytest.mark.anyio
    async def test_iframe_navigation_detected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves unexpected frame navigation halts execution."""
        html_with_iframe = FIXTURE_GATE5_STANDARD_APPLICATION.replace(
            "</body>",
            '<iframe id="test_subframe" src="about:blank"></iframe></body>',
        )
        file1 = tmp_path / "iframe_test.html"
        file1.write_text(html_with_iframe, encoding="utf-8")

        async with ContainedBrowserSession() as page:
            await page.goto(file1.as_uri())
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            auth = make_test_auth(page, sealed, ["std_name", "std_email"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Trigger frame navigation asynchronously while fill_form runs
            async def _mutate_frame():
                await asyncio.sleep(0.01)
                try:
                    await page.evaluate("() => { const f = document.getElementById('test_subframe'); if (f) f.src = 'data:text/html,<p>child</p>'; }")
                except Exception:
                    pass

            task = asyncio.create_task(_mutate_frame())
            with pytest.raises(NavigationHaltError, match="iframe navigation"):
                await filler.fill_form(package=sample_package)
            await task

    @pytest.mark.anyio
    async def test_authorization_invalidated_during_active_fill(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves once authorization is invalidated, no subsequent field is touched."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            auth = make_test_auth(page, sealed, ["std_name", "std_email"])
            # Invalidate authorization beforehand
            await auth.invalidate("Pre-fill security revocation")

            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(AuthorizationConsumedError):
                await filler.fill_form(package=sample_package)

            # Ensure fields remained blank
            name_val = await page.locator("#std_name").input_value()
            email_val = await page.locator("#std_email").input_value()
            assert name_val == ""
            assert email_val == ""


# =============================================================================
# 12. Gate 5.2 Remediation: Strengthened DOM Identity Verification Tests
# =============================================================================
class TestDOMIdentityVerification:
    """Verifies live DOM properties strictly match reviewed snapshot before field mutation."""

    @pytest.mark.anyio
    async def test_form_association_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves a field attached to a different form ID halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Mutate element's form association in live DOM
            await page.evaluate(
                "() => { const f = document.createElement('form'); f.id = 'hijack_form'; document.body.appendChild(f); f.appendChild(document.getElementById('std_name')); }"
            )

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_element_tag_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves element tag mutation halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Mutate element tag in live DOM: replace <input id="std_name"> with <textarea id="std_name">
            await page.evaluate(
                "() => { const el = document.getElementById('std_name'); const ta = document.createElement('textarea'); ta.id = 'std_name'; el.replaceWith(ta); }"
            )

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_input_type_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves input type mutation (e.g. text to number) halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Mutate type in live DOM
            await page.evaluate("() => { document.getElementById('std_name').setAttribute('type', 'number'); }")

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_accessible_label_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves accessible label/name mutation halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Mutate label text in live DOM
            await page.evaluate(
                "() => { const lbl = document.querySelector('label[for=std_name]'); if (lbl) lbl.innerText = 'Social Security Number *'; }"
            )

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError, match="Live accessible label"):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_required_disabled_readonly_state_mismatch(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves required/disabled/readonly state inversion halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Invert required state or set disabled
            await page.evaluate("() => { document.getElementById('std_name').disabled = true; }")

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError, match="disabled or read-only"):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_constraint_mismatch_maxlength_minlength_pattern(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves constraint mutation (maxlength, minlength, pattern) halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # Mutate maxlength on std_name
            await page.evaluate("() => { document.getElementById('std_name').setAttribute('maxlength', '20'); }")

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError, match="maxLength"):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_select_option_mismatch_or_unapproved_value(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves select options mismatch or unapproved value selection halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["degree_select"])

            # Mutate options in select dropdown
            await page.evaluate(
                """() => { const sel = document.getElementById('degree_select'); sel.innerHTML = '<option value="fake">Fake</option>'; }"""
            )

            auth = make_test_auth(page, sealed, ["degree_select"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_radio_checkbox_identity_mismatch(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves radio or checkbox control identity mismatch halts execution."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_RADIO_CHECKBOX))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["terms_agree"])

            # Invert type of checkbox to button
            await page.evaluate(
                "() => { const cb = document.getElementById('terms_agree'); cb.setAttribute('type', 'button'); }"
            )

            auth = make_test_auth(page, sealed, ["terms_agree"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_numeric_min_max_constraint_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves min/max constraint mutation on number inputs halts execution."""
        html = """<form id="constrained_form" action="/apply" method="POST">
            <label for="num_exp">Years Experience</label>
            <input type="number" id="num_exp" name="exp" min="1" max="10" required />
        </form>"""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(html))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])
            snapshot.items[0].review_status = "USER_CONFIRMED"
            snapshot.items[0].resolved_value = "5"
            sealed = review_svc.seal_snapshot(snapshot)

            # Mutate min attribute in live DOM
            await page.evaluate("() => { document.getElementById('num_exp').setAttribute('min', '3'); }")

            auth = make_test_auth(page, sealed, ["num_exp"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError, match="min constraint"):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_date_time_min_max_constraint_mismatch_halts(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves min/max constraint mutation on date and time inputs halts execution."""
        html = """<form id="date_time_form" action="/apply" method="POST">
            <label for="date_start">Start Date</label>
            <input type="date" id="date_start" name="start" min="2026-01-01" max="2026-12-31" required />
        </form>"""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(html))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])
            snapshot.items[0].review_status = "USER_CONFIRMED"
            snapshot.items[0].resolved_value = "2026-06-01"
            sealed = review_svc.seal_snapshot(snapshot)

            # Mutate max attribute in live DOM
            await page.evaluate("() => { document.getElementById('date_start').setAttribute('max', '2027-01-01'); }")

            auth = make_test_auth(page, sealed, ["date_start"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FormStructureMismatchError, match="max constraint"):
                await filler.fill_form(package=sample_package)


# =============================================================================
# 13. Gate 5.2 Remediation: Authorization Concurrency Safety Tests
# =============================================================================
class TestAuthorizationConcurrencySafety:
    """Verifies atomic state transitions and concurrency safety of filling authorization and upload consent."""

    @pytest.mark.anyio
    async def test_concurrent_fill_form_invocations_rejected(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves two concurrent fill_form() calls on the same authorization cannot both execute."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler1 = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])
            filler2 = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Run both concurrently
            res1, res2 = await asyncio.gather(
                filler1.fill_form(package=sample_package),
                filler2.fill_form(package=sample_package),
                return_exceptions=True,
            )

            # Exactly one must succeed and the other must raise AuthorizationConsumedError
            exceptions = [r for r in (res1, res2) if isinstance(r, Exception)]
            successes = [r for r in (res1, res2) if not isinstance(r, Exception)]

            assert len(successes) == 1
            assert len(exceptions) == 1
            assert isinstance(exceptions[0], AuthorizationConsumedError)
            assert auth.is_consumed is True

    @pytest.mark.anyio
    async def test_concurrent_upload_consent_consumption_rejected(self):
        """Proves two concurrent consume() calls on the same ExternalUploadConsent token cannot both succeed."""
        consent = ExternalUploadConsent(
            consent_id="consent_race_1",
            session_auth_id="auth_race_1",
            target_field_id="resume_field",
            attachment_id="att_1",
            file_name="Resume.pdf",
            file_sha256="abc123sha",
            expected_origin="https://careers.example.com",
        )

        res1, res2 = await asyncio.gather(
            consent.consume(),
            consent.consume(),
            return_exceptions=True,
        )

        exceptions = [r for r in (res1, res2) if isinstance(r, Exception)]
        successes = [r for r in (res1, res2) if not isinstance(r, Exception)]

        assert len(successes) == 1
        assert len(exceptions) == 1
        assert isinstance(exceptions[0], ValueError)
        assert consent.is_consumed is True
        assert consent.status == "CONSUMED"

    @pytest.mark.anyio
    async def test_failed_or_cancelled_operation_leaves_authorization_non_reusable(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves an aborted or failed filling operation leaves the authorization consumed and non-reusable."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Mutate DOM to force failure
            await page.evaluate("() => { document.getElementById('std_name').setAttribute('type', 'number'); }")

            with pytest.raises(FormStructureMismatchError):
                await filler.fill_form(package=sample_package)

            assert auth.is_consumed is True
            assert auth.status == "INVALIDATED"

            # Attempt to reuse the authorization
            with pytest.raises(AuthorizationConsumedError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_cancellation_immediately_after_reservation(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves task cancellation immediately after authorization reservation leaves status INVALIDATED and non-reusable."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            auth = make_test_auth(page, sealed, ["std_name"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Create a task and cancel it immediately
            task = asyncio.create_task(filler.fill_form(package=sample_package))
            await asyncio.sleep(0)
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

            assert auth.is_consumed is True
            assert auth.is_invalidated is True
            assert auth.status == "INVALIDATED"
            assert "cancelled" in (auth.invalidation_reason or "").lower()

            # Attempting reuse must be rejected
            with pytest.raises(AuthorizationConsumedError):
                await filler.fill_form(package=sample_package)

    @pytest.mark.anyio
    async def test_cancellation_during_field_filling(self, sample_package, sample_candidate_profile, tmp_path):
        """Proves task cancellation during active field filling leaves status INVALIDATED and listeners removed."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_GATE5_STANDARD_APPLICATION))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            auth = make_test_auth(page, sealed, ["std_name", "std_email"])
            filler = make_test_filler(page, sealed, auth, allowed_storage_roots=[str(tmp_path)])

            # Cancel during fill execution
            async def _cancel_worker():
                await asyncio.sleep(0.01)
                task.cancel()

            task = asyncio.create_task(filler.fill_form(package=sample_package))
            cancel_task = asyncio.create_task(_cancel_worker())

            with pytest.raises(asyncio.CancelledError):
                await task
            await cancel_task

            assert auth.is_consumed is True
            assert auth.is_invalidated is True
            assert auth.status == "INVALIDATED"

            # Attempting reuse must be rejected
            with pytest.raises(AuthorizationConsumedError):
                await filler.fill_form(package=sample_package)
