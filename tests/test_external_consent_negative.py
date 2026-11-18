"""Tests for Gate 6.2: External Data-Entry Consent Negative Requirements.

Proves:
1. External-origin data entry without consent raises ExternalConsentRequiredError.
2. External-origin data entry with expired, consumed, or invalidated consent is rejected.
3. Consent is cryptographically/ephemerally bound to session, page, origin, and authorization.
4. Failures occur before any field value is populated in the live DOM.
5. External file upload consent bindings (session_auth_id, target_field_id, origin, hash) are strictly enforced.
"""

from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import pytest
import uuid

from amane.applications.models import ApplicationPackageManifest, PackageAttachmentRef
from amane.browser.filler import (
    AuthorizationConsumedError,
    AuthorizationExpiredError,
    ExternalConsentRequiredError,
    FillingSecurityError,
    FormFiller,
    NavigationHaltError,
)
from amane.browser.filling_models import (
    ExternalUploadConsent,
    FillingSessionAuthorization,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.review import FormReviewSnapshot, SnapshotAttachmentRef
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from tests.fixtures.browser_fixtures import (
    FIXTURE_GATE5_IMMEDIATE_UPLOAD,
    FIXTURE_GATE5_STANDARD_APPLICATION,
)


@pytest.fixture
def sample_package(tmp_path: Path) -> ApplicationPackageManifest:
    cv_file = tmp_path / "Jane_Doe_CV.pdf"
    cv_bytes = b"%PDF-1.4 test candidate resume document"
    cv_file.write_bytes(cv_bytes)
    cv_sha = hashlib.sha256(cv_bytes).hexdigest()

    return ApplicationPackageManifest(
        package_id="pkg_ext_consent_test",
        job_id="job_ext_101",
        job_title="Full Stack Engineer",
        employer_name="External Global Tech",
        job_content_hash="job_hash_ext",
        master_cv_id="master_cv_ext",
        master_cv_version=1,
        master_cv_content_hash="master_cv_hash",
        tailored_cv_id="tailored_cv_ext",
        tailored_version_number=1,
        candidate_name="Jane Doe",
        candidate_email="jane.doe@example.com",
        candidate_phone="+1-555-0199",
        manifest_hash="man_hash_ext",
        attachments=[
            PackageAttachmentRef(
                attachment_id="att_cv_ext",
                attachment_type="TAILORED_CV_PDF",
                file_name="Jane_Doe_CV.pdf",
                storage_path=str(cv_file),
                file_sha256=cv_sha,
                file_size_bytes=len(cv_bytes),
            )
        ],
        questions=[],
    )


@pytest.fixture
def sample_candidate_profile() -> CandidateProfile:
    prof = CandidateProfile(cv_id="master_cv_ext")
    prov = FieldProvenance(source_cv_id="master_cv_ext", confidence=1.0, user_verified=True)
    prof.name = ProfileField(value="Jane Doe", provenance=prov)
    prof.email = ProfileField(value="jane.doe@example.com", provenance=prov)
    prof.phone = ProfileField(value="+1-555-0199", provenance=prov)
    return prof


def setup_sealed_snapshot(
    review_svc: FormReviewService, form: Any, confirmed_field_ids: list[str]
) -> FormReviewSnapshot:
    snapshot = review_svc.create_initial_review_snapshot(form)
    for it in snapshot.items:
        if it.field_id in confirmed_field_ids:
            review_svc.confirm_field(snapshot, it.field_id)
        elif not it.is_sensitive:
            review_svc.reject_field(snapshot, it.field_id, "Excluded for test")
    return review_svc.seal_snapshot(snapshot)


class TestExternalDataEntryConsentNegative:
    """Rigorous negative tests verifying external consent enforcement and failure isolation."""

    @pytest.mark.anyio
    async def test_external_origin_without_consent_raises_and_leaves_dom_untouched(
        self, sample_package, sample_candidate_profile, tmp_path
    ):
        """Proves data entry on external origin without explicit consent raises and touches NO DOM inputs."""
        async with ContainedBrowserSession() as page:
            ext_url = "https://careers.example.com/apply"
            await page.route(
                ext_url,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html",
                    body=FIXTURE_GATE5_STANDARD_APPLICATION,
                ),
            )
            await page.goto(ext_url)

            origin, is_ext = classify_origin(page.url)
            assert is_ext is True
            assert origin == "https://careers.example.com"

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            # Authorization explicitly lacking external_data_entry_consented
            auth = FillingSessionAuthorization(
                auth_id="auth_ext_unconsented",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=True,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=False,  # NOT CONSENTED
            )

            filler = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth,
                allowed_storage_roots=[str(tmp_path)],
            )

            with pytest.raises(ExternalConsentRequiredError, match="External data-entry consent has not been granted"):
                await filler.fill_form(package=sample_package)

            # Strict assertion: Failure occurred BEFORE any field was populated
            name_val = await page.input_value("#std_name")
            email_val = await page.input_value("#std_email")
            assert name_val == "", f"DOM field #std_name was populated unexpectedly: '{name_val}'"
            assert email_val == "", f"DOM field #std_email was populated unexpectedly: '{email_val}'"

    @pytest.mark.anyio
    async def test_external_origin_with_expired_consent_rejected(
        self, sample_package, sample_candidate_profile, tmp_path
    ):
        """Proves external origin filling with expired authorization is rejected before DOM mutation."""
        async with ContainedBrowserSession() as page:
            ext_url = "https://careers.example.com/apply"
            await page.route(
                ext_url,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html",
                    body=FIXTURE_GATE5_STANDARD_APPLICATION,
                ),
            )
            await page.goto(ext_url)

            origin, is_ext = classify_origin(page.url)
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            # Expired 5 minutes ago
            past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
            auth = FillingSessionAuthorization(
                auth_id="auth_ext_expired",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=True,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=past_iso,
                external_data_entry_consented=True,
            )

            filler = FormFiller(page=page, snapshot=sealed, auth=auth, allowed_storage_roots=[str(tmp_path)])

            with pytest.raises(AuthorizationExpiredError, match="expired"):
                await filler.fill_form(package=sample_package)

            # Check DOM untouched
            assert await page.input_value("#std_name") == ""
            assert await page.input_value("#std_email") == ""

    @pytest.mark.anyio
    async def test_external_origin_with_consumed_or_invalidated_consent_rejected(
        self, sample_package, sample_candidate_profile, tmp_path
    ):
        """Proves consumed or invalidated authorization cannot be used for external data entry."""
        async with ContainedBrowserSession() as page:
            ext_url = "https://careers.example.com/apply"
            await page.route(
                ext_url,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html",
                    body=FIXTURE_GATE5_STANDARD_APPLICATION,
                ),
            )
            await page.goto(ext_url)

            origin, is_ext = classify_origin(page.url)
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name", "std_email"])

            # 1. Consumed authorization
            auth_consumed = FillingSessionAuthorization(
                auth_id="auth_ext_consumed",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=True,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=True,
            )
            await auth_consumed.consume()

            filler1 = FormFiller(page=page, snapshot=sealed, auth=auth_consumed, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(AuthorizationConsumedError):
                await filler1.fill_form(package=sample_package)

            # 2. Invalidated authorization
            auth_invalidated = FillingSessionAuthorization(
                auth_id="auth_ext_invalidated",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id=get_target_page_id(page),
                expected_origin=origin,
                is_external_origin=True,
                permitted_field_ids=["std_name", "std_email"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=True,
            )
            await auth_invalidated.invalidate("Security halt triggered")

            filler2 = FormFiller(page=page, snapshot=sealed, auth=auth_invalidated, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(AuthorizationConsumedError):
                await filler2.fill_form(package=sample_package)

            # DOM must remain untouched
            assert await page.input_value("#std_name") == ""
            assert await page.input_value("#std_email") == ""

    @pytest.mark.anyio
    async def test_external_origin_page_identity_and_origin_binding_mismatch(
        self, sample_package, sample_candidate_profile, tmp_path
    ):
        """Proves filling fails if target_page_id or expected_origin does not match live browser session."""
        async with ContainedBrowserSession() as page:
            ext_url = "https://careers.example.com/apply"
            await page.route(
                ext_url,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html",
                    body=FIXTURE_GATE5_STANDARD_APPLICATION,
                ),
            )
            await page.goto(ext_url)

            origin, is_ext = classify_origin(page.url)
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = setup_sealed_snapshot(review_svc, forms[0], ["std_name"])

            # 1. Target page ID mismatch
            auth_page_mismatch = FillingSessionAuthorization(
                auth_id="auth_ext_page_mismatch",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id="spoofed_page_guid_9999",  # WRONG PAGE ID
                expected_origin=origin,
                is_external_origin=True,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=True,
            )
            filler1 = FormFiller(page=page, snapshot=sealed, auth=auth_page_mismatch, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(FillingSecurityError, match="Target page identity mismatch"):
                await filler1.fill_form(package=sample_package)

            # 2. Origin mismatch
            auth_origin_mismatch = FillingSessionAuthorization(
                auth_id="auth_ext_origin_mismatch",
                snapshot_id=sealed.snapshot_id,
                form_values_hash=sealed.form_values_hash,
                package_id=sealed.package_id,
                package_version=sealed.package_version,
                package_manifest_hash=sealed.package_manifest_hash,
                form_structure_hash=sealed.form_structure_hash,
                browser_session_id="sess_ext_test",
                target_page_id=get_target_page_id(page),
                expected_origin="https://spoofed.attacker.com",  # WRONG ORIGIN
                is_external_origin=True,
                permitted_field_ids=["std_name"],
                permitted_attachment_hashes={},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=True,
            )
            filler2 = FormFiller(page=page, snapshot=sealed, auth=auth_origin_mismatch, allowed_storage_roots=[str(tmp_path)])
            with pytest.raises(NavigationHaltError, match="Origin mismatch"):
                await filler2.fill_form(package=sample_package)

            assert await page.input_value("#std_name") == ""

    @pytest.mark.anyio
    async def test_external_upload_consent_strict_binding_enforcement(
        self, sample_package, sample_candidate_profile, tmp_path
    ):
        """Proves external file upload requires valid, unconsumed consent bound to session, field, origin, and hash."""
        async with ContainedBrowserSession() as page:
            ext_url = "https://careers.example.com/upload-form"
            await page.route(
                ext_url,
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/html",
                    body=FIXTURE_GATE5_IMMEDIATE_UPLOAD,
                ),
            )
            await page.goto(ext_url)

            origin, _ = classify_origin(page.url)
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            sealed = review_svc.create_initial_review_snapshot(forms[0])

            # Confirm file upload field
            for it in sealed.items:
                if it.input_type == "file":
                    it.review_status = "USER_CONFIRMED"
                    it.resolved_value = sample_package.attachments[0].storage_path
                    it.attachment_id = sample_package.attachments[0].attachment_id
                    it.attachment_sha256 = sample_package.attachments[0].file_sha256
                    sealed.attachments.append(
                        SnapshotAttachmentRef(
                            attachment_id=it.attachment_id,
                            attachment_type="TAILORED_CV_PDF",
                            file_name="Jane_Doe_CV.pdf",
                            storage_path=it.resolved_value,
                            file_sha256=it.attachment_sha256,
                            file_size_bytes=sample_package.attachments[0].file_size_bytes,
                        )
                    )
                else:
                    it.review_status = "REJECTED"
                    it.user_rejection_reason = "Excluded"

            sealed = review_svc.seal_snapshot(sealed)

            file_field_id = next(it.field_id for it in sealed.items if it.input_type == "file")

            def make_upload_auth(auth_id: str) -> FillingSessionAuthorization:
                return FillingSessionAuthorization(
                    auth_id=auth_id,
                    snapshot_id=sealed.snapshot_id,
                    form_values_hash=sealed.form_values_hash,
                    package_id=sealed.package_id,
                    package_version=sealed.package_version,
                    package_manifest_hash=sealed.package_manifest_hash,
                    form_structure_hash=sealed.form_structure_hash,
                    browser_session_id=f"sess_{auth_id}",
                    target_page_id=get_target_page_id(page),
                    expected_origin=origin,
                    is_external_origin=True,
                    permitted_field_ids=[file_field_id],
                    permitted_attachment_hashes={
                        sample_package.attachments[0].attachment_id: sample_package.attachments[0].file_sha256
                    },
                    expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                    external_data_entry_consented=True,
                )

            # 1. No consent provided -> field fails with CONSENT_REQUIRED
            auth1 = make_upload_auth("auth_upload_1")
            filler_no_consent = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth1,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[],
            )
            log1 = await filler_no_consent.fill_form(package=sample_package)
            assert log1.failed_fields_count == 1
            assert log1.field_results[0].status == "CONSENT_REQUIRED"

            # 2. Consent session_auth_id mismatch
            auth2 = make_upload_auth("auth_upload_2")
            mismatched_session_consent = ExternalUploadConsent(
                consent_id="c_wrong_sess",
                session_auth_id="different_auth_id_999",  # WRONG
                target_field_id=file_field_id,
                attachment_id=sample_package.attachments[0].attachment_id,
                file_name="Jane_Doe_CV.pdf",
                file_sha256=sample_package.attachments[0].file_sha256,
                expected_origin=origin,
            )
            filler_sess_mismatch = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth2,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[mismatched_session_consent],
            )
            with pytest.raises(ExternalConsentRequiredError, match="Consent session authorization ID mismatch"):
                await filler_sess_mismatch.fill_form(package=sample_package)

            # 3. Consent target_field_id mismatch
            auth3 = make_upload_auth("auth_upload_3")
            mismatched_field_consent = ExternalUploadConsent(
                consent_id="c_wrong_field",
                session_auth_id=auth3.auth_id,
                target_field_id="other_field",  # WRONG
                attachment_id=sample_package.attachments[0].attachment_id,
                file_name="Jane_Doe_CV.pdf",
                file_sha256=sample_package.attachments[0].file_sha256,
                expected_origin=origin,
            )
            filler_field_mismatch = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth3,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[mismatched_field_consent],
            )
            log3 = await filler_field_mismatch.fill_form(package=sample_package)
            assert log3.failed_fields_count == 1
            assert log3.field_results[0].status == "CONSENT_REQUIRED"

            # 4. Consent expected_origin mismatch
            auth4 = make_upload_auth("auth_upload_4")
            mismatched_origin_consent = ExternalUploadConsent(
                consent_id="c_wrong_orig",
                session_auth_id=auth4.auth_id,
                target_field_id=file_field_id,
                attachment_id=sample_package.attachments[0].attachment_id,
                file_name="Jane_Doe_CV.pdf",
                file_sha256=sample_package.attachments[0].file_sha256,
                expected_origin="https://other.domain.com",  # WRONG
            )
            filler_orig_mismatch = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth4,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[mismatched_origin_consent],
            )
            with pytest.raises(ExternalConsentRequiredError, match="Consent expected origin mismatch"):
                await filler_orig_mismatch.fill_form(package=sample_package)

            # 5. Consent hash mismatch
            auth5 = make_upload_auth("auth_upload_5")
            mismatched_hash_consent = ExternalUploadConsent(
                consent_id="c_wrong_hash",
                session_auth_id=auth5.auth_id,
                target_field_id=file_field_id,
                attachment_id=sample_package.attachments[0].attachment_id,
                file_name="Jane_Doe_CV.pdf",
                file_sha256="deadbeef" * 8,  # WRONG
                expected_origin=origin,
            )
            filler_hash_mismatch = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth5,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[mismatched_hash_consent],
            )
            with pytest.raises(ExternalConsentRequiredError, match="Consent file hash mismatch"):
                await filler_hash_mismatch.fill_form(package=sample_package)

            # 6. Valid consent succeeds and is atomically consumed
            auth6 = make_upload_auth("auth_upload_6")
            valid_consent = ExternalUploadConsent(
                consent_id="c_valid",
                session_auth_id=auth6.auth_id,
                target_field_id=file_field_id,
                attachment_id=sample_package.attachments[0].attachment_id,
                file_name="Jane_Doe_CV.pdf",
                file_sha256=sample_package.attachments[0].file_sha256,
                expected_origin=origin,
            )
            filler_valid = FormFiller(
                page=page,
                snapshot=sealed,
                auth=auth6,
                allowed_storage_roots=[str(tmp_path)],
                external_upload_consents=[valid_consent],
            )
            log_valid = await filler_valid.fill_form(package=sample_package)
            assert log_valid.successful_fields_count == 1
            assert valid_consent.is_consumed is True
            assert valid_consent.status == "CONSUMED"
