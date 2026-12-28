"""Tests for Gate 4 & Gate 4.1: Form Mapping Preview, Supervised Review CLI, and DPAPI Snapshot Sealing.

Covers acceptance criteria & Gate 4.1 requirements:
- G4-01: Form inspection produces structured field proposals with confidence, evidence, and provenance.
- G4-02: Values resolved strictly from approved application-package or candidate-vault sources; unknown remains unknown.
- G4-03: Sensitive fields (passwords, SSNs, payment inputs) flagged and excluded from auto-fill.
- G4-04: Ambiguous and competing mappings flagged for user review.
- G4-05: User can confirm, override (with package field or explicit value), or reject any proposed mapping.
- G4-06: Explicit user inputs tracked with distinct provenance ('user_explicit_input', is_user_provided=True).
- G4-07: Final review snapshot contains canonical form_values_hash over approved values.
- G4-08: Any change to a resolved value after sealing invalidates the hash / integrity verification fails.
- G4-09: Snapshot validation fails if required fields remain unmapped or unresolved.
- G4-10: CLI or interactive review interface correctly displays field table, provenance, warnings, and preview.
- G4-11: Zero form filling, DOM modification, or network submission occurs during this checkpoint.
- G4-12: Complete test suite covering resolution, review workflow, overrides, hashing, validation, and CLI commands.

Gate 4.1 Integrity & Privacy Hardening:
- 1. Editing snapshot and recomputing public SHA-256 hash fails DPAPI seal verification.
- 2. Editing values after sealing raises ValueError and invalidates seal.
- 3. Replacing application package fails freshness check.
- 4. Changing package version fails freshness check.
- 5. Replacing an attachment while retaining filename fails freshness check (SHA mismatch).
- 6. Changing attachment path / missing file fails freshness check.
- 7. Changing form structure invalidates review freshness.
- 8. Attempting to approve sensitive fields is blocked.
- 9. Required fields left AUTO_MATCHED fail validation (AUTO_MATCHED is not approval).
- 10. Optional fields policy: must be resolved or explicitly marked UNMATCHED/REJECTED.
- 11. Snapshot deserialization and cryptographic re-verification.
- 12. Snapshot copied to different form or package fails seal verification.
- 13. CLI manual answer privacy avoids command-line arg leakage.
- 14. Sensitive values are never logged or exposed in exceptions.
- 15. Repeated sealing raises ValueError.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import MagicMock
import urllib.parse
from typing import Any
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.applications.models import ApplicationPackageManifest, PackageAttachmentRef, PackageQuestionAnswer
from amane.browser.cli_commands import format_review_table, handle_form_command
from amane.browser.inspector import FormInspector
from amane.browser.models import InspectedField, InspectedForm
from amane.browser.review import (
    FormFieldReviewItem,
    FormReviewSnapshot,
    SnapshotAttachmentRef,
    generate_seal_token,
    verify_seal_token,
    migrate_legacy_snapshot,
)
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from tests.fixtures.browser_fixtures import (
    FIXTURE_AMBIGUOUS_REPEATED_FIELDS,
    FIXTURE_COMPREHENSIVE_APPLICATION_FORM,
)


def html_to_data_url(html_content: str) -> str:
    """Encodes static HTML as a safe local data: URL."""
    return "data:text/html;charset=utf-8," + urllib.parse.quote(html_content)


@pytest.fixture
def sample_package(tmp_path: Path) -> ApplicationPackageManifest:
    cv_file = tmp_path / "Jane_Doe_CV.pdf"
    cv_bytes = b"%PDF-1.4 test cv document content"
    cv_file.write_bytes(cv_bytes)
    cv_sha = hashlib.sha256(cv_bytes).hexdigest()

    cl_file = tmp_path / "Jane_Doe_CoverLetter.pdf"
    cl_bytes = b"%PDF-1.4 test cover letter content"
    cl_file.write_bytes(cl_bytes)
    cl_sha = hashlib.sha256(cl_bytes).hexdigest()

    return ApplicationPackageManifest(
        package_id="pkg_test_gate4",
        job_id="job_eng_99",
        job_title="Senior Systems Engineer",
        employer_name="Acme Corp",
        job_content_hash="job_hash_123",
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
            ),
            PackageAttachmentRef(
                attachment_id="att_cl_1",
                attachment_type="COVER_LETTER_PDF",
                file_name="Jane_Doe_CoverLetter.pdf",
                storage_path=str(cl_file),
                file_sha256=cl_sha,
                file_size_bytes=len(cl_bytes),
            ),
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
    prof.degree = ProfileField(value="Bachelor of Technology", provenance=prov)
    prof.graduation_year = ProfileField(value=2021, provenance=prov)
    prof.education = ProfileField(
        value=[{"institution": "State University of Technology", "degree": "B.Tech", "year": 2021}],
        provenance=prov,
    )
    return prof


# =============================================================================
# 1. G4-01 & G4-02: Structured Field Proposals & Grounded Resolution
# =============================================================================
class TestFieldResolutionAndProvenance:
    """Verifies that field proposals are resolved strictly from approved materials without hallucinations."""

    @pytest.mark.anyio
    async def test_resolved_proposals_provenance_and_confidence(self, sample_package, sample_candidate_profile):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            assert len(forms) == 1

            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            items_by_id = {item.field_id: item for item in snapshot.items}

            # 1. Name auto-matched with exact provenance
            name_item = items_by_id["full_name"]
            assert name_item.resolved_value == "Jane Doe"
            assert name_item.source_provenance == "approved_package.candidate_name"
            assert name_item.review_status == "AUTO_MATCHED"
            assert name_item.confidence == "EXACT"

            # 2. Email auto-matched
            email_item = items_by_id["email_addr"]
            assert email_item.resolved_value == "jane.doe@example.com"
            assert email_item.source_provenance == "approved_package.candidate_email"
            assert email_item.review_status == "AUTO_MATCHED"

            # 3. CV attachment path and SHA
            cv_item = items_by_id["resume_file"]
            assert "Jane_Doe_CV.pdf" in cv_item.resolved_value
            assert cv_item.attachment_sha256 is not None
            assert "approved_package.attachment" in cv_item.source_provenance

            # 4. Unknown/unmatched fields remain unknown (Zero Hallucination)
            univ_item = items_by_id["university_name"]
            assert univ_item.proposed_package_field == "education.institution"
            assert univ_item.resolved_value == "State University of Technology"
            assert "candidate_profile.education" in univ_item.source_provenance

    def test_unmatched_values_remain_unknown(self, sample_package):
        fake_form = InspectedForm(
            form_id="unknown_fields_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="favorite_pet",
                    name="pet_name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#favorite_pet",
                    label="What is your favorite pet's name?",
                    is_required=False,
                ),
            ],
        )

        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(fake_form)

        item = snapshot.items[0]
        assert item.resolved_value is None
        assert item.source_provenance is None
        assert item.review_status == "UNMATCHED"
        assert item.confidence == "UNMATCHED"


# =============================================================================
# 2. G4-03: Sensitive Fields Flagging and Exclusion
# =============================================================================
class TestSensitiveFieldExclusion:
    """Verifies that passwords, SSNs, and sensitive payment controls are strictly excluded from auto-fill."""

    @pytest.mark.anyio
    async def test_sensitive_passwords_and_pins_excluded(self, sample_package, sample_candidate_profile):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            items_by_id = {item.field_id: item for item in snapshot.items}

            pwd_item = items_by_id["user_password"]
            assert pwd_item.is_sensitive is True
            assert pwd_item.resolved_value is None
            assert pwd_item.proposed_package_field is None
            assert pwd_item.review_status == "UNMATCHED"

            pin_item = items_by_id["account_pin"]
            assert pin_item.is_sensitive is True
            assert pin_item.resolved_value is None

            with pytest.raises(ValueError, match="Cannot confirm sensitive field"):
                review_svc.confirm_field(snapshot, "user_password")

            with pytest.raises(ValueError, match="Cannot enter values for sensitive field"):
                review_svc.set_explicit_user_value(snapshot, "account_pin", "1234")


# =============================================================================
# 3. G4-04: Ambiguous Mappings Flagging
# =============================================================================
class TestAmbiguousMappings:
    """Verifies that competing or ambiguous form fields are flagged with warnings and require user review."""

    @pytest.mark.anyio
    async def test_competing_phone_fields_flagged(self, sample_package, sample_candidate_profile):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_AMBIGUOUS_REPEATED_FIELDS)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            items_by_id = {item.field_id: item for item in snapshot.items}

            m_phone = items_by_id["phone_mobile"]
            h_phone = items_by_id["phone_home"]

            assert m_phone.confidence == "AMBIGUOUS"
            assert h_phone.confidence == "AMBIGUOUS"
            assert m_phone.review_status == "NEEDS_REVIEW"
            assert h_phone.review_status == "NEEDS_REVIEW"
            assert any("compete" in w for w in m_phone.ambiguity_warnings)


# =============================================================================
# 4. G4-05 & G4-06: User Confirm, Correct, Set-Value, Reject Operations
# =============================================================================
class TestSupervisedReviewOperations:
    """Verifies interactive supervision actions and distinct user-provided provenance."""

    def test_user_confirm_flow(self, sample_package):
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f_name",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f_name",
                    label="Candidate Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        assert snapshot.items[0].review_status == "AUTO_MATCHED"
        initial_hash = snapshot.form_values_hash

        updated = review_svc.confirm_field(snapshot, "f_name")
        assert updated.items[0].review_status == "USER_CONFIRMED"
        assert updated.form_values_hash != initial_hash

    def test_user_confirm_all_flow(self, sample_package):
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Full Name",
                    is_required=True,
                ),
                InspectedField(
                    field_id="f2",
                    name="email",
                    element_tag="input",
                    input_type="email",
                    dom_selector="#f2",
                    label="Email",
                    is_required=True,
                ),
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        assert snapshot.items[0].review_status == "AUTO_MATCHED"
        assert snapshot.items[1].review_status == "AUTO_MATCHED"

        updated = review_svc.confirm_all_fields(snapshot)
        assert updated.items[0].review_status == "USER_CONFIRMED"
        assert updated.items[1].review_status == "USER_CONFIRMED"

    def test_user_explicit_input_tracks_distinct_provenance(self, sample_package):
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="custom_q",
                    name="why_us",
                    element_tag="textarea",
                    input_type="textarea",
                    dom_selector="#custom_q",
                    label="Why us?",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        custom_text = "Passionate about local-first privacy."
        updated = review_svc.set_explicit_user_value(snapshot, "custom_q", custom_text)

        item = updated.items[0]
        assert item.resolved_value == custom_text
        assert item.source_provenance == "user_explicit_input"
        assert item.is_user_provided is True
        assert item.review_status == "USER_CONFIRMED"


# =============================================================================
# 5. Gate 4.1 Hardened Integrity, DPAPI Sealing, and Freshness Tests
# =============================================================================
class TestHardenedIntegrityAndPrivacy:
    """Verifies all 15 audit scenarios required by Gate 4.1."""

    def test_1_tamper_snapshot_and_recompute_public_sha_fails_dpapi_seal(self, sample_package):
        """Scenario 1: Editing snapshot and recomputing public SHA fails DPAPI seal verification."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="email_field",
                    name="email",
                    element_tag="input",
                    input_type="email",
                    dom_selector="#email_field",
                    label="Email Address",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "email_field")

        sealed = review_svc.seal_snapshot(snapshot)
        assert sealed.is_sealed is True
        assert review_svc.verify_snapshot_seal(sealed)["is_verified"] is True

        # Malicious modification: attacker alters resolved_value and recalculates public SHA-256
        sealed.items[0].resolved_value = "attacker@example.invalid"
        sealed.form_values_hash = sealed.compute_canonical_hash()

        # Public SHA matches, but cryptographic DPAPI seal verification catches the tampering!
        assert sealed.verify_integrity() is True  # Public SHA was recomputed
        seal_check = review_svc.verify_snapshot_seal(sealed)
        assert seal_check["is_verified"] is False
        assert "seal verification failed" in seal_check["reason"].lower()

    def test_2_editing_values_after_sealing_raises_value_error(self, sample_package):
        """Scenario 2: Editing values after sealing raises ValueError."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="name_field",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#name_field",
                    label="Full Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "name_field")
        sealed = review_svc.seal_snapshot(snapshot)

        with pytest.raises(ValueError, match="Cannot modify sealed snapshot"):
            review_svc.confirm_field(sealed, "name_field")

        with pytest.raises(ValueError, match="Cannot modify sealed snapshot"):
            review_svc.correct_field_mapping(sealed, "name_field", "candidate_name.first")

        with pytest.raises(ValueError, match="Cannot modify sealed snapshot"):
            review_svc.set_explicit_user_value(sealed, "name_field", "Jane Smith")

        with pytest.raises(ValueError, match="Cannot modify sealed snapshot"):
            review_svc.reject_field(sealed, "name_field")

    def test_3_freshness_fails_when_application_package_replaced(self, sample_package):
        """Scenario 3: Replacing application package fails freshness check."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        mock_pkg_svc = MagicMock()
        mock_pkg_svc.get_package.return_value = None  # Package replaced or deleted

        freshness = review_svc.verify_snapshot_freshness(snapshot, package_service=mock_pkg_svc)
        assert freshness["is_fresh"] is False
        assert any("not found" in r for r in freshness["reasons"])

    def test_4_freshness_fails_when_package_version_changed(self, sample_package):
        """Scenario 4: Changing package version fails freshness check."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        mock_pkg_svc = MagicMock()
        mock_record = MagicMock()
        mock_record.package_version = 2  # Snapshot was built on version 1
        mock_record.manifest = sample_package
        mock_pkg_svc.get_package.return_value = mock_record

        freshness = review_svc.verify_snapshot_freshness(snapshot, package_service=mock_pkg_svc)
        assert freshness["is_fresh"] is False
        assert any("version mismatch" in r for r in freshness["reasons"])

    def test_5_freshness_fails_when_attachment_content_changed_same_filename(self, tmp_path, sample_package):
        """Scenario 5: Replacing attachment while retaining filename fails freshness check."""
        cv_path = sample_package.attachments[0].storage_path
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="cv_upload",
                    name="cv",
                    element_tag="input",
                    input_type="file",
                    dom_selector="#cv_upload",
                    label="Resume",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        # Mutate the attachment on disk
        with open(cv_path, "wb") as f:
            f.write(b"Maliciously altered CV content")

        freshness = review_svc.verify_snapshot_freshness(snapshot)
        assert freshness["is_fresh"] is False
        assert any("content hash mismatch" in r for r in freshness["reasons"])

    def test_6_freshness_fails_when_attachment_path_missing(self, sample_package):
        """Scenario 6: Missing attachment file fails freshness check."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="cv_upload",
                    name="cv",
                    element_tag="input",
                    input_type="file",
                    dom_selector="#cv_upload",
                    label="Resume",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        # Remove the file
        cv_path = sample_package.attachments[0].storage_path
        if os.path.exists(cv_path):
            os.remove(cv_path)

        freshness = review_svc.verify_snapshot_freshness(snapshot)
        assert freshness["is_fresh"] is False
        assert any("missing on disk" in r for r in freshness["reasons"])

    def test_7_freshness_fails_when_form_structure_changed(self, sample_package):
        """Scenario 7: Changing form structure invalidates freshness."""
        original_form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(original_form)

        # Mutated form on the web page: new mandatory field added
        changed_form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                ),
                InspectedField(
                    field_id="f_new",
                    name="new_input",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f_new",
                    label="New Compulsory Field",
                    is_required=True,
                ),
            ],
        )

        freshness = review_svc.verify_snapshot_freshness(snapshot, current_form=changed_form)
        assert freshness["is_fresh"] is False
        assert any("Target form structure changed" in r for r in freshness["reasons"])

    def test_8_attempting_to_approve_sensitive_field_blocked(self, sample_package):
        """Scenario 8: Sensitive fields cannot become eligible through confirmation or value-setting."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="pwd",
                    name="password",
                    element_tag="input",
                    input_type="password",
                    dom_selector="#pwd",
                    label="Password",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        with pytest.raises(ValueError, match="Cannot confirm sensitive field"):
            review_svc.confirm_field(snapshot, "pwd")

        with pytest.raises(ValueError, match="Cannot enter values for sensitive field"):
            review_svc.set_explicit_user_value(snapshot, "pwd", "Secret123!")

        # Forcing USER_CONFIRMED status directly triggers sensitive violation in validation
        snapshot.items[0].review_status = "USER_CONFIRMED"
        val = review_svc.validate_snapshot(snapshot)
        assert val["is_valid"] is False
        assert len(val["sensitive_violations"]) > 0

    def test_9_required_fields_left_auto_matched_fails_validation(self, sample_package):
        """Scenario 9: High-confidence AUTO_MATCHED mapping does NOT count as approval for required fields."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="req_name",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#req_name",
                    label="Full Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        # req_name is AUTO_MATCHED, not USER_CONFIRMED
        assert snapshot.items[0].review_status == "AUTO_MATCHED"
        val = review_svc.validate_snapshot(snapshot)
        assert val["is_valid"] is False
        assert any("req_name" in u for u in val["unresolved_required"])

        with pytest.raises(ValueError, match="Cannot seal snapshot: validation failed"):
            review_svc.seal_snapshot(snapshot)

    def test_10_optional_fields_policy(self, sample_package):
        """Scenario 10: Optional fields must be reviewed (confirmed, unmatched, or rejected)."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="req_name",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#req_name",
                    label="Full Name",
                    is_required=True,
                ),
                InspectedField(
                    field_id="opt_github",
                    name="gh",
                    element_tag="input",
                    input_type="url",
                    dom_selector="#opt_github",
                    label="GitHub Link",
                    is_required=False,
                ),
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "req_name")

        # opt_github remains in unreviewed status (NEEDS_REVIEW / AUTO_MATCHED) -> blocks validation
        assert snapshot.items[1].review_status in ("AUTO_MATCHED", "NEEDS_REVIEW")
        assert review_svc.validate_snapshot(snapshot)["is_valid"] is False

        # Rejecting optional field is an explicit review action -> validation passes
        review_svc.reject_field(snapshot, "opt_github", reason="Omit profile link")
        assert review_svc.validate_snapshot(snapshot)["is_valid"] is True

    def test_11_snapshot_deserialization_and_reverification(self, tmp_path, sample_package):
        """Scenario 11: Deserializing snapshot from disk and re-verifying seal."""
        snapshot_file = str(tmp_path / "sealed_snap.json")
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "f1")
        sealed = review_svc.seal_snapshot(snapshot)

        with open(snapshot_file, "w", encoding="utf-8") as f:
            json.dump(sealed.to_dict(), f)

        # Deserialize
        with open(snapshot_file, "r", encoding="utf-8") as f:
            loaded_data = json.load(f)
        deserialized = FormReviewSnapshot.from_dict(loaded_data)

        # Verify integrity and DPAPI seal
        assert deserialized.verify_integrity() is True
        seal_check = review_svc.verify_snapshot_seal(deserialized)
        assert seal_check["is_verified"] is True

    def test_12_snapshot_copied_to_different_form_or_package_fails(self, sample_package):
        """Scenario 12: Snapshot copied to different package or form fails verification."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "f1")
        sealed = review_svc.seal_snapshot(snapshot)

        # Malicious copy: rebound to a different form_id or package_id
        sealed.form_id = "malicious_phishing_form"
        assert review_svc.verify_snapshot_seal(sealed)["is_verified"] is False

        sealed.form_id = "test_form"
        sealed.package_id = "pkg_unauthorized_victim"
        assert review_svc.verify_snapshot_seal(sealed)["is_verified"] is False

    def test_13_cli_manual_answer_privacy_interactive_prompt(self, tmp_path, sample_package):
        """Scenario 13: Interactive prompt avoids command line argument exposure."""
        snapshot_file = str(tmp_path / "snap.json")
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="q1",
                    name="q",
                    element_tag="textarea",
                    input_type="textarea",
                    dom_selector="#q1",
                    label="Personal Statement",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        with open(snapshot_file, "w", encoding="utf-8") as f:
            json.dump(snapshot.to_dict(), f)

        outputs: list[str] = []
        prompts: list[str] = []

        def mock_prompt(prompt_text: str) -> str:
            prompts.append(prompt_text)
            return "Confidential personal motivation statement"

        # Call set-value WITHOUT the value argument on the command line
        handle_form_command(
            ["set-value", snapshot_file, "q1"],
            print_fn=outputs.append,
            prompt_fn=mock_prompt,
        )

        assert len(prompts) == 1
        assert "Personal Statement" in prompts[0] or "q1" in prompts[0]

        with open(snapshot_file, "r", encoding="utf-8") as f:
            updated = json.load(f)
        assert updated["items"][0]["resolved_value"] == "Confidential personal motivation statement"
        assert updated["items"][0]["source_provenance"] == "user_explicit_input"

    def test_14_sensitive_values_never_present_in_exceptions_or_snapshots(self, sample_package):
        """Scenario 14: Sensitive values are never persisted or exposed in logs/exceptions."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="pwd",
                    name="password",
                    element_tag="input",
                    input_type="password",
                    dom_selector="#pwd",
                    label="Account Secret Password",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        canonical = snapshot.to_canonical_dict()
        for item in canonical["items"]:
            if item["is_sensitive"]:
                assert item["resolved_value"] == "[EXCLUDED]"

        # Ensure attempting to enter sensitive value throws exception without leaking value
        secret = "SuperSecretPIN9876"
        try:
            review_svc.set_explicit_user_value(snapshot, "pwd", secret)
        except ValueError as exc:
            assert secret not in str(exc)

    def test_15_repeated_sealing_raises_value_error(self, sample_package):
        """Scenario 15: Repeated sealing raises ValueError."""
        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="f1",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#f1",
                    label="Name",
                    is_required=True,
                )
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        review_svc.confirm_field(snapshot, "f1")

        sealed = review_svc.seal_snapshot(snapshot)
        assert sealed.is_sealed is True

        with pytest.raises(ValueError, match="already sealed"):
            review_svc.seal_snapshot(sealed)


# =============================================================================
# 6. G4-10: CLI Command Interface & Tabular Display
# =============================================================================
class TestReviewCliInterface:
    """Verifies CLI commands and formatted table display."""

    def test_format_review_table_output(self, sample_package):
        form = InspectedForm(
            form_id="apply_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="full_name",
                    name="candidate_name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#full_name",
                    label="Full Name",
                    is_required=True,
                ),
                InspectedField(
                    field_id="user_password",
                    name="password",
                    element_tag="input",
                    input_type="password",
                    dom_selector="#user_password",
                    label="Password",
                    is_required=False,
                ),
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        table_str = format_review_table(snapshot)
        assert "[Form Values Review]" in table_str
        assert "Jane Doe" in table_str
        assert "approved_package.candidate_name" in table_str
        assert "[MASKED / SENSITIVE]" in table_str

    def test_cli_confirm_correct_set_value_seal_workflow(self, tmp_path, sample_package):
        snapshot_file = str(tmp_path / "test_snapshot.json")

        form = InspectedForm(
            form_id="test_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="candidate_name",
                    name="name",
                    element_tag="input",
                    input_type="text",
                    dom_selector="#candidate_name",
                    label="Full Name",
                    is_required=True,
                ),
                InspectedField(
                    field_id="extra_note",
                    name="note",
                    element_tag="textarea",
                    input_type="textarea",
                    dom_selector="#extra_note",
                    label="Additional Note",
                    is_required=False,
                ),
            ],
        )
        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)
        with open(snapshot_file, "w", encoding="utf-8") as f:
            json.dump(snapshot.to_dict(), f)

        outputs: list[str] = []

        def print_fn(msg: str):
            outputs.append(msg)

        # 1. Review
        handle_form_command(["review", snapshot_file], print_fn=print_fn)
        assert any("[Form Values Review]" in o for o in outputs)

        # 2. Confirm candidate_name
        handle_form_command(["confirm", snapshot_file, "candidate_name"], print_fn=print_fn)
        assert any("[Field Confirmed]" in o for o in outputs)

        # 3. Set-value for extra_note
        handle_form_command(["set-value", snapshot_file, "extra_note", "Available immediately"], print_fn=print_fn)
        assert any("[User Value Recorded]" in o for o in outputs)

        # 4. Validate
        handle_form_command(["validate", snapshot_file], print_fn=print_fn)
        assert any("Validation Status:    [PASS]" in o for o in outputs)

        # 5. Seal
        handle_form_command(["seal", snapshot_file], print_fn=print_fn)
        assert any("[Review Snapshot Sealed]" in o for o in outputs)

        # Verify file is sealed on disk
        with open(snapshot_file, "r", encoding="utf-8") as f:
            saved_data = json.load(f)
        assert saved_data["is_sealed"] is True
        assert saved_data["is_fully_validated"] is True
        assert saved_data["seal_token"] is not None

        # Verify adjacent .seal file exists
        assert os.path.exists(snapshot_file + ".seal")


# =============================================================================
# 7. G4-11: Zero Form Filling & Browser State Immutability
# =============================================================================
class TestBrowserImmutability:
    """Verifies that no form fields are populated, no buttons clicked, and no DOM mutations occur."""

    @pytest.mark.anyio
    async def test_form_inputs_remain_completely_unmodified(self, sample_package, sample_candidate_profile):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            # Record initial values of DOM inputs
            initial_name_val = await page.input_value("#full_name")
            initial_email_val = await page.input_value("#email_addr")
            initial_phone_val = await page.input_value("#phone_num")

            assert initial_name_val == ""
            assert initial_email_val == ""
            assert initial_phone_val == ""

            # Perform full inspection and review snapshot generation
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            review_svc = FormReviewService(package=sample_package, candidate_profile=sample_candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            # Perform user confirmations and explicit values in review service
            review_svc.confirm_field(snapshot, "full_name")
            review_svc.set_explicit_user_value(snapshot, "q_notice", "60 days")

            # Check DOM state in browser: inputs MUST STILL BE EMPTY
            post_name_val = await page.input_value("#full_name")
            post_email_val = await page.input_value("#email_addr")
            post_phone_val = await page.input_value("#phone_num")
            post_notice_val = await page.input_value("#q_notice")

            assert post_name_val == ""
            assert post_email_val == ""
            assert post_phone_val == ""
            assert post_notice_val == ""

            # Verify current URL has not navigated or submitted
            assert page.url == url


# =============================================================================
# 8. Gate 5.4 Edge-Case Remediation: Numeric/Date Constraints & Migration
# =============================================================================
class TestNumericDateConstraintsAndMigration:
    """Verifies numeric, date, and time constraint hashing and safe migration of legacy snapshots."""

    def test_legacy_snapshot_rejection_and_safe_migration(self, sample_package):
        """Proves old snapshots lacking min_value/max_value are rejected by default, and safe migration unseals."""
        legacy_item_data = {
            "field_id": "legacy_field",
            "label": "Legacy Field",
            "element_tag": "input",
            "input_type": "text",
            "dom_selector": "#legacy_field",
            "is_required": True,
            "proposed_package_field": "candidate_name",
            "resolved_value": "Alex Candidate",
            "source_provenance": "approved_package.candidate_name",
            "source_package_id": sample_package.package_id,
            "source_package_version": sample_package.package_version,
            "review_status": "USER_CONFIRMED",
            "confidence": "EXACT",
            # Omit min_value and max_value intentionally
        }

        # Deserializing legacy item directly must fail closed
        with pytest.raises(ValueError, match="missing mandatory 'min_value' or 'max_value'"):
            FormFieldReviewItem.from_dict(legacy_item_data)

        # Migrating snapshot data explicitly
        legacy_snap_data = {
            "snapshot_id": "legacy_snap_1",
            "package_id": sample_package.package_id,
            "package_version": sample_package.package_version,
            "form_id": "form_1",
            "form_action_url": "https://example.com/apply",
            "form_http_method": "POST",
            "form_structure_hash": "dummy_struct_hash",
            "items": [legacy_item_data],
            "is_sealed": True,
            "seal_token": "legacy_seal_token",
            "sealed_at_utc": "2026-11-10T00:00:00Z",
        }

        migrated_data = migrate_legacy_snapshot(legacy_snap_data)
        assert migrated_data["is_sealed"] is False
        assert migrated_data["seal_token"] is None
        assert migrated_data["items"][0]["min_value"] is None
        assert migrated_data["items"][0]["max_value"] is None

        # Deserialization of migrated data now succeeds safely as an unsealed draft
        snap = FormReviewSnapshot.from_dict(migrated_data)
        assert snap.is_sealed is False
        assert snap.items[0].min_value is None

    def test_numeric_date_time_constraints_covered_by_seal(self, sample_package):
        """Proves min/max on number, date, and time inputs are captured and covered by canonical hash & seal."""
        form = InspectedForm(
            form_id="constrained_form",
            name=None,
            action_url="https://example.com/apply",
            http_method="POST",
            fields=[
                InspectedField(
                    field_id="num_exp",
                    name="years_exp",
                    element_tag="input",
                    input_type="number",
                    dom_selector="#num_exp",
                    label="Years of Experience",
                    is_required=True,
                    min_value="1",
                    max_value="30",
                ),
                InspectedField(
                    field_id="date_avail",
                    name="avail_date",
                    element_tag="input",
                    input_type="date",
                    dom_selector="#date_avail",
                    label="Available Start Date",
                    is_required=True,
                    min_value="2026-01-01",
                    max_value="2026-12-31",
                ),
                InspectedField(
                    field_id="time_shift",
                    name="shift_time",
                    element_tag="input",
                    input_type="time",
                    dom_selector="#time_shift",
                    label="Preferred Interview Time",
                    is_required=True,
                    min_value="09:00",
                    max_value="17:00",
                ),
            ],
        )

        review_svc = FormReviewService(package=sample_package)
        snapshot = review_svc.create_initial_review_snapshot(form)

        # Verify min_value and max_value captured
        assert snapshot.items[0].min_value == "1"
        assert snapshot.items[0].max_value == "30"
        assert snapshot.items[1].min_value == "2026-01-01"
        assert snapshot.items[1].max_value == "2026-12-31"
        assert snapshot.items[2].min_value == "09:00"
        assert snapshot.items[2].max_value == "17:00"

        # Confirm and seal
        for it in snapshot.items:
            it.review_status = "USER_CONFIRMED"
            it.resolved_value = it.min_value
        sealed = review_svc.seal_snapshot(snapshot)

        # Mutating min_value breaks canonical hash integrity
        sealed.items[0].min_value = "5"
        assert sealed.verify_integrity() is False
        assert review_svc.verify_snapshot_seal(sealed)["is_verified"] is False
