"""Tests for Gate 3: Read-Only Form Inspection & Deterministic Field Mapping."""

import os
import sys
import urllib.parse
import pytest

# Ensure root tests directory is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from amane.applications.models import ApplicationPackageManifest, PackageQuestionAnswer
from amane.browser.inspector import FormInspector
from amane.browser.mapper import FormMapper
from amane.browser.session import ContainedBrowserSession
from tests.fixtures.browser_fixtures import (
    FIXTURE_AMBIGUOUS_REPEATED_FIELDS,
    FIXTURE_COMPREHENSIVE_APPLICATION_FORM,
    FIXTURE_UNUSUAL_METHODS_AND_LOOSE_CONTROLS,
)


def html_to_data_url(html_content: str) -> str:
    """Encodes static HTML as a safe local data: URL."""
    return "data:text/html;charset=utf-8," + urllib.parse.quote(html_content)


class TestFormInspector:
    """Validates passive, read-only extraction of forms and controls."""

    @pytest.mark.anyio
    async def test_inspect_comprehensive_form(self):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()

            assert len(forms) == 1
            form = forms[0]
            assert form.form_id == "job-application-form"
            assert form.action_url == "https://external-careers.example.com/api/v1/apply"
            assert form.http_method == "POST"

            # Check submit control metadata
            assert len(form.submit_controls) == 1
            submit_ctrl = form.submit_controls[0]
            assert submit_ctrl["element_tag"] == "button"
            assert submit_ctrl["text"] == "Submit Application"
            assert submit_ctrl["id"] == "submit-application-btn"

            # Field map by id
            fields_by_id = {f.field_id: f for f in form.fields}

            # 1. Full Name
            name_f = fields_by_id["full_name"]
            assert name_f.input_type == "text"
            assert name_f.is_required is True
            assert name_f.max_length == 100
            assert "Full Legal Name" in name_f.label
            assert name_f.field_group == "Personal Information"

            # 2. Email
            email_f = fields_by_id["email_addr"]
            assert email_f.input_type == "email"
            assert email_f.is_required is True

            # 3. Phone
            phone_f = fields_by_id["phone_num"]
            assert phone_f.input_type == "tel"
            assert phone_f.pattern == "[0-9+\\- ]+"

            # 4. Resume File Upload
            resume_f = fields_by_id["resume_file"]
            assert resume_f.input_type == "file"
            assert resume_f.accept == ".pdf,.docx"
            assert resume_f.is_required is True

            # 5. Cover Letter Textarea
            cl_f = fields_by_id["cover_letter_text"]
            assert cl_f.element_tag == "textarea"
            assert cl_f.max_length == 3000

            # 6. Degree Select Options
            degree_f = fields_by_id["degree_select"]
            assert degree_f.element_tag == "select"
            assert len(degree_f.options) == 5
            opt_values = [o.value for o in degree_f.options]
            assert "btech" in opt_values
            assert "ms" in opt_values

            # 7. Disabled / Readonly Field
            ref_f = fields_by_id["readonly_ref"]
            assert ref_f.is_readonly is True
            assert ref_f.is_disabled is True

    @pytest.mark.anyio
    async def test_inspect_loose_controls_without_enclosing_form(self):
        async with ContainedBrowserSession() as page:
            url = html_to_data_url(FIXTURE_UNUSUAL_METHODS_AND_LOOSE_CONTROLS)
            await page.goto(url)

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()

            assert len(forms) == 1
            form = forms[0]
            assert form.form_id == "document_body"

            field_ids = [f.field_id for f in form.fields]
            assert "loose_email" in field_ids
            assert "loose_github" in field_ids


class TestFormMapper:
    """Validates deterministic mapping proposals between inspected form and package fields."""

    @pytest.fixture
    def sample_package(self) -> ApplicationPackageManifest:
        return ApplicationPackageManifest(
            package_id="pkg_test_1",
            job_id="job_123",
            job_title="Software Engineer",
            employer_name="Acme Corp",
            job_content_hash="hash1",
            master_cv_id="cv_1",
            master_cv_version=1,
            master_cv_content_hash="hash2",
            tailored_cv_id="tailored_1",
            tailored_version_number=1,
            candidate_name="Jane Doe",
            candidate_email="jane@example.com",
            candidate_phone="+1-555-0199",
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

    @pytest.mark.anyio
    async def test_propose_mappings_for_comprehensive_form(self, sample_package: ApplicationPackageManifest):
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()
            form = forms[0]

            mapper = FormMapper(package=sample_package)
            proposals = mapper.propose_mappings(form)

            props_by_id = {p.field_id: p for p in proposals}

            # 1. Full Name -> candidate_name (EXACT)
            assert props_by_id["full_name"].proposed_package_field == "candidate_name"
            assert props_by_id["full_name"].confidence == "EXACT"

            # 2. Email -> candidate_email (EXACT)
            assert props_by_id["email_addr"].proposed_package_field == "candidate_email"
            assert props_by_id["email_addr"].confidence == "EXACT"

            # 3. Phone -> candidate_phone (EXACT)
            assert props_by_id["phone_num"].proposed_package_field == "candidate_phone"
            assert props_by_id["phone_num"].confidence == "EXACT"

            # 4. Resume -> attachments.tailored_cv_pdf (EXACT)
            assert props_by_id["resume_file"].proposed_package_field == "attachments.tailored_cv_pdf"
            assert props_by_id["resume_file"].confidence == "EXACT"

            # 5. Cover letter -> cover_letter.text (EXACT)
            assert props_by_id["cover_letter_text"].proposed_package_field == "cover_letter.text"
            assert props_by_id["cover_letter_text"].confidence == "EXACT"

            # 6. Education -> education.institution & degree
            assert props_by_id["university_name"].proposed_package_field == "education.institution"
            assert props_by_id["degree_select"].proposed_package_field == "education.degree"
            assert props_by_id["grad_year"].proposed_package_field == "education.graduation_year"

            # 7. Questions -> questions.q_notice & questions.q_visa
            assert props_by_id["q_notice"].proposed_package_field == "questions.q_notice"
            assert props_by_id["q_notice"].confidence in ("EXACT", "PROBABLE")

            assert props_by_id["q_visa"].proposed_package_field == "questions.q_visa"
            assert props_by_id["q_visa"].confidence in ("EXACT", "PROBABLE")

            # 8. Password & Security PIN -> STRICTLY UNMATCHED
            assert props_by_id["user_password"].proposed_package_field is None
            assert props_by_id["user_password"].confidence == "UNMATCHED"
            assert "sensitive" in props_by_id["user_password"].ambiguity_warnings[0].lower()

            assert props_by_id["account_pin"].proposed_package_field is None
            assert props_by_id["account_pin"].confidence == "UNMATCHED"

    @pytest.mark.anyio
    async def test_detect_ambiguous_competing_fields(self, sample_package: ApplicationPackageManifest):
        """Proves that multiple form fields competing for the same package field are flagged AMBIGUOUS."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_AMBIGUOUS_REPEATED_FIELDS))
            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()

            mapper = FormMapper(package=sample_package)
            proposals = mapper.propose_mappings(forms[0])

            props_by_id = {p.field_id: p for p in proposals}

            # name_1 and name_2 both competed for candidate_name
            assert props_by_id["name_1"].confidence == "AMBIGUOUS"
            assert props_by_id["name_1"].requires_user_review is True
            assert "compete" in props_by_id["name_1"].ambiguity_warnings[0].lower()

            assert props_by_id["name_2"].confidence == "AMBIGUOUS"
            assert props_by_id["name_2"].requires_user_review is True

            # phone_mobile and phone_home competed for candidate_phone
            assert props_by_id["phone_mobile"].confidence == "AMBIGUOUS"
            assert props_by_id["phone_home"].confidence == "AMBIGUOUS"

    @pytest.mark.anyio
    async def test_strictly_read_only_no_dom_mutations(self):
        """Proves that FormInspector and FormMapper perform 0 inputs, typing, or clicks."""
        async with ContainedBrowserSession() as page:
            await page.goto(html_to_data_url(FIXTURE_COMPREHENSIVE_APPLICATION_FORM))

            # Inspect input field values before inspection
            val_before = await page.locator("#full_name").input_value()
            assert val_before == ""

            inspector = FormInspector(page)
            forms = await inspector.inspect_forms()

            mapper = FormMapper()
            mapper.propose_mappings(forms[0])

            # Inspect input field values after inspection
            val_after = await page.locator("#full_name").input_value()
            assert val_after == ""

            # Check that form was not submitted (URL is still data: URL)
            assert page.url.startswith("data:text/html")
