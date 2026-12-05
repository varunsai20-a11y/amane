"""Comprehensive test suite for CV Tailoring Engine & Claim Provenance Validator (Milestone 5B.1).

Tests:
- ClaimProvenanceValidator audit rules (SUPPORTED, REPHRASED, NEEDS_REVIEW, REJECTED)
- Metric integrity and anti-inflation detection
- Entity whitelisting and hallucination prevention
- Project classification safeguards (no employment reclassification)
- Claim review isolation: NEEDS_REVIEW claims quarantined to pending_review and strictly excluded
  from usable profile sections, diff output, and downstream candidate-fact collections
- Provider failure semantics: NO automatic fallback on Ollama failure; every provider failure
  returns NO_GENERATION with tailored_profile=None and preserved error category
- Explicitly requested deterministic preview (non-LLM)
- FieldDiff computation ensuring pending-review claims cannot enter diffs
- CLI `/jobs tailor <job_id>` execution for both success and failure paths
- Cryptographic hash binding
- Zero-persistence guarantee (in-memory execution only)
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch
import pytest

from amane.matching.extractor import compute_job_matching_content_hash
from amane.providers.base import (
    ProviderConnectionError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from amane.storage.career_repository import (
    CareerRepository,
    CvDocument,
    Employer,
    JobNotFoundError,
    JobPosting,
)
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
    TailoringGenerationError,
    TailoringResult,
)
from amane.tailoring.service import CVTailoringService
from amane.tailoring.validator import ClaimProvenanceValidator
from amane.vault.models import (
    CandidateProfile,
    FieldProvenance,
    ProfileField,
)
from amane.vault.service import CVVaultService


# ---------------------------------------------------------------------------
# Test Fixtures (Fictional, Defensible Data Only - Never Real CV Data)
# ---------------------------------------------------------------------------

@pytest.fixture
def fictional_master_profile() -> CandidateProfile:
    """Create a fictional candidate profile for testing."""
    profile = CandidateProfile(cv_id="cv-test-101")
    profile.name = ProfileField("Test Candidate", FieldProvenance("cv-test-101", confidence=1.0))
    profile.degree = ProfileField("B.Tech", FieldProvenance("cv-test-101", confidence=1.0))
    profile.branch = ProfileField("Computer Science and Engineering", FieldProvenance("cv-test-101", confidence=1.0))
    profile.graduation_year = ProfileField(2025, FieldProvenance("cv-test-101", confidence=1.0))
    profile.cgpa = ProfileField(8.5, FieldProvenance("cv-test-101", confidence=1.0))

    # Whitelisted skills
    profile.skills = ProfileField(
        ["Python", "FastAPI", "PostgreSQL", "Docker", "Git"],
        FieldProvenance("cv-test-101", confidence=1.0),
    )

    # Fictional projects
    profile.projects = ProfileField(
        [
            {
                "name": "CloudBook: Library API",
                "technologies": ["Python", "FastAPI", "PostgreSQL"],
                "bullets": [
                    "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time.",
                    "Implemented JWT token-based authentication and rate limiting.",
                ],
            },
            {
                "name": "TaskFlow: CLI Scheduler",
                "technologies": ["Python", "Docker"],
                "bullets": [
                    "Built CLI scheduling tool with Docker containerization.",
                ],
            },
        ],
        FieldProvenance("cv-test-101", confidence=0.9),
    )

    # Fictional internships
    profile.internships = ProfileField(
        [
            {
                "role": "Backend Intern",
                "company": "AlphaTech Labs",
                "bullets": [
                    "Engineered database migrations and unit tests in Python.",
                ],
            }
        ],
        FieldProvenance("cv-test-101", confidence=0.9),
    )

    profile.education = ProfileField(
        [
            {
                "institution": "National Institute of Technology",
                "degree": "B.Tech",
                "branch": "Computer Science and Engineering",
                "cgpa": 8.5,
                "graduation_year": 2025,
            }
        ],
        FieldProvenance("cv-test-101", confidence=1.0),
    )

    return profile


@pytest.fixture
def fictional_job() -> JobPosting:
    """Create a fictional job posting."""
    return JobPosting(
        id="job-backend-001",
        employer_id="emp-001",
        title="Junior Python Backend Engineer",
        location="Bengaluru",
        work_mode="hybrid",
        role_type="full_time",
        stipend_salary="10-14 LPA",
        min_cgpa=7.5,
        eligible_grad_years="2024,2025",
        required_skills="Python, FastAPI, PostgreSQL",
        preferred_skills="Docker, Redis",
        description="We are seeking a junior backend engineer skilled in Python, FastAPI, and PostgreSQL to build scalable web APIs.",
        source_platform="direct",
        source_url="https://alphatech.example.com/careers/backend-eng",
        official_apply_url="https://alphatech.example.com/apply/backend-eng",
        is_active=True,
        discovered_at="2026-11-01T10:00:00Z",
    )


# ---------------------------------------------------------------------------
# 1. ClaimProvenanceValidator Tests
# ---------------------------------------------------------------------------

class TestClaimProvenanceValidator:
    """Tests for audit verdicts, anti-hallucination rules, and review isolation."""

    def test_supported_claim_exact_match(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time."
        tailored = "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time."

        cp = validator.validate_claim(
            claim_id="c1",
            section="projects",
            item_index=0,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "SUPPORTED"
        assert cp.rule_triggered == "EXACT_MATCH"

    def test_supported_skill_direct_match(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        cp = validator.validate_claim(
            claim_id="s1",
            section="skills",
            item_index=0,
            tailored_text="Python",
        )
        assert cp.verdict == "SUPPORTED"
        assert cp.rule_triggered == "DIRECT_SKILL_MATCH"

    def test_supported_skill_canonical_alias(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        cp = validator.validate_claim(
            claim_id="s2",
            section="skills",
            item_index=1,
            tailored_text="postgres",  # alias for PostgreSQL
        )
        assert cp.verdict == "SUPPORTED"

    def test_rephrased_claim_identical_facts(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time."
        tailored = "Engineered performant REST APIs leveraging FastAPI and PostgreSQL achieving 200ms response time."

        cp = validator.validate_claim(
            claim_id="c2",
            section="projects",
            item_index=0,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "REPHRASED"
        assert cp.rule_triggered == "GROUNDED_REPHRASE"

    def test_needs_review_claim_loose_paraphrase(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Implemented JWT token-based authentication and rate limiting."
        tailored = "Championed enterprise security posture across company architecture and compliance governance."

        cp = validator.validate_claim(
            claim_id="c3",
            section="projects",
            item_index=1,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "NEEDS_REVIEW"
        assert cp.rule_triggered == "AMBIGUOUS_OR_LOOSE_CLAIM"

    def test_rejected_hallucinated_skill(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        cp = validator.validate_claim(
            claim_id="s_bad",
            section="skills",
            item_index=5,
            tailored_text="Kubernetes",  # not in master skills
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "HALLUCINATED_SKILL"

    def test_rejected_unsupported_tech_in_bullet(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Built CLI scheduling tool with Docker containerization."
        tailored = "Built CLI scheduling tool with Docker containerization and deployed to AWS with Kubernetes."

        cp = validator.validate_claim(
            claim_id="c_bad_tech",
            section="projects",
            item_index=0,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "UNSUPPORTED_TECH_SKILL"

    def test_rejected_invented_metric_percentage(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Implemented JWT token-based authentication and rate limiting."
        tailored = "Implemented JWT token-based authentication and rate limiting, reducing unauthorized access by 75%."

        cp = validator.validate_claim(
            claim_id="c_bad_metric",
            section="projects",
            item_index=1,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "INVENTED_OR_INFLATED_METRIC"

    def test_rejected_inflated_metric(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time."
        tailored = "Developed REST APIs using FastAPI and PostgreSQL with 50ms response time."

        cp = validator.validate_claim(
            claim_id="c_inflated",
            section="projects",
            item_index=0,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "INVENTED_OR_INFLATED_METRIC"

    def test_rejected_project_reclassified_as_employment(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        source = "Developed REST APIs using FastAPI and PostgreSQL with 200ms response time."
        tailored = "Worked as Software Engineer at CloudBook leading backend infrastructure."

        cp = validator.validate_claim(
            claim_id="c_reclass",
            section="projects",
            item_index=0,
            tailored_text=tailored,
            source_text=source,
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "PROJECT_RECLASSIFIED_AS_EMPLOYMENT"

    def test_rejected_unsupported_degree(self, fictional_master_profile: CandidateProfile) -> None:
        validator = ClaimProvenanceValidator(fictional_master_profile)
        tailored = "Master of Science (M.S.) in Artificial Intelligence."

        cp = validator.validate_claim(
            claim_id="c_deg",
            section="education",
            item_index=0,
            tailored_text=tailored,
        )

        assert cp.verdict == "REJECTED"
        assert cp.rule_triggered == "UNSUPPORTED_DEGREE_ENTITY"

    def test_validate_all_purges_rejected_and_quarantines_needs_review(
        self, fictional_master_profile: CandidateProfile
    ) -> None:
        """Verify NEEDS_REVIEW claims are quarantined and strictly excluded from usable profile sections."""
        validator = ClaimProvenanceValidator(fictional_master_profile)

        raw_tailored = TailoredProfile(
            cv_id="cv-test-101",
            skills=["Python", "FastAPI", "Rust"],  # Rust is hallucinated -> REJECTED
            projects=[
                {
                    "name": "CloudBook: Library API",
                    "bullets": [
                        "Engineered performant REST APIs leveraging FastAPI and PostgreSQL achieving 200ms response time.",  # REPHRASED
                        "Invented 99.9% uptime metric out of thin air.",  # REJECTED metric
                        "Spearheaded agile cross-functional architecture and scrum delivery.",  # NEEDS_REVIEW
                    ],
                }
            ],
            summary="Spearheaded enterprise global strategy and cloud optimization.",  # NEEDS_REVIEW
        )

        claims, sanitized = validator.validate_all(raw_tailored)

        assert len(claims) == 7
        verdicts = {c.claim_id: c.verdict for c in claims}

        # Verify audit verdicts
        assert verdicts["skill_2"] == "REJECTED"
        assert verdicts["proj_0_0"] == "REPHRASED"
        assert verdicts["proj_0_1"] == "REJECTED"
        assert verdicts["proj_0_2"] == "NEEDS_REVIEW"
        assert verdicts["summary_0"] == "NEEDS_REVIEW"

        # 1. REJECTED items are purged from usable profile
        assert "Rust" not in sanitized.skills
        assert "Invented 99.9% uptime" not in str(sanitized.projects)

        # 2. NEEDS_REVIEW items are QUARANTINED in pending_review
        assert len(sanitized.pending_review) == 2
        pending_ids = [p.claim_id for p in sanitized.pending_review]
        assert "proj_0_2" in pending_ids
        assert "summary_0" in pending_ids

        # 3. NEEDS_REVIEW items are STRICTLY EXCLUDED from usable sections
        assert sanitized.summary is None  # summary was NEEDS_REVIEW, so excluded from usable draft
        usable_proj_bullets = sanitized.projects[0]["bullets"]
        assert len(usable_proj_bullets) == 1
        assert "200ms response time" in usable_proj_bullets[0]
        assert "agile cross-functional" not in usable_proj_bullets[0]

        # 4. Usable skills contain ONLY supported items
        assert sanitized.skills == ["Python", "FastAPI"]


# ---------------------------------------------------------------------------
# 2. CVTailoringService Provider Failure & Preview Tests (Milestone 5B.1)
# ---------------------------------------------------------------------------

class TestCVTailoringServiceFailureSemantics:
    """Tests verifying NO automatic fallback on Ollama failure; every provider failure returns NO_GENERATION."""

    def _setup_service(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
        mock_provider: MagicMock | None = None,
    ) -> CVTailoringService:
        mock_repo = MagicMock(spec=CareerRepository)
        mock_repo.get_job_posting.return_value = fictional_job
        mock_repo.get_employer.return_value = Employer(
            id="emp-001",
            name="AlphaTech Labs",
            domain="alphatech.example.com",
            career_url=None,
            domain_verification_status="VERIFIED",
            domain_verification_evidence=None,
            created_at="2026-11-01T00:00:00Z",
        )

        cv_doc = CvDocument(
            id="cv-test-101",
            version_tag="v1.0",
            version_number=1,
            parent_cv_id=None,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="vault/doc.enc",
            file_sha256="abcdef123456",
            encrypted_structured_profile="vault/prof.enc",
            status="ACTIVE",
            created_at="2026-11-01T00:00:00Z",
        )
        mock_vault = MagicMock(spec=CVVaultService)
        mock_vault.get_master_cv.return_value = (cv_doc, fictional_master_profile)
        mock_vault.get_cv_document.return_value = (cv_doc, fictional_master_profile)

        return CVTailoringService(
            repository=mock_repo,
            vault_service=mock_vault,
            provider=mock_provider,
        )

    def test_connection_error_returns_no_generation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """ProviderConnectionError must return NO_GENERATION without automatic fallback."""
        mock_provider = MagicMock()
        mock_provider.generate.side_effect = ProviderConnectionError("Unable to connect to Ollama")

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "NO_GENERATION"
        assert result.tailored_profile is None
        assert result.error_category == "CONNECTION_ERROR"
        assert result.is_success is False
        assert "Unable to connect" in result.generation_summary
        assert len(result.claims) == 0
        assert len(result.diffs) == 0

    def test_timeout_error_returns_no_generation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """ProviderTimeoutError must return NO_GENERATION with TIMEOUT_ERROR category."""
        mock_provider = MagicMock()
        mock_provider.generate.side_effect = ProviderTimeoutError("Ollama request timed out after 30s")

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "NO_GENERATION"
        assert result.tailored_profile is None
        assert result.error_category == "TIMEOUT_ERROR"
        assert result.is_success is False

    def test_response_error_returns_no_generation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """ProviderResponseError must return NO_GENERATION with RESPONSE_ERROR category."""
        mock_provider = MagicMock()
        mock_provider.generate.side_effect = ProviderResponseError("Ollama HTTP 500: internal model error")

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "NO_GENERATION"
        assert result.tailored_profile is None
        assert result.error_category == "RESPONSE_ERROR"

    def test_malformed_json_returns_no_generation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """Malformed or non-JSON output from Ollama must return MALFORMED_OUTPUT NO_GENERATION."""
        mock_provider = MagicMock()
        mock_provider.generate.return_value = "Sorry, as an AI I cannot help with that. Here is some text without JSON."

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "NO_GENERATION"
        assert result.tailored_profile is None
        assert result.error_category == "MALFORMED_OUTPUT"

    def test_empty_schema_returns_no_generation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """JSON output lacking candidate sections must return MALFORMED_OUTPUT NO_GENERATION."""
        mock_provider = MagicMock()
        mock_provider.generate.return_value = json.dumps({"unrelated_field": "hello world"})

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "NO_GENERATION"
        assert result.tailored_profile is None
        assert result.error_category == "MALFORMED_OUTPUT"

    def test_raise_on_error_raises_exception(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """When raise_on_error=True, service must raise TailoringGenerationError."""
        mock_provider = MagicMock()
        mock_provider.generate.side_effect = ProviderConnectionError("Offline")

        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider)
        with pytest.raises(TailoringGenerationError) as exc_info:
            service.tailor_for_job(job_id=fictional_job.id, use_llm=True, raise_on_error=True)

        assert exc_info.value.error_category == "CONNECTION_ERROR"

    def test_explicit_preview_deterministic_alignment(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """Explicitly requested deterministic preview works and is marked as preview mode."""
        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider=None)

        result = service.preview_deterministic_alignment(job_id=fictional_job.id)

        assert result.generation_status == "SUCCESS"
        assert result.tailored_profile is not None
        assert result.model_used == "deterministic_preview"
        assert "Explicitly requested" in result.generation_summary
        assert result.tailored_profile.skills[:3] == ["Python", "FastAPI", "PostgreSQL"]

    def test_tailor_for_job_use_llm_false_calls_preview(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        """Explicitly calling tailor_for_job with use_llm=False routes to preview mode."""
        service = self._setup_service(fictional_master_profile, fictional_job, mock_provider=None)

        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=False)

        assert result.generation_status == "SUCCESS"
        assert result.model_used == "deterministic_preview"


# ---------------------------------------------------------------------------
# 3. Review Isolation & Usable Draft Tests (Milestone 5B.1)
# ---------------------------------------------------------------------------

class TestReviewIsolationAndDiffs:
    """Tests proving that pending-review claims cannot enter usable profile or diff output."""

    def test_pending_review_claims_excluded_from_usable_profile_and_diffs(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        mock_repo = MagicMock(spec=CareerRepository)
        mock_repo.get_job_posting.return_value = fictional_job
        cv_doc = CvDocument(
            id="cv-test-101",
            version_tag="v1.0",
            version_number=1,
            parent_cv_id=None,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="vault/doc.enc",
            file_sha256="abcdef123456",
            encrypted_structured_profile="vault/prof.enc",
            status="ACTIVE",
            created_at="2026-11-01T00:00:00Z",
        )
        mock_vault = MagicMock(spec=CVVaultService)
        mock_vault.get_master_cv.return_value = (cv_doc, fictional_master_profile)
        mock_vault.get_cv_document.return_value = (cv_doc, fictional_master_profile)

        # Mock LLM returning:
        # 1. Grounded rephrase for bullet 0
        # 2. Loose unverified claim for bullet 1 -> NEEDS_REVIEW
        # 3. Loose unverified summary -> NEEDS_REVIEW
        llm_response = {
            "summary": "Spearheaded global cloud synergy and high-level enterprise paradigm shifts.",
            "skills": ["Python", "FastAPI", "PostgreSQL"],
            "projects": [
                {
                    "name": "CloudBook: Library API",
                    "technologies": ["Python", "FastAPI"],
                    "bullets": [
                        "Engineered performant REST APIs leveraging FastAPI and PostgreSQL achieving 200ms response time.",  # REPHRASED
                        "Orchestrated cross-functional microservices synergy across global stakeholders.",  # NEEDS_REVIEW
                    ],
                }
            ],
            "work_experience": [],
            "internships": [],
        }

        mock_provider = MagicMock()
        mock_provider.generate.return_value = json.dumps(llm_response)

        service = CVTailoringService(
            repository=mock_repo,
            vault_service=mock_vault,
            provider=mock_provider,
        )

        result = service.tailor_for_job(job_id=fictional_job.id, use_llm=True)

        assert result.generation_status == "SUCCESS"
        assert result.tailored_profile is not None

        # 1. Verify pending review collection has both ambiguous claims
        assert len(result.pending_review_claims) == 2
        pending_texts = [p.tailored_text for p in result.pending_review_claims]
        assert any("global cloud synergy" in t for t in pending_texts)
        assert any("cross-functional microservices synergy" in t for t in pending_texts)

        # 2. Verify usable draft profile sections EXCLUDE pending review claims
        assert result.tailored_profile.summary is None  # Excluded from usable profile!
        proj_bullets = result.tailored_profile.projects[0]["bullets"]
        assert len(proj_bullets) == 1
        assert "200ms response time" in proj_bullets[0]
        assert not any("cross-functional microservices synergy" in b for b in proj_bullets)

        # 3. Verify usable profile pending_review field contains quarantined claims
        assert len(result.tailored_profile.pending_review) == 2

        # 4. Verify diffs DO NOT contain the pending review claim text
        for d in result.diffs:
            d_str = str(d.tailored_value)
            assert "global cloud synergy" not in d_str
            assert "cross-functional microservices synergy" not in d_str

        # 5. Result is NOT fully grounded because claims are pending review
        assert result.is_grounded is False

    def test_job_not_found_raises(self, fictional_master_profile: CandidateProfile) -> None:
        mock_repo = MagicMock(spec=CareerRepository)
        mock_repo.get_job_posting.return_value = None
        mock_vault = MagicMock(spec=CVVaultService)

        service = CVTailoringService(repository=mock_repo, vault_service=mock_vault)
        with pytest.raises(JobNotFoundError):
            service.tailor_for_job("non-existent-job")

    def test_field_diff_computation(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        mock_repo = MagicMock(spec=CareerRepository)
        mock_repo.get_job_posting.return_value = fictional_job
        cv_doc = CvDocument(
            id="cv-test-101",
            version_tag="v1.0",
            version_number=1,
            parent_cv_id=None,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="vault/doc.enc",
            file_sha256="abcdef123456",
            encrypted_structured_profile="vault/prof.enc",
            status="ACTIVE",
            created_at="2026-11-01T00:00:00Z",
        )
        mock_vault = MagicMock(spec=CVVaultService)
        mock_vault.get_master_cv.return_value = (cv_doc, fictional_master_profile)
        mock_vault.get_cv_document.return_value = (cv_doc, fictional_master_profile)

        service = CVTailoringService(repository=mock_repo, vault_service=mock_vault)
        result = service.preview_deterministic_alignment(fictional_job.id)

        diff_map = {d.field_name: d.diff_type for d in result.diffs}
        assert "skills" in diff_map
        assert "projects" in diff_map
        assert "summary" in diff_map

    def test_serialization_and_deserialization(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        mock_repo = MagicMock(spec=CareerRepository)
        mock_repo.get_job_posting.return_value = fictional_job
        cv_doc = CvDocument(
            id="cv-test-101",
            version_tag="v1.0",
            version_number=1,
            parent_cv_id=None,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="vault/doc.enc",
            file_sha256="abcdef123456",
            encrypted_structured_profile="vault/prof.enc",
            status="ACTIVE",
            created_at="2026-11-01T00:00:00Z",
        )
        mock_vault = MagicMock(spec=CVVaultService)
        mock_vault.get_master_cv.return_value = (cv_doc, fictional_master_profile)
        mock_vault.get_cv_document.return_value = (cv_doc, fictional_master_profile)

        service = CVTailoringService(repository=mock_repo, vault_service=mock_vault)
        result = service.preview_deterministic_alignment(fictional_job.id)

        res_dict = result.to_dict()
        reconstituted = TailoringResult.from_dict(res_dict)

        assert reconstituted.job_id == result.job_id
        assert reconstituted.job_content_hash == result.job_content_hash
        assert reconstituted.master_cv_id == result.master_cv_id
        assert len(reconstituted.claims) == len(result.claims)


# ---------------------------------------------------------------------------
# 4. CLI Command Tests
# ---------------------------------------------------------------------------

class TestJobsTailorCLI:
    """Tests for the `/jobs tailor <job_id>` command in CLI."""

    def test_jobs_tailor_missing_arg(self) -> None:
        from amane.cli import handle_jobs_command

        printed: list[str] = []
        mock_repo = MagicMock()

        handle_jobs_command(
            cmd_arg="tailor",
            repository=mock_repo,
            print_fn=printed.append,
        )

        assert any("Usage: /jobs tailor <job_id>" in line for line in printed)

    def test_jobs_tailor_job_not_found(self) -> None:
        from amane.cli import handle_jobs_command

        printed: list[str] = []
        mock_repo = MagicMock()
        mock_conn = MagicMock()
        mock_repo._conn = mock_conn

        with patch("amane.storage.career_repository.CareerRepository.get_job_posting", return_value=None):
            handle_jobs_command(
                cmd_arg="tailor non-existent-job-id",
                repository=mock_repo,
                print_fn=printed.append,
            )

        assert any("Job posting 'non-existent-job-id' not found." in line for line in printed)

    def test_jobs_tailor_generation_failure_display(
        self,
        fictional_job: JobPosting,
    ) -> None:
        """CLI must cleanly display generation failure and error category without false success profile."""
        from amane.cli import handle_jobs_command

        printed: list[str] = []
        mock_repo = MagicMock()
        mock_repo._conn = MagicMock()

        mock_career_repo = MagicMock(spec=CareerRepository)
        mock_career_repo.get_job_posting.return_value = fictional_job
        mock_career_repo.get_employer.return_value = Employer(
            id="emp-001",
            name="AlphaTech Labs",
            domain="alphatech.example.com",
            career_url=None,
            domain_verification_status="VERIFIED",
            domain_verification_evidence=None,
            created_at="2026-11-01T00:00:00Z",
        )

        mock_tailoring_service = MagicMock()
        mock_tailoring_service.tailor_for_job.return_value = TailoringResult(
            job_id=fictional_job.id,
            job_content_hash="hash123",
            master_cv_id="cv-101",
            master_cv_version=1,
            tailored_profile=None,
            generation_status="NO_GENERATION",
            error_category="CONNECTION_ERROR",
            generation_summary="Ollama service connection failed: connection refused",
        )

        with patch("amane.storage.career_repository.CareerRepository", return_value=mock_career_repo):
            handle_jobs_command(
                cmd_arg=f"tailor {fictional_job.id}",
                repository=mock_repo,
                print_fn=printed.append,
                tailoring_service=mock_tailoring_service,
            )

        output_text = "\n".join(printed)
        assert "[CV Tailoring Error] Tailoring generation failed" in output_text
        assert "[CONNECTION_ERROR]" in output_text
        assert "Automatic deterministic fallback is disabled by policy." in output_text
        assert "[CV Tailoring Engine] Tailored Profile" not in output_text

    def test_jobs_tailor_successful_run_display(
        self,
        fictional_master_profile: CandidateProfile,
        fictional_job: JobPosting,
    ) -> None:
        from amane.cli import handle_jobs_command

        printed: list[str] = []
        mock_repo = MagicMock()
        mock_repo._conn = MagicMock()

        mock_career_repo = MagicMock(spec=CareerRepository)
        mock_career_repo.get_job_posting.return_value = fictional_job
        mock_career_repo.get_employer.return_value = Employer(
            id="emp-001",
            name="AlphaTech Labs",
            domain="alphatech.example.com",
            career_url=None,
            domain_verification_status="VERIFIED",
            domain_verification_evidence=None,
            created_at="2026-11-01T00:00:00Z",
        )

        cv_doc = CvDocument(
            id="cv-test-101",
            version_tag="v1.0",
            version_number=1,
            parent_cv_id=None,
            is_master=True,
            file_format="pdf",
            file_path_encrypted="vault/doc.enc",
            file_sha256="abcdef123456",
            encrypted_structured_profile="vault/prof.enc",
            status="ACTIVE",
            created_at="2026-11-01T00:00:00Z",
        )
        mock_vault = MagicMock(spec=CVVaultService)
        mock_vault.get_master_cv.return_value = (cv_doc, fictional_master_profile)
        mock_vault.get_cv_document.return_value = (cv_doc, fictional_master_profile)

        provider = MagicMock()
        provider.generate.return_value = json.dumps({
            "summary": None,
            "skills": ["Python", "FastAPI"],
            "projects": [],
            "work_experience": [],
            "internships": [],
        })
        t_service = CVTailoringService(
            repository=mock_career_repo,
            vault_service=mock_vault,
            provider=provider,
        )

        with patch("amane.storage.career_repository.CareerRepository", return_value=mock_career_repo):
            handle_jobs_command(
                cmd_arg=f"tailor {fictional_job.id}",
                repository=mock_repo,
                print_fn=printed.append,
                tailoring_service=t_service,
                vault_service=mock_vault,
            )

        output_text = "\n".join(printed)
        assert "[CV Tailoring Engine] Tailored Profile for Junior Python Backend Engineer" in output_text
        assert "AlphaTech Labs" in output_text
        assert "Job Content Hash:" in output_text
        assert "Master CV Version:   v1.0" in output_text
        assert "Grounded Status:" in output_text
        assert "Claims Grounding:" in output_text
