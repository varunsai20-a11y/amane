"""Acceptance and regression test suite for Checkpoint 2B.8.4.

Job Status, Role Classification, Experience Verification, and Matching Integrity Repair.
Covers all 30 test cases specified in Checkpoint 2B.8.4 Section 9.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock
import pytest

from amane.agent.career_tools import (
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    _extract_rich_job_details,
)
from amane.agent.formatters import format_tool_result, _format_job_search, _format_job_match, _format_job_get_details
from amane.agent.tools import ToolError
from amane.matching.experience import ExperienceVerdict, extract_experience_requirements
from amane.matching.extractor import COMMON_TECH_PATTERNS, RequirementExtractor
from amane.matching.relevance import (
    CareerSearchConstraints,
    SearchResultList,
    parse_career_constraints,
    score_job_relevance,
)
from amane.matching.roles import RoleFamily, RoleVerdict, classify_job_role
from amane.matching.status import CanonicalJobStatus, resolve_canonical_job_status
from amane.storage.career_repository import CareerRepository, JobNotFoundError, JobPosting
from amane.storage.db import connect_db
from amane.vault.encryption import WindowsDPAPIEncryptionService


def _make_test_job(
    job_id: str,
    title: str,
    location: str = "Bengaluru, India",
    description: str = "",
    required_skills: str = "",
    preferred_skills: str = "",
    work_mode: str = "ONSITE",
    is_active: bool = True,
    role_type: str = "full_time",
    canonical_url: str = "",
) -> JobPosting:
    return JobPosting(
        id=job_id,
        employer_id="emp-test",
        title=title,
        location=location,
        work_mode=work_mode,
        role_type=role_type,
        stipend_salary=None,
        min_cgpa=None,
        eligible_grad_years=None,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        description=description,
        source_platform="direct",
        source_url=f"https://example.com/jobs/{job_id}",
        official_apply_url=f"https://example.com/apply/{job_id}",
        canonical_url=canonical_url or f"https://example.com/jobs/{job_id}",
        discovered_at="2026-11-18T10:00:00",
        is_active=is_active,
    )


# -----------------------------------------------------------------------------
# 1. Status Resolution Tests (1-6)
# -----------------------------------------------------------------------------

def test_canonical_status_active():
    """1. Test that active posting with verified status resolves to ACTIVE."""
    job = _make_test_job("job-1", "Software Engineer", is_active=True)
    ver = MagicMock()
    ver.verification_status = "VERIFIED"
    ver.requisition_status = "ACTIVE"
    status = resolve_canonical_job_status(job, ver)
    assert status == CanonicalJobStatus.ACTIVE


def test_canonical_status_expired():
    """2. Test that posting with expired verification resolves to EXPIRED."""
    job = _make_test_job("job-2", "Software Engineer", is_active=True)
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    ver.requisition_status = "EXPIRED"
    status = resolve_canonical_job_status(job, ver)
    assert status == CanonicalJobStatus.EXPIRED


def test_canonical_status_closed():
    """3. Test that posting with closed verification resolves to CLOSED."""
    job = _make_test_job("job-3", "Software Engineer", is_active=True)
    ver = MagicMock()
    ver.verification_status = "CLOSED"
    ver.requisition_status = "CLOSED"
    status = resolve_canonical_job_status(job, ver)
    assert status == CanonicalJobStatus.CLOSED


def test_canonical_status_precedence_ats_over_database():
    """4. ATS verification status takes precedence over database is_active boolean."""
    job = _make_test_job("job-4", "Software Engineer", is_active=True)
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    status = resolve_canonical_job_status(job, ver)
    assert status == CanonicalJobStatus.EXPIRED


def test_canonical_status_unverified_fallback():
    """5. When unverified, description closure text triggers EXPIRED/CLOSED."""
    job_closed_text = _make_test_job(
        "job-5a", "Software Engineer",
        description="We are no longer accepting applications for this position. This job has expired.",
        is_active=True
    )
    status_closed = resolve_canonical_job_status(job_closed_text, None)
    assert status_closed == CanonicalJobStatus.EXPIRED

    job_active = _make_test_job("job-5b", "Software Engineer", description="Open role.", is_active=True)
    status_active = resolve_canonical_job_status(job_active, None)
    assert status_active == CanonicalJobStatus.ACTIVE


def test_no_contradictory_status_output():
    """6. Formatter never outputs [Active] [EXPIRED] contradiction."""
    item = {
        "title": "Software Engineer (CPD) - Winter Intern",
        "employer": "Rubrik",
        "location": "Bengaluru, India",
        "job_id": "032da64b-a25e-42c2-b5e1-872f2e5ba65c",
        "is_active": True,
        "verification_status": "EXPIRED",
        "canonical_status": "EXPIRED",
        "overall_score": 68.0,
    }
    data = SearchResultList([])
    data.historical_postings = [item]
    formatted, _, _ = _format_job_search(data, start_index=0, limit=5)
    assert "[Active] [EXPIRED]" not in formatted
    assert "[EXPIRED]" in formatted


# -----------------------------------------------------------------------------
# 2. Hard Eligibility & Actionability Tests (7-9)
# -----------------------------------------------------------------------------

def test_expired_posting_fails_hard_eligibility():
    """7. An expired posting must fail hard eligibility regardless of skills."""
    job = _make_test_job(
        "job-exp", "Python Backend Developer",
        location="Hyderabad, India",
        required_skills="python, fastapi, sql",
        description="Build Python backend services. 1 year experience required.",
    )
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    constraints = parse_career_constraints("Python backend developer in Hyderabad")
    result = score_job_relevance(job, constraints, cv_skills={"python", "fastapi", "sql"}, verification=ver)
    assert result["is_hard_pass"] is False
    assert result["canonical_status"] == "EXPIRED"
    assert any("not active" in r.lower() or "expired" in r.lower() for r in result["exclusion_reasons"])


def test_expired_posting_never_best_match():
    """8. An expired posting must never be recommended as the best actionable match."""
    job_exp = _make_test_job("job-exp", "Software Engineer (CPD) - Winter Intern", is_active=False)
    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.return_value = job_exp
    repo.get_employer.return_value = None
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    ver.requisition_status = "EXPIRED"
    repo.get_latest_verification.return_value = ver

    matching_svc = MagicMock()
    m_res = MagicMock()
    m_res.score_breakdown.overall_score = 95.0
    m_res.score_breakdown.missing_skills = []
    matching_svc.match_job.return_value = m_res

    tool = JobMatchTool(repository=repo, matching_service=matching_svc)
    res = tool.execute({"job_id": "job-exp"})

    assert res["best_match"] is None
    assert res["best_job_id"] is None
    assert len(res["ranked_jobs"]) == 0
    assert len(res["historical_jobs"]) == 1


def test_expired_posting_cannot_be_tailored():
    """9. Attempting to tailor a CV for an expired posting must raise ToolError."""
    job_exp = _make_test_job("job-exp", "Software Engineer", is_active=False)
    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.return_value = job_exp
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    ver.requisition_status = "EXPIRED"
    repo.get_latest_verification.return_value = ver

    tailor_tool = CVTailorTool(repository=repo)
    with pytest.raises(ToolError) as exc_info:
        tailor_tool.execute({"job_id": "job-exp"})
    assert "prohibited" in str(exc_info.value).lower() or "cannot tailor" in str(exc_info.value).lower()


# -----------------------------------------------------------------------------
# 3. Role Classification Tests (10-15)
# -----------------------------------------------------------------------------

def test_role_classification_swe():
    """10. Software Engineer title classified under SOFTWARE_ENGINEERING."""
    verdict = classify_job_role("Software Engineer", "Develop distributed backend microservices in Python.")
    assert verdict.role_family == RoleFamily.SOFTWARE_ENGINEERING
    assert verdict.is_match is True


def test_role_classification_swe_intern():
    """11. Software Engineer (CPD) - Winter Intern classified as SWE internship."""
    verdict = classify_job_role(
        "Software Engineer (CPD) - Winter Intern",
        "Work on cloud data management systems and write C++/Python code.",
        target_role_family="backend"
    )
    assert verdict.role_family in (RoleFamily.SOFTWARE_INTERNSHIP, RoleFamily.SOFTWARE_ENGINEERING)
    assert verdict.is_software_engineering is True
    assert verdict.is_match is True


def test_role_classification_project_program_manager():
    """12. Technical Program Manager classified as PROJECT_PROGRAM_MANAGEMENT."""
    verdict = classify_job_role("Technical Program Manager", "Drive engineering schedules, roadmaps, and stakeholder alignment.")
    assert verdict.role_family == RoleFamily.PROJECT_PROGRAM_MANAGEMENT
    assert verdict.is_match is False  # For SWE search


def test_role_classification_eng_project_program_intern():
    """13. ENG Project/Program - Intern classified as project/program management."""
    verdict = classify_job_role(
        "ENG Project/Program - Intern",
        "Assist project managers with cross-functional project plans and milestone tracking.",
        target_role_family="backend"
    )
    assert verdict.role_family == RoleFamily.PROJECT_PROGRAM_MANAGEMENT
    assert verdict.is_match is False


def test_project_program_intern_fails_swe_search():
    """14. ENG Project/Program - Intern fails software engineering search."""
    job = _make_test_job(
        "job-pm-intern",
        "ENG Project/Program - Intern",
        location="Bengaluru, India",
        description="Support project managers with tracking deliverables and running scrums."
    )
    constraints = parse_career_constraints("software engineer intern in Bengaluru")
    res = score_job_relevance(job, constraints)
    assert res["is_hard_pass"] is False
    assert res["role_is_match"] is False
    assert any("program" in r.lower() or "management" in r.lower() for r in res["exclusion_reasons"])


def test_role_classification_data_engineering():
    """15. Data Engineering roles classified appropriately."""
    verdict = classify_job_role("Data Engineer - ETL Pipelines", "Build scalable PySpark data pipelines.")
    assert verdict.role_family == RoleFamily.DATA_ML


# -----------------------------------------------------------------------------
# 4. Experience Requirement Extraction Tests (16-19)
# -----------------------------------------------------------------------------

def test_experience_extraction_explicit_years():
    """16. Explicit 1-2 years experience requirement extracted and classified ELIGIBLE."""
    desc = "We are seeking a junior engineer. Requirements: 1-2 years of software engineering experience."
    res = extract_experience_requirements(desc, title="Junior Software Engineer", target_seniority="entry_level")
    assert res.status == "ELIGIBLE"
    assert "1-2" in (res.raw_text or "")
    assert res.min_years == 1.0


def test_experience_extraction_internship_enrolled():
    """17. Internship student enrollment requirement extracted and classified ELIGIBLE."""
    desc = "Must be currently enrolled in a BS or MS degree program in Computer Science or related STEM field."
    res = extract_experience_requirements(desc, title="Software Engineer Intern", target_seniority="entry_level")
    assert res.status == "ELIGIBLE"
    assert "enrolled" in (res.raw_text or "").lower()


def test_experience_extraction_unstated_not_automatically_eligible():
    """18. Missing experience requirements must not be unconditionally ELIGIBLE."""
    desc = "Come work with our great team building cool products. Competitive compensation and snacks."
    res = extract_experience_requirements(desc, title="Software Engineer", target_seniority="entry_level")
    assert res.status != "ELIGIBLE"
    assert res.status in ("POSSIBLY_ELIGIBLE", "UNKNOWN")

    # Empty description is strictly UNKNOWN and not hard pass
    res_empty = extract_experience_requirements("", title="Software Engineer", target_seniority="entry_level")
    assert res_empty.status == "UNKNOWN"
    assert res_empty.is_hard_pass is False


def test_experience_extraction_senior_rejected_for_entry_level():
    """19. 5+ years experience rejected for entry-level searches."""
    desc = "Minimum of 5+ years of production experience in Python and distributed systems."
    res = extract_experience_requirements(desc, title="Senior Backend Engineer", target_seniority="entry_level")
    assert res.status == "NOT_ELIGIBLE"
    assert res.is_hard_pass is False


# -----------------------------------------------------------------------------
# 5. Rich Job Details Extraction Tests (20-21)
# -----------------------------------------------------------------------------

def test_rich_job_details_extraction():
    """20. Test rich job-description extraction in JobDetailTool helper."""
    job = _make_test_job(
        "job-rich",
        "Backend Developer",
        description=(
            "Join our team as a Backend Developer. We build scalable APIs.\n\n"
            "Responsibilities:\n"
            "- Design and implement microservices\n"
            "- Collaborate with frontend engineers\n\n"
            "Requirements:\n"
            "- Strong proficiency in Python and SQL\n"
            "- Must have 1-3 years of backend experience\n\n"
            "Preferred:\n"
            "- Experience with Docker and AWS\n"
        ),
        required_skills="python, sql",
        preferred_skills="docker, aws",
    )
    rich = _extract_rich_job_details(job)
    assert rich["canonical_status"] == "ACTIVE"
    assert len(rich["responsibilities"]) >= 2
    assert "Python" in rich["required_languages"]
    assert any("docker" in t.lower() or "aws" in t.lower() for t in rich["required_technologies"])
    assert rich["experience_requirement"]["verdict"] in ("ELIGIBLE", "POSSIBLY_ELIGIBLE")


def test_job_details_canonical_status_field():
    """21. Job details returns authoritative canonical_status."""
    job = _make_test_job("job-det", "Backend Developer", is_active=False)
    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.return_value = job
    repo.get_employer.return_value = None
    ver = MagicMock()
    ver.verification_status = "EXPIRED"
    repo.get_latest_verification.return_value = ver

    tool = JobDetailTool(repository=repo)
    res = tool.execute({"job_id": "job-det"})
    assert res["canonical_status"] == "EXPIRED"
    assert res["is_active"] is False


# -----------------------------------------------------------------------------
# 6. Score Consistency & Labeling Tests (22-23)
# -----------------------------------------------------------------------------

def test_score_consistency_card_vs_ranked():
    """22. Match score in Best Matching Position card and Ranked Opportunities table are identical."""
    job1 = _make_test_job("job-1", "Software Engineer 1", is_active=True)
    job2 = _make_test_job("job-2", "Software Engineer 2", is_active=True)

    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.side_effect = lambda jid: job1 if jid == "job-1" else job2
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = None

    svc = MagicMock()
    res1 = MagicMock()
    res1.score_breakdown.overall_score = 72.5
    res1.score_breakdown.missing_skills = []
    res2 = MagicMock()
    res2.score_breakdown.overall_score = 64.0
    res2.score_breakdown.missing_skills = []
    svc.match_job.side_effect = lambda jid: res1 if jid == "job-1" else res2

    tool = JobMatchTool(repository=repo, matching_service=svc)
    result = tool.execute({"job_ids": ["job-1", "job-2"]})

    best_score = result["best_match"]["overall_score"]
    top_ranked_score = result["ranked_jobs"][0]["overall_score"]
    assert best_score == top_ranked_score == 72.5

    formatted, _, _ = _format_job_match(result)
    assert "Match Score: 72.5/100" in formatted


def test_discovery_score_labeled_as_preliminary():
    """23. Preliminary discovery score is explicitly labeled as preliminary in search results."""
    item = {
        "title": "Python Developer",
        "employer": "Tech Corp",
        "location": "Bengaluru, India",
        "job_id": "job-disc",
        "is_active": True,
        "canonical_status": "ACTIVE",
        "overall_score": 85.0,
        "preliminary_discovery_score": 85.0,
    }
    data = SearchResultList([item])
    data.total_discovered = 1
    data.total_qualifying = 1
    formatted, _, _ = _format_job_search(data, start_index=0, limit=5)
    assert "Preliminary Discovery Score: 85.0/100" in formatted
    assert "Relevance Score" not in formatted


# -----------------------------------------------------------------------------
# 7. Technology Regex & Skill Extraction Tests (24-27)
# -----------------------------------------------------------------------------

def test_c_tech_pattern_no_false_positive_single_letter():
    """24. Pattern for C does not match copyright (c) or standalone letter c."""
    p = COMMON_TECH_PATTERNS["c"]
    assert not p.search("Copyright (c) 2024 Rubrik Inc. All rights reserved.")
    assert not p.search("Section c. General terms and conditions.")
    assert not p.search("c) Good interpersonal skills.")


def test_c_tech_pattern_matches_c_language():
    """25. Pattern for C matches explicit C language mentions."""
    p = COMMON_TECH_PATTERNS["c"]
    assert p.search("Proficiency in C/C++ programming.")
    assert p.search("Knowledge of Python, C, Java, and Go.")
    assert p.search("Experience with ANSI C programming.")


def test_go_tech_pattern_no_false_positive_verb():
    """26. Pattern for Go does not match English verb 'go'."""
    p = COMMON_TECH_PATTERNS["go"]
    assert not p.search("We go above and beyond for our users.")
    assert not p.search("Ready to go from day one.")
    assert p.search("Looking for a Golang backend developer.")
    assert p.search("Languages: Python, Go, Rust.")


def test_skill_section_aware_weighting():
    """27. Skills under Requirements are mandatory (1.0), while Preferred/General are non-mandatory (0.5)."""
    job = _make_test_job(
        "job-sec",
        "Backend Developer",
        description=(
            "About us:\nWe use Linux servers.\n\n"
            "Requirements:\n"
            "- Python\n"
            "- FastAPI\n\n"
            "Preferred:\n"
            "- Docker\n"
        )
    )
    reqs, _ = RequirementExtractor().extract(job)
    req_map = {r.name.lower(): r for r in reqs}

    assert "python" in req_map
    assert req_map["python"].category == "REQUIRED"
    assert req_map["python"].is_mandatory is True
    assert req_map["python"].weight == 1.0

    assert "docker" in req_map
    assert req_map["docker"].category == "PREFERRED"
    assert req_map["docker"].is_mandatory is False
    assert req_map["docker"].weight == 0.5


# -----------------------------------------------------------------------------
# 8. Distinct Result Sections & Organization (28)
# -----------------------------------------------------------------------------

def test_search_results_organized_into_distinct_sections():
    """28. Format separates Qualifying, Near Matches, Historical, and Excluded summaries."""
    q_job = {"title": "Python Dev", "employer": "A", "location": "BLR", "job_id": "1", "canonical_status": "ACTIVE", "overall_score": 90.0}
    near_job = {"title": "Node Dev", "employer": "B", "location": "BLR", "job_id": "2", "rejection_reasons": ["Different tech"]}
    hist_job = {"title": "Ruby Dev", "employer": "C", "location": "BLR", "job_id": "3", "canonical_status": "EXPIRED"}

    data = SearchResultList([q_job])
    data.total_discovered = 10
    data.total_qualifying = 1
    data.total_excluded = 9
    data.exclusion_reasons = {"Location mismatch": 5, "Senior role": 4}
    data.near_matches = [near_job]
    data.historical_postings = [hist_job]

    formatted, _, _ = _format_job_search(data, start_index=0, limit=5)
    assert "Qualifying Actionable Opportunities" in formatted
    assert "Near Matches" in formatted
    assert "Historical / Unavailable Postings (Reference Only)" in formatted
    assert "Excluded Postings Summary" in formatted


# -----------------------------------------------------------------------------
# 9. End-to-End Scenarios A and B (29-30)
# -----------------------------------------------------------------------------

def test_end_to_end_scenario_a_india_swe_intern():
    """29. Scenario A: India-wide entry-level SWE search correctly isolates active vs expired/PM roles."""
    # Active SWE Intern -> Qualifies
    job_active = _make_test_job(
        "job-active-intern", "Software Engineer - Summer Intern",
        location="Bengaluru, India",
        description="Internship for students graduating in 2025/2026. Python/C++ skills required.",
        required_skills="python, c++",
        role_type="internship",
        is_active=True
    )
    # Expired Rubrik SWE Intern -> Historical
    job_expired_swe = _make_test_job(
        "job-exp-swe", "Software Engineer (CPD) - Winter Intern",
        location="Bengaluru, India",
        description="Winter intern role.",
        is_active=False
    )
    # Rubrik Project/Program Intern -> Excluded
    job_pm_intern = _make_test_job(
        "job-pm-intern", "ENG Project/Program - Intern",
        location="Bengaluru, India",
        description="Support project managers with milestone tracking.",
        is_active=True
    )

    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = [job_active, job_expired_swe, job_pm_intern]
    repo.get_employer.return_value = None

    ver_active = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")
    ver_expired = MagicMock(verification_status="EXPIRED", requisition_status="EXPIRED")
    ver_pm = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")

    def _get_ver(jid):
        if jid == "job-active-intern":
            return ver_active
        if jid == "job-exp-swe":
            return ver_expired
        return ver_pm

    repo.get_latest_verification.side_effect = _get_ver

    search_tool = JobSearchTool(repository=repo)
    results = search_tool.execute({"query": "software engineer intern in India"})

    assert len(results) == 1
    assert results[0]["job_id"] == "job-active-intern"
    assert results[0]["canonical_status"] == "ACTIVE"

    # Expired SWE intern is in historical postings
    assert any(h["job_id"] == "job-exp-swe" for h in results.historical_postings)
    # PM intern was excluded
    assert results.total_excluded >= 2


def test_end_to_end_scenario_b_bengaluru_python_backend():
    """30. Scenario B: Targeted Python backend search in Bengaluru returns honest 0 qualifying if none match."""
    # Job located in Hyderabad
    job_hyd = _make_test_job("job-hyd", "Python Backend Developer", location="Hyderabad, India", is_active=True)
    # Job in Bengaluru but is React Frontend
    job_blr_react = _make_test_job("job-blr-react", "Frontend React Developer", location="Bengaluru, India", is_active=True)

    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = [job_hyd, job_blr_react]
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")

    search_tool = JobSearchTool(repository=repo)
    results = search_tool.execute({"query": "Python backend developer in Bengaluru"})

    assert len(results) == 0
    assert results.total_qualifying == 0
    assert results.total_excluded == 2

    formatted, total, displayed = format_tool_result("job_search", results)
    assert "Qualifying Actionable Opportunities: 0 found" in formatted
    assert total == 0
    assert displayed == 0
