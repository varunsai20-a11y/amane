"""Acceptance and regression tests for Checkpoint 2B.8.3: Career Search Relevance and Eligibility Repair.

Validates:
1. Hyderabad search: Location matching with confirmed Hyderabad posting (must pass).
2. Hyderabad search: Location matching with Bengaluru posting (must fail location filter with clear reason).
3. Hyderabad search: Location matching with India-wide unconfirmed posting (must mark LOCATION_UNCONFIRMED).
4. Hyderabad search: Location matching with US/Norway postings (must fail with INTERNATIONAL_MISMATCH).
5. Remote policy: Remote India posting matches India-wide or Indian city search when remote allowed.
6. Remote policy: Remote international posting rejected for India-specific search unless India eligibility confirmed.
7. Seniority evaluation: Junior / Entry-level / Intern posting marked ELIGIBLE.
8. Seniority evaluation: Senior / Lead / Staff posting marked NOT_ELIGIBLE (must fail entry-level filter).
9. Seniority evaluation: Posting with missing experience requirements marked UNKNOWN or POSSIBLY_ELIGIBLE with reason.
10. Technology relevance: Primary Python backend posting ranked higher than Node.js backend posting for Python backend search.
11. Technology relevance: Incidental Python mention scored lower than primary Python role.
12. Multi-factor scoring: Required skills score and preferred skills score calculated separately and transparently.
13. Hard eligibility: Job failing location filter cannot qualify regardless of high skill match score.
14. Hard eligibility: Job failing seniority filter cannot qualify regardless of high skill match score.
15. Deduplication: Duplicate postings with same employer, title, location, canonical URL collapsed to single entry.
16. Deduplication: Postings from same employer with same title but in different countries kept distinct.
17. Verification status: Postings marked VERIFIED, PARTIALLY_VERIFIED, and UNVERIFIED honestly without fabrication.
18. Verification honesty: Missing job descriptions reported honestly rather than hallucinated.
19. Honest result limits: Search requesting 5 jobs returns 0 qualifying jobs when 0 qualify in DB, with audit report.
20. Near matches: When 0 jobs qualify, near matches reported separately under non-qualifying section.
21. URL and ID preservation: All returned jobs preserve original canonical URL, source URL, and database UUID.
22. Dynamic references: End-to-end career workflow executes gracefully without errors when 0 jobs qualify.
23. Existing /jobs CLI commands continue to work without regression.
"""

from __future__ import annotations

import io
from pathlib import Path
import pytest
from unittest.mock import MagicMock

from amane.agent.career_tools import (
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
    JobsExecuteTool,
    register_career_tools,
)
from amane.agent.executor import TaskExecutor
from amane.agent.formatters import format_tool_result
from amane.agent.models import StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolRegistry, create_default_tool_registry
from amane.matching.relevance import (
    CareerSearchConstraints,
    SearchResultList,
    deduplicate_job_postings,
    evaluate_job_location,
    evaluate_job_seniority,
    evaluate_job_technology,
    parse_career_constraints,
    score_job_relevance,
)
from amane.storage.career_repository import CareerRepository, JobNotFoundError, JobPosting
from amane.storage.db import connect_db
from tests.fixtures.test_encryption import disposable_encryption


@pytest.fixture
def career_repo(monkeypatch):
    enc = disposable_encryption(monkeypatch)
    conn = connect_db(":memory:")
    try:
        repo = CareerRepository(conn, encryption_service=enc)
        for index in range(20):
            repo.create_job_posting(
                title=f"Entry-level Python Backend Developer ({index})",
                location="Bengaluru, India" if index % 2 == 0 else "India",
                work_mode="onsite",
                role_type="entry_level",
                description="Entry-level Python backend developer. No experience required.",
                required_skills="Python, SQL",
                source_platform="test",
                source_url=f"https://example.com/career-fixture-{index}",
            )
        yield repo
    finally:
        conn.close()


def _make_dummy_job(
    job_id: str,
    title: str,
    location: str,
    description: str = "",
    required_skills: str = "",
    preferred_skills: str = "",
    work_mode: str = "ONSITE",
    canonical_url: str = "",
    employer_id: str = "emp-1",
    employer_name: str = "Test Employer",
    role_type: str = "full_time",
) -> JobPosting:
    job = JobPosting(
        id=job_id,
        employer_id=employer_id,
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
        source_url=f"https://jobs.example.com/{job_id}",
        official_apply_url=None,
        is_active=True,
        discovered_at="2026-11-18T10:00:00Z",
        canonical_url=canonical_url or f"https://jobs.example.com/{job_id}",
    )
    object.__setattr__(job, "employer_name", employer_name)
    return job


# -----------------------------------------------------------------------------
# 1. Location Matching Criteria
# -----------------------------------------------------------------------------

def test_01_hyderabad_location_confirmed_pass():
    constraints = parse_career_constraints("Python backend developer in Hyderabad")
    assert constraints.target_city == "hyderabad"
    assert constraints.target_country == "india"

    verdict = evaluate_job_location("Hyderabad, Telangana, India", constraints)
    assert verdict.status == "CONFIRMED_MATCH"
    assert verdict.is_hard_pass is True
    assert "Confirmed Hyderabad" in verdict.explanation


def test_02_hyderabad_search_bengaluru_mismatch_fails():
    constraints = parse_career_constraints("Python backend developer in Hyderabad")
    verdict = evaluate_job_location("Bengaluru, Karnataka, India", constraints)
    assert verdict.status == "CITY_MISMATCH"
    assert verdict.is_hard_pass is False
    assert "Bengaluru" in verdict.explanation


def test_03_hyderabad_search_india_unconfirmed_fails_city_filter():
    constraints = parse_career_constraints("Python backend developer in Hyderabad")
    verdict = evaluate_job_location("India", constraints)
    assert verdict.status == "LOCATION_UNCONFIRMED"
    assert verdict.is_hard_pass is False
    assert "India-wide listing without confirmed city" in verdict.explanation


def test_04_hyderabad_search_international_mismatch_fails():
    constraints = parse_career_constraints("Python backend developer in Hyderabad")
    verdict_us = evaluate_job_location("United States", constraints)
    assert verdict_us.status == "INTERNATIONAL_MISMATCH"
    assert verdict_us.is_hard_pass is False

    verdict_norway = evaluate_job_location("Norway (Oslo)", constraints)
    assert verdict_norway.status == "INTERNATIONAL_MISMATCH"
    assert verdict_norway.is_hard_pass is False


def test_05_remote_india_matches_when_allowed():
    constraints = parse_career_constraints("Python developer in Hyderabad")
    constraints.allow_remote_india = True
    verdict = evaluate_job_location("Remote, India", constraints, work_mode="REMOTE")
    assert verdict.status == "REMOTE_CONFIRMED"
    assert verdict.is_hard_pass is True


def test_06_remote_international_rejected_for_india_search():
    constraints = parse_career_constraints("Python developer in India")
    verdict = evaluate_job_location("Remote, United States", constraints, work_mode="REMOTE")
    assert verdict.status == "INTERNATIONAL_MISMATCH"
    assert verdict.is_hard_pass is False


# -----------------------------------------------------------------------------
# 2. Seniority & Entry-Level Eligibility Criteria
# -----------------------------------------------------------------------------

def test_07_seniority_entry_level_and_intern_eligible():
    constraints = parse_career_constraints("entry-level Python developer")
    job1 = _make_dummy_job("j1", "Junior Python Backend Developer", "Hyderabad", "0-1 years of experience in Python.")
    verdict1 = evaluate_job_seniority(job1, constraints)
    assert verdict1.status == "ELIGIBLE"
    assert verdict1.is_hard_pass is True

    job2 = _make_dummy_job("j2", "Software Engineer - Winter Intern", "Hyderabad", "Summer intern for college students.", role_type="internship")
    verdict2 = evaluate_job_seniority(job2, constraints)
    assert verdict2.status == "ELIGIBLE"
    assert verdict2.is_hard_pass is True


def test_08_seniority_senior_posting_strictly_not_eligible():
    constraints = parse_career_constraints("entry-level Python developer")
    job1 = _make_dummy_job("j1", "Senior Software Engineer - Backend", "Hyderabad", "5+ years of Python experience required.")
    verdict1 = evaluate_job_seniority(job1, constraints)
    assert verdict1.status == "NOT_ELIGIBLE"
    assert verdict1.is_hard_pass is False

    job2 = _make_dummy_job("j2", "Lead Python Architect", "Hyderabad", "Minimum of 8 years of distributed systems.")
    verdict2 = evaluate_job_seniority(job2, constraints)
    assert verdict2.status == "NOT_ELIGIBLE"
    assert verdict2.is_hard_pass is False


def test_09_seniority_missing_experience_marked_possibly_eligible():
    constraints = parse_career_constraints("entry-level Python developer")
    job = _make_dummy_job(
        "j1",
        "Software Engineer (Backend)",
        "Hyderabad",
        "We are looking for a passionate software engineer to build web services in Python and Django.",
    )
    verdict = evaluate_job_seniority(job, constraints)
    assert verdict.status == "POSSIBLY_ELIGIBLE"
    assert verdict.is_hard_pass is True
    assert "Experience requirements unstated in posting with non-senior title" in verdict.explanation


# -----------------------------------------------------------------------------
# 3. Technology & Role Relevance Criteria
# -----------------------------------------------------------------------------

def test_10_technology_primary_python_outranks_node_js():
    constraints = parse_career_constraints("entry-level Python backend developer in India")
    job_python = _make_dummy_job("j-py", "Software Engineer, Backend (Python)", "India", "Build backend APIs using Python and FastAPI.", required_skills="Python, SQL")
    job_node = _make_dummy_job("j-node", "Software Engineer, Backend (Node.js)", "India", "Build backend services in Node.js and TypeScript.", required_skills="Node.js, TypeScript")

    v_py = evaluate_job_technology(job_python, constraints)
    v_node = evaluate_job_technology(job_node, constraints)

    assert v_py.category == "PRIMARY_MATCH"
    assert v_py.relevance_score == 1.0
    assert v_node.category == "DIFFERENT_PRIMARY"
    assert v_node.relevance_score < 0.3

    score_py = score_job_relevance(job_python, constraints)
    score_node = score_job_relevance(job_node, constraints)
    assert score_py["overall_score"] > score_node["overall_score"]
    assert score_py["role_tech_score"] == 30.0
    assert score_node["role_tech_score"] < 10.0


def test_11_incidental_python_mention_scores_lower():
    constraints = parse_career_constraints("Python backend developer")
    job_frontend = _make_dummy_job(
        "j-fe",
        "Software Engineer, Frontend (React)",
        "Hyderabad",
        "Design React interfaces. Some backend teams use Python or Go.",
        required_skills="React, TypeScript",
    )
    v_fe = evaluate_job_technology(job_frontend, constraints)
    assert v_fe.category in ("INCIDENTAL_MATCH", "ROLE_MISMATCH")
    assert v_fe.relevance_score <= 0.3


# -----------------------------------------------------------------------------
# 4. Multi-Factor Scoring & Hard Eligibility Criteria
# -----------------------------------------------------------------------------

def test_12_required_and_preferred_skills_scored_separately():
    constraints = parse_career_constraints("Python developer")
    job = _make_dummy_job(
        "j1",
        "Python Engineer",
        "Hyderabad",
        "Develop cloud services.",
        required_skills="Python, SQL, Docker",
        preferred_skills="Kubernetes, AWS",
    )
    cv_skills = {"python", "sql", "aws"}
    score = score_job_relevance(job, constraints, cv_skills=cv_skills)

    assert "required_skills_score" in score
    assert "preferred_skills_score" in score
    assert score["matched_required_skills"] == ["python", "sql"]
    assert score["matched_preferred_skills"] == ["aws"]
    assert score["required_coverage"] == round(2 / 3, 2)
    assert score["preferred_coverage"] == 0.5


def test_13_hard_eligibility_location_cannot_be_overridden_by_skills():
    constraints = parse_career_constraints("Python developer in Hyderabad")
    job = _make_dummy_job(
        "j-norway",
        "Python Engineer",
        "Norway (Oslo)",
        "Python microservices.",
        required_skills="Python, SQL, Docker, AWS",
    )
    cv_skills = {"python", "sql", "docker", "aws"}
    score = score_job_relevance(job, constraints, cv_skills=cv_skills)

    assert score["location_verdict"] == "INTERNATIONAL_MISMATCH"
    assert score["is_hard_pass"] is False
    assert any("International location" in r for r in score["exclusion_reasons"])


def test_14_hard_eligibility_seniority_cannot_be_overridden_by_skills():
    constraints = parse_career_constraints("entry-level Python developer")
    job = _make_dummy_job(
        "j-senior",
        "Senior Python Engineer",
        "Hyderabad",
        "Minimum of 8 years of experience building Python platforms.",
        required_skills="Python, SQL, Docker",
    )
    cv_skills = {"python", "sql", "docker"}
    score = score_job_relevance(job, constraints, cv_skills=cv_skills)

    assert score["seniority_verdict"] == "NOT_ELIGIBLE"
    assert score["is_hard_pass"] is False
    assert any("Senior position" in r for r in score["exclusion_reasons"])


# -----------------------------------------------------------------------------
# 5. Deduplication Criteria
# -----------------------------------------------------------------------------

def test_15_deduplication_collapses_duplicates():
    j1 = _make_dummy_job("uuid-1", "Python Engineer", "Hyderabad", canonical_url="https://example.com/job")
    j2 = _make_dummy_job("uuid-2", "Python Engineer", "Hyderabad", canonical_url="https://example.com/job?src=linkedin")
    unique = deduplicate_job_postings([j1, j2])
    assert len(unique) == 1
    assert unique[0].id == "uuid-1"


def test_16_deduplication_preserves_distinct_country_postings():
    j_india = _make_dummy_job("uuid-in", "Software Engineer, Backend (Python)", "India", canonical_url="https://example.com/job-py-in")
    j_us = _make_dummy_job("uuid-us", "Software Engineer, Backend (Python)", "United States", canonical_url="https://example.com/job-py-us")
    unique = deduplicate_job_postings([j_india, j_us])
    assert len(unique) == 2
    locs = {j.location for j in unique}
    assert "India" in locs
    assert "United States" in locs


# -----------------------------------------------------------------------------
# 6. Verification & Honesty Criteria
# -----------------------------------------------------------------------------

def test_17_verification_status_honestly_preserved():
    j = _make_dummy_job("uuid-v", "Backend Developer", "Hyderabad")
    tool = JobDetailTool(repository=MagicMock(
        get_job_posting=lambda jid: j,
        get_employer=lambda eid: None,
        get_latest_verification=lambda jid: MagicMock(verification_status="PARTIALLY_VERIFIED", verified_at="2026-11-18T10:00:00Z"),
    ))
    res = tool.execute({"job_id": "uuid-v"})
    assert res["verification_status"] == "PARTIALLY_VERIFIED"


def test_18_missing_description_not_hallucinated():
    j = _make_dummy_job("uuid-nodesc", "Backend Developer", "Hyderabad", description="")
    tool = JobDetailTool(repository=MagicMock(
        get_job_posting=lambda jid: j,
        get_employer=lambda eid: None,
        get_latest_verification=lambda jid: None,
    ))
    res = tool.execute({"job_id": "uuid-nodesc"})
    assert res["description"] == ""
    txt, _, _ = format_tool_result("job_get_details", res)
    assert "Description:" not in txt


# -----------------------------------------------------------------------------
# 7. Honest Result Limits & Near Matches
# -----------------------------------------------------------------------------

def test_19_honest_result_limits_and_audit_report(career_repo):
    """When searching for Hyderabad entry-level Python developer, 0 qualify in current database."""
    tool = JobSearchTool(repository=career_repo)
    results = tool.execute({"query": "five entry-level Python backend developer jobs in Hyderabad", "limit": 5})

    assert isinstance(results, SearchResultList)
    assert len(results) == 0
    assert results.total_qualifying == 0
    assert results.total_discovered >= 20
    assert results.total_excluded == results.total_discovered
    assert len(results.exclusion_reasons) > 0

    txt, total, disp = format_tool_result("job_search", results)
    assert total == 0
    assert disp == 0
    assert "Discovered Job Postings (Total: 0):" in txt
    assert "Postings Analyzed in Database:" in txt
    assert "Qualifying Postings: 0" in txt
    assert "Excluded Postings:" in txt
    assert "Exclusion Breakdown:" in txt


def test_20_near_matches_reported_separately(career_repo):
    """Near matches (e.g. Bangalore or India-wide positions) are displayed under dedicated non-qualifying section."""
    tool = JobSearchTool(repository=career_repo)
    results = tool.execute({"query": "five entry-level Python backend developer jobs in Hyderabad", "limit": 5})

    assert len(results.near_matches) > 0
    txt, _, _ = format_tool_result("job_search", results)
    assert "Near Matches (Non-Qualifying / For Reference Only):" in txt
    assert "Exclusion:" in txt


# -----------------------------------------------------------------------------
# 8. Preservation of Original URLs and IDs
# -----------------------------------------------------------------------------

def test_21_canonical_urls_and_uuids_preserved(career_repo):
    tool = JobSearchTool(repository=career_repo)
    results = tool.execute({"query": "Python developer in India", "limit": 5})

    for job in results:
        assert "job_id" in job
        assert len(job["job_id"]) == 36
        assert "url" in job
        persisted = career_repo.get_job_posting(job["job_id"])
        assert persisted is not None
        assert job["url"] == (persisted.canonical_url or persisted.source_url or "")


# -----------------------------------------------------------------------------
# 9. Dynamic References & End-to-End Workflow with 0 Qualifying Jobs
# -----------------------------------------------------------------------------

def test_22_end_to_end_career_workflow_graceful_completion_zero_qualifying(career_repo):
    """Career workflow executes cleanly without reference resolution errors when 0 jobs qualify."""
    prompt = (
        "Find five entry-level Python backend developer jobs in Hyderabad. "
        "Retrieve their actual job details, compare all qualifying jobs against my existing Master CV, "
        "rank them by relevance, explain why each job matches or fails to match my profile, "
        "and identify the best match. Show original job URLs. Do not tailor or submit anything."
    )

    registry = create_default_tool_registry()
    register_career_tools(registry, repository=career_repo)
    planner = TaskPlanner(tool_registry=registry)
    plan = planner.create_plan(prompt)

    assert plan.intent in (TaskIntent.CAREER_WORKFLOW, TaskIntent.MULTI_STEP_TASK)
    tool_names = [s.tool_name for s in plan.steps]
    assert tool_names == ["job_search", "job_get_details", "job_match"]
    assert "job_tailor_cv" not in tool_names

    perms = PermissionManager()
    executor = TaskExecutor(tool_registry=registry, permission_manager=perms)
    exec_result = executor.execute_plan(plan)

    assert exec_result.status == TaskStatus.COMPLETED
    assert len(exec_result.step_results) == 3

    # Step 1: job_search -> 0 qualifying results
    s1 = exec_result.step_results[0]
    assert s1.success is True
    assert len(s1.data) == 0

    # Step 2: job_get_details -> 0 retrieved, graceful message
    s2 = exec_result.step_results[1]
    assert s2.success is True
    assert s2.data.get("total_retrieved") == 0

    # Step 3: job_match -> 0 evaluated, graceful message
    s3 = exec_result.step_results[2]
    assert s3.success is True
    assert s3.data.get("total_evaluated") == 0


# -----------------------------------------------------------------------------
# 10. CLI Command Compatibility
# -----------------------------------------------------------------------------

def test_23_jobs_cli_compatibility(career_repo):
    tool = JobsExecuteTool(repository=career_repo)
    res = tool.execute({"command": "matches"})
    assert res["success"] is True
    assert "output" in res
