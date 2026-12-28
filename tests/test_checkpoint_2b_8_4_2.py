"""Acceptance and regression tests for Checkpoint 2B.8.4.2: Multi-Location Search Constraint Preservation.

Validates:
1. Bengaluru OR Hyderabad search matches both cities as CONFIRMED_MATCH; rejects other cities.
2. Bengaluru + Hyderabad + India-eligible remote search allows both cities and remote India.
3. Explicitly India-eligible remote jobs evaluate to REMOTE_CONFIRMED.
4. International-only remote jobs are excluded with INTERNATIONAL_MISMATCH.
5. Singular Hyderabad search remains strictly exclusive to Hyderabad.
6. Multiple requested cities survive query parsing, planning, and execution.
7. A later-mentioned city cannot overwrite previously extracted locations.
8. Database analyzed count differs accurately from qualifying count in formatted outputs.
9. Existing canonical status, seniority, and role classification filters remain strictly enforced.
10. Zero-result and optional-reference workflows remain stable with multi-location queries.
11. Optional read-only verification on the historical 23-record acceptance snapshot.
"""

from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock
import pytest

from amane.agent.career_tools import (
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
)
from amane.agent.executor import TaskExecutor
from amane.agent.formatters import format_tool_result, _format_job_search
from amane.agent.models import StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.tools import create_default_tool_registry
from amane.matching.relevance import (
    CareerSearchConstraints,
    SearchResultList,
    deduplicate_job_postings,
    evaluate_job_location,
    parse_career_constraints,
    score_job_relevance,
)
from amane.matching.status import CanonicalJobStatus
from amane.storage.career_repository import CareerRepository, JobPosting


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
    is_active: bool = True,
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
        is_active=is_active,
        discovered_at="2026-11-18T10:00:00Z",
        canonical_url=canonical_url or f"https://jobs.example.com/{job_id}",
    )
    object.__setattr__(job, "employer_name", employer_name)
    return job


# -----------------------------------------------------------------------------
# 1. Multi-Location Semantics & Query Parsing
# -----------------------------------------------------------------------------

def test_01_bengaluru_or_hyderabad_search():
    """1. Bengaluru OR Hyderabad search matches both cities as CONFIRMED_MATCH; rejects Delhi."""
    query = "Find entry-level software engineer jobs in Bengaluru or Hyderabad"
    constraints = parse_career_constraints(query)

    assert "bengaluru" in constraints.target_cities
    assert "hyderabad" in constraints.target_cities
    assert len(constraints.target_cities) == 2

    # Job in Bengaluru
    verdict_blr = evaluate_job_location("Bengaluru, Karnataka, India", constraints)
    assert verdict_blr.status == "CONFIRMED_MATCH"
    assert verdict_blr.is_hard_pass is True
    assert "Bengaluru" in verdict_blr.explanation

    # Job in Hyderabad
    verdict_hyd = evaluate_job_location("Hyderabad, Telangana, India", constraints)
    assert verdict_hyd.status == "CONFIRMED_MATCH"
    assert verdict_hyd.is_hard_pass is True
    assert "Hyderabad" in verdict_hyd.explanation

    # Job in Delhi (mismatch)
    verdict_del = evaluate_job_location("Delhi, India", constraints)
    assert verdict_del.status == "CITY_MISMATCH"
    assert verdict_del.is_hard_pass is False
    assert "Delhi" in verdict_del.explanation


def test_02_bengaluru_plus_hyderabad_plus_remote_search():
    """2. Bengaluru + Hyderabad + India-eligible remote search allows both cities and remote India."""
    query = (
        "Search my existing job database for all entry-level software engineering and backend developer "
        "opportunities in India, including Bengaluru, Hyderabad, and remote positions explicitly open to Indian candidates."
    )
    constraints = parse_career_constraints(query)

    assert constraints.target_cities == ["bengaluru", "hyderabad"]
    assert constraints.target_country == "india"
    assert constraints.allow_remote_india is True

    # Bengaluru onsite passes
    v_blr = evaluate_job_location("Bengaluru, India", constraints, work_mode="onsite")
    assert v_blr.status == "CONFIRMED_MATCH"
    assert v_blr.is_hard_pass is True

    # Hyderabad onsite passes
    v_hyd = evaluate_job_location("Hyderabad, India", constraints, work_mode="onsite")
    assert v_hyd.status == "CONFIRMED_MATCH"
    assert v_hyd.is_hard_pass is True

    # India remote passes
    v_rem = evaluate_job_location("Remote, India", constraints, work_mode="remote")
    assert v_rem.status == "REMOTE_CONFIRMED"
    assert v_rem.is_hard_pass is True


def test_03_explicitly_india_eligible_remote_jobs():
    """3. Explicitly India-eligible remote jobs evaluate to REMOTE_CONFIRMED."""
    constraints = parse_career_constraints("software engineer in Bengaluru, Hyderabad and remote")
    
    # 1. Location string explicitly states India
    v1 = evaluate_job_location("Remote - India", constraints, work_mode="remote")
    assert v1.status == "REMOTE_CONFIRMED"
    assert v1.is_hard_pass is True

    # 2. Description confirms open to candidates across India
    desc = "We are hiring remote software engineers across India. Must reside in India."
    v2 = evaluate_job_location("Remote", constraints, work_mode="remote", description=desc)
    assert v2.status == "REMOTE_CONFIRMED"
    assert v2.is_hard_pass is True


def test_04_international_only_remote_jobs_excluded():
    """4. International-only remote roles are excluded with INTERNATIONAL_MISMATCH."""
    constraints = parse_career_constraints("software engineer in Bengaluru, Hyderabad and remote")

    # US Remote
    v_us = evaluate_job_location("Remote, United States", constraints, work_mode="remote")
    assert v_us.status == "INTERNATIONAL_MISMATCH"
    assert v_us.is_hard_pass is False

    # Remote with US-only restriction in description
    desc_us = "This is a 100% remote role. US Only. You must reside in the US."
    v_us_desc = evaluate_job_location("Remote", constraints, work_mode="remote", description=desc_us)
    assert v_us_desc.status == "INTERNATIONAL_MISMATCH"
    assert v_us_desc.is_hard_pass is False


def test_05_singular_hyderabad_search_remains_exclusive():
    """5. Singular Hyderabad search remains strictly exclusive to Hyderabad."""
    query = "Find five entry-level Python backend developer jobs in Hyderabad"
    constraints = parse_career_constraints(query)

    assert constraints.target_cities == ["hyderabad"]
    assert constraints.target_city == "hyderabad"

    # Hyderabad matches
    v_hyd = evaluate_job_location("Hyderabad, India", constraints)
    assert v_hyd.status == "CONFIRMED_MATCH"
    assert v_hyd.is_hard_pass is True

    # Bengaluru fails with clear mismatch message
    v_blr = evaluate_job_location("Bengaluru, India", constraints)
    assert v_blr.status == "CITY_MISMATCH"
    assert v_blr.is_hard_pass is False
    assert "Located in Bengaluru, not Hyderabad" in v_blr.explanation


def test_06_multiple_requested_cities_survive_query_parsing_planning_execution():
    """6. Multiple requested cities survive query parsing, planning and execution."""
    job_blr = _make_dummy_job("j-blr", "Python Backend Developer", "Bengaluru, India", description="0-1 years of experience in Python backend development.", required_skills="python")
    job_hyd = _make_dummy_job("j-hyd", "Python Backend Developer", "Hyderabad, India", description="0-1 years of experience in Python backend development.", required_skills="python")

    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = [job_blr, job_hyd]
    repo.get_job_posting.side_effect = lambda jid: job_blr if jid == "j-blr" else job_hyd
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")

    registry = create_default_tool_registry(career_repository=repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search Python jobs in Bengaluru and Hyderabad",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search jobs",
                tool_name="job_search",
                arguments={"query": "entry-level Python developer in Bengaluru and Hyderabad", "limit": 5},
            ),
            TaskStep(
                id="step-2",
                title="Get details",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.job_ids"},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED

    search_data = result.step_results[0].data
    assert len(search_data) == 2
    found_ids = [j["job_id"] for j in search_data]
    assert "j-blr" in found_ids
    assert "j-hyd" in found_ids


def test_07_later_mentioned_city_cannot_overwrite_location_set():
    """7. A later-mentioned city cannot overwrite previously extracted locations."""
    # Test order: Bengaluru first, then Hyderabad
    q1 = "Search entry-level backend roles in Bengaluru, Hyderabad"
    c1 = parse_career_constraints(q1)
    assert c1.target_cities == ["bengaluru", "hyderabad"]

    # Test reverse order: Hyderabad first, then Bengaluru
    q2 = "Search entry-level backend roles in Hyderabad, Bengaluru"
    c2 = parse_career_constraints(q2)
    assert c2.target_cities == ["hyderabad", "bengaluru"]

    # In both cases, both cities are present and none is dropped
    assert "bengaluru" in c1.target_cities and "hyderabad" in c1.target_cities
    assert "bengaluru" in c2.target_cities and "hyderabad" in c2.target_cities


# -----------------------------------------------------------------------------
# 2. Separate Search Counts & Formatter Robustness
# -----------------------------------------------------------------------------

def test_08_database_analyzed_count_differs_from_qualifying_count():
    """8. Formatter displays separate counts for database analyzed and qualifying opportunities."""
    res_list = SearchResultList([])
    res_list.total_discovered = 23
    res_list.records_analyzed = 23
    res_list.matching_discovered = 23
    res_list.total_qualifying = 0
    res_list.qualifying_count = 0
    res_list.total_excluded = 23
    res_list.exclusion_reasons = {"Located in Delhi, not Bengaluru.": 5, "Senior position.": 18}
    res_list.search_criteria = {"raw_query": "Python jobs in Bengaluru"}

    formatted, total, disp = _format_job_search(res_list, start_index=0, limit=5)

    assert "Database Records Analyzed: 23" in formatted
    assert "Qualifying Active Opportunities: 0" in formatted or "Qualifying Opportunities: 0" in formatted
    assert "Excluded Postings: 23" in formatted
    assert "Postings Analyzed in Database: 23" in formatted


def test_09_existing_status_seniority_experience_filters_enforced():
    """9. Canonical status, seniority and role category filters remain strictly enforced."""
    # 1. Expired job in Bengaluru
    job_exp = _make_dummy_job("j-exp", "Software Engineer - Intern", "Bengaluru, India", is_active=False)
    ver_exp = MagicMock(verification_status="EXPIRED", requisition_status="EXPIRED")

    constraints = parse_career_constraints("entry-level software engineer in Bengaluru, Hyderabad")
    score_exp = score_job_relevance(job_exp, constraints, verification=ver_exp)
    assert score_exp["is_hard_pass"] is False
    assert "Position is not active (status: EXPIRED)." in score_exp["exclusion_reasons"]

    # 2. Senior job in Bengaluru
    job_sr = _make_dummy_job("j-sr", "Senior Software Engineer", "Bengaluru, India", description="8+ years of experience required.")
    ver_sr = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")
    score_sr = score_job_relevance(job_sr, constraints, verification=ver_sr)
    assert score_sr["is_hard_pass"] is False
    assert any("Senior position" in r or "experienced" in r for r in score_sr["exclusion_reasons"])

    # 3. Project manager intern in Bengaluru
    job_pm = _make_dummy_job("j-pm", "ENG Project/Program - Intern", "Bengaluru, India")
    ver_pm = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")
    score_pm = score_job_relevance(job_pm, constraints, verification=ver_pm)
    assert score_pm["is_hard_pass"] is False
    assert any("project/program management" in r for r in score_pm["exclusion_reasons"])


def test_10_existing_zero_result_and_optional_reference_workflows_stable():
    """10. Zero-result search with multi-location query completes cleanly with skipped verify step."""
    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = []
    repo.get_job_posting.return_value = None
    repo.get_employer.return_value = None

    registry = create_default_tool_registry(career_repository=repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search Python jobs in Bengaluru, Hyderabad",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(id="step-1", title="Search jobs", tool_name="job_search", arguments={"query": "Python jobs in Bengaluru, Hyderabad", "limit": 5}),
            TaskStep(id="step-2", title="Retrieve details", tool_name="job_get_details", arguments={"job_ids": "$prev.job_ids"}, depends_on=["step-1"]),
            TaskStep(id="step-3", title="Match against CV", tool_name="job_match", arguments={"job_ids": "$prev.job_ids", "explain": True}, depends_on=["step-2"]),
            TaskStep(id="step-4", title="Verify best match", tool_name="job_verify", arguments={"job_id": "$prev.job_match.best_match.job_id"}, depends_on=["step-3"]),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[3].data.get("skipped") is True
    assert plan.steps[3].status == StepStatus.SKIPPED


# -----------------------------------------------------------------------------
# 3. Read-Only Production Database Verification
# -----------------------------------------------------------------------------

def test_11_real_database_read_only_verification():
    """Run the historical 23-record acceptance scenario on an explicit snapshot."""
    configured_snapshot = os.environ.get("AMANE_CAREER_ACCEPTANCE_SNAPSHOT")
    if not configured_snapshot:
        pytest.skip("Requires an explicitly selected historical career database snapshot")
    snapshot = Path(configured_snapshot).resolve(strict=True)
    with closing(sqlite3.connect(f"{snapshot.as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        check_historical_career_snapshot(conn)


def check_historical_career_snapshot(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM job_postings")
    initial_count = cursor.fetchone()[0]

    assert initial_count == 23, f"Expected 23 records in database, found {initial_count}"

    repo = CareerRepository(conn)
    search_tool = JobSearchTool(repository=repo)

    user_query = (
        "Search my existing job database for all entry-level software engineering and backend developer "
        "opportunities in India, including Bengaluru, Hyderabad, and remote positions explicitly open to Indian candidates."
    )
    result = search_tool.execute({"query": user_query, "limit": 10})

    # 1. Count checks
    assert result.total_discovered == 23
    assert result.records_analyzed == 23

    # 2. Multi-location constraints preserved
    criteria = result.search_criteria
    assert "bengaluru" in criteria["target_cities"]
    assert "hyderabad" in criteria["target_cities"]
    assert criteria["target_country"] == "india"

    # 3. Bengaluru is NOT excluded as a location mismatch!
    qualifying_ids = [j["job_id"] for j in result]
    qualifying_titles = [j["title"] for j in result]

    # Sarvam Software Engineer - Model API Platform in Bengaluru must be identified as qualifying!
    sarvam_id = "5843f33f-bc89-4bf7-93eb-8025fc6cb2e1"
    assert sarvam_id in qualifying_ids, f"Sarvam Software Engineer should qualify; qualifying jobs: {qualifying_titles}"

    # 4. Expired Rubrik listings are preserved in historical section, not qualifying
    historical_ids = [h["job_id"] for h in result.historical_postings]
    rubrik_cpd_id = "032da64b-6720-43bc-b41c-490108214db4"
    assert rubrik_cpd_id in historical_ids

    # 5. Formatted output contains unambiguous counts
    formatted, _, _ = _format_job_search(result, start_index=0, limit=10)
    assert "Database Records Analyzed: 23" in formatted
    assert "Postings Analyzed in Database: 23" in formatted
    assert f"Qualifying Active Opportunities: {result.total_qualifying}" in formatted

    # 6. Database remains strictly unmodified
    cursor.execute("SELECT COUNT(*) FROM job_postings")
    final_count = cursor.fetchone()[0]
    assert final_count == initial_count == 23
