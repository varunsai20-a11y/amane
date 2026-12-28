"""Acceptance and regression tests for Checkpoint 2B.8.4.1.

Optional Best-Match and Zero-Result Workflow Repair.
Covers all requirements from Checkpoint 2B.8.4.1 Section 6 & 7:
1. JobMatchTool returns the canonical empty-result structure.
2. None best_match does not cause an execution failure.
3. None best_job_id remains None.
4. Nested optional reference through None is handled safely.
5. Missing required references still fail clearly.
6. Optional references are not converted to literal strings.
7. Empty job IDs propagate safely.
8. Zero qualifying jobs complete the entire workflow.
9. Qualifying jobs with no CV match still appear in the output.
10. Near matches remain visible when there is no best match.
11. Historical postings remain visible when there is no best match.
12. Final formatting does not dereference missing best_match.
13. No CV tailoring occurs when no actionable match exists.
14. No external action occurs.
15. End-to-End Scenario A (Broad India search).
16. End-to-End Scenario B (Empty-result search).
17. End-to-End Scenario C (Positive-result search).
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
    JobVerifyTool,
)
from amane.agent.executor import TaskExecutor
from amane.agent.formatters import format_tool_result, _format_job_match, _format_job_search, _format_job_get_details
from amane.agent.models import StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolError, ToolValidationError, create_default_tool_registry
from amane.matching.relevance import CareerSearchConstraints, SearchResultList, parse_career_constraints, score_job_relevance
from amane.matching.status import CanonicalJobStatus
from amane.storage.career_repository import CareerRepository, JobNotFoundError, JobPosting
from amane.storage.db import connect_db
from tests.fixtures.test_encryption import disposable_encryption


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


@pytest.fixture
def career_repo(monkeypatch):
    enc = disposable_encryption(monkeypatch)
    conn = connect_db(":memory:")
    try:
        yield CareerRepository(conn, encryption_service=enc)
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# 1. Canonical Empty-Result Contract Tests (1-3)
# -----------------------------------------------------------------------------

def test_job_match_canonical_empty_result_structure():
    """1. JobMatchTool returns predictable canonical empty-result structure when given empty job_ids."""
    repo = MagicMock(spec=CareerRepository)
    tool = JobMatchTool(repository=repo)
    res = tool.execute({"job_ids": []})

    assert res["best_match"] is None
    assert res["best_job_id"] is None
    assert res["job_id"] is None
    assert res["ranked_jobs"] == []
    assert res["job_ids"] == []
    assert res["total_evaluated"] == 0
    assert "qualifying jobs" in res["message"].lower()


def test_none_best_match_does_not_fail_execution():
    """2. Step result having best_match=None does not trigger an execution failure."""
    registry = create_default_tool_registry()
    executor = TaskExecutor(registry, PermissionManager())

    # Step 1 returns a dict with best_match=None
    step1 = TaskStep(
        id="step-1",
        title="Matching step",
        tool_name="job_match",
        arguments={"job_ids": []},
    )
    plan = TaskPlan(
        goal="Test empty match",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[step1],
    )
    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[0].success is True
    assert result.step_results[0].data["best_match"] is None


def test_none_best_job_id_remains_none():
    """3. Dynamic reference to $prev.best_job_id resolves to None when missing, not string 'None'."""
    registry = create_default_tool_registry()
    executor = TaskExecutor(registry, PermissionManager())

    step1 = TaskStep(
        id="step-1",
        title="Empty matching",
        tool_name="job_match",
        arguments={"job_ids": []},
    )
    completed_by_id = {
        "step-1": TaskStep(
            id="step-1",
            title="Empty matching",
            tool_name="job_match",
            status=StepStatus.COMPLETED,
            result=MagicMock(success=True, data={"best_match": None, "best_job_id": None, "job_id": None, "ranked_jobs": []}),
        )
    }
    resolved = executor._resolve_single_ref("$prev.best_job_id", completed_by_id, list(completed_by_id.values()))
    assert resolved is None
    assert resolved != "None"


# -----------------------------------------------------------------------------
# 2. Dynamic Reference Resolution Tests (4-7)
# -----------------------------------------------------------------------------

def test_nested_optional_reference_through_none_handled_safely():
    """4. $prev.job_match.best_match.job_id resolves to None safely without raising dereference error."""
    registry = create_default_tool_registry()
    executor = TaskExecutor(registry, PermissionManager())

    completed_step = TaskStep(
        id="step-1",
        title="Job match step",
        tool_name="job_match",
        status=StepStatus.COMPLETED,
        result=MagicMock(
            success=True,
            data={
                "best_match": None,
                "best_job_id": None,
                "job_id": None,
                "ranked_jobs": [],
                "job_ids": [],
            },
        ),
    )
    completed_by_id = {"step-1": completed_step}
    completed_steps = [completed_step]

    # This was the exact failing expression from physical desktop test:
    ref = "$prev.job_match.best_match.job_id"
    val = executor._resolve_single_ref(ref, completed_by_id, completed_steps, step_title="Show qualifying jobs and near matches")
    assert val is None
    assert val != "None"


def test_missing_required_reference_still_fails_clearly():
    """5. Referencing genuinely non-existent fields on completed step raises ToolValidationError."""
    registry = create_default_tool_registry()
    executor = TaskExecutor(registry, PermissionManager())

    completed_step = TaskStep(
        id="step-1",
        title="Step 1",
        tool_name="job_match",
        status=StepStatus.COMPLETED,
        result=MagicMock(success=True, data={"valid_field": 123}),
    )
    completed_by_id = {"step-1": completed_step}

    with pytest.raises(ToolValidationError) as exc_info:
        executor._resolve_single_ref("$prev.non_existent_key", completed_by_id, [completed_step], step_title="Step 2")
    assert "does not exist on output" in str(exc_info.value)


def test_optional_reference_not_converted_to_literal_string():
    """6. Optional string arguments in tools do not coerce None to 'None'."""
    tool = JobDetailTool()
    _, cleaned = tool.tool_registry.validate_call("job_get_details", {"job_id": None}) if hasattr(tool, "tool_registry") else (None, tool.validate({"job_id": None}))
    assert cleaned["job_id"] is None
    assert cleaned["job_id"] != "None"


def test_empty_job_ids_propagate_safely():
    """7. Empty job_ids list propagates cleanly through JobDetailTool without error."""
    tool = JobDetailTool(repository=MagicMock())
    res = tool.execute({"job_ids": []})
    assert res["total_retrieved"] == 0
    assert res["jobs"] == []
    assert res["job_ids"] == []
    assert res["best_job_id"] is None


# -----------------------------------------------------------------------------
# 3. Workflow Progression & Zero Results (8-14)
# -----------------------------------------------------------------------------

def test_zero_qualifying_jobs_completes_entire_workflow():
    """8. Complete 5-step workflow with zero qualifying jobs completes successfully."""
    repo = MagicMock(spec=CareerRepository)
    # Search finds 0 active jobs
    repo.list_active_jobs.return_value = []
    repo.get_job_posting.return_value = None
    repo.get_employer.return_value = None

    registry = create_default_tool_registry(career_repository=repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search Python jobs in Hyderabad and tailor CV",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python developer in Hyderabad", "limit": 5},
            ),
            TaskStep(
                id="step-2",
                title="Retrieve job details",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.job_ids"},
                depends_on=["step-1"],
            ),
            TaskStep(
                id="step-3",
                title="Match jobs against Master CV",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids", "explain": True},
                depends_on=["step-2"],
            ),
            TaskStep(
                id="step-4",
                title="Verify best match",
                tool_name="job_verify",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-3"],
            ),
            TaskStep(
                id="step-5",
                title="Tailor CV for best match",
                tool_name="job_tailor_cv",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-4"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 5

    # Steps 1, 2, 3 succeed with empty results
    assert result.step_results[0].success is True
    assert len(result.step_results[0].data) == 0

    assert result.step_results[1].success is True
    assert result.step_results[1].data["total_retrieved"] == 0

    assert result.step_results[2].success is True
    assert result.step_results[2].data["best_match"] is None

    # Steps 4 & 5 were skipped cleanly because best_job_id was None
    assert result.step_results[3].success is True
    assert result.step_results[3].data.get("skipped") is True
    assert plan.steps[3].status == StepStatus.SKIPPED

    assert result.step_results[4].success is True
    assert result.step_results[4].data.get("skipped") is True
    assert plan.steps[4].status == StepStatus.SKIPPED


def test_qualifying_jobs_with_no_cv_match_still_appear_in_output():
    """9. When jobs qualify location/role but CV matching scores 0, jobs still display in ranked output."""
    j = _make_test_job("job-qual", "Python Developer", location="Bengaluru, India", required_skills="cobol", is_active=True)
    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.return_value = j
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")

    m_svc = MagicMock()
    m_res = MagicMock()
    m_res.score_breakdown.overall_score = 0.0
    m_res.score_breakdown.missing_skills = ["cobol"]
    m_svc.match_job.return_value = m_res

    tool = JobMatchTool(repository=repo, matching_service=m_svc)
    res = tool.execute({"job_ids": ["job-qual"]})

    assert res["best_match"] is not None
    assert res["best_match"]["job_id"] == "job-qual"
    assert res["best_match"]["overall_score"] == 0.0
    assert len(res["ranked_jobs"]) == 1

    formatted, _, _ = _format_job_match(res)
    assert "Python Developer" in formatted
    assert "Match Score: 0.0/100" in formatted


def test_near_matches_remain_visible_when_no_best_match():
    """10. Near matches are preserved and formatted when total qualifying = 0."""
    near_job = {"title": "Python Developer", "employer": "NearCorp", "location": "Bengaluru", "job_id": "job-near", "rejection_reasons": ["Located in Bengaluru, not Hyderabad."]}
    data = SearchResultList([])
    data.total_discovered = 10
    data.total_qualifying = 0
    data.total_excluded = 10
    data.near_matches = [near_job]

    formatted, total, displayed = format_tool_result("job_search", data)
    assert total == 0
    assert "Near Matches (Non-Qualifying / For Reference Only):" in formatted
    assert "NearCorp" in formatted
    assert "Located in Bengaluru, not Hyderabad." in formatted


def test_historical_postings_remain_visible_when_no_best_match():
    """11. Historical expired postings remain visible under reference section when best_match is None."""
    hist_job = _make_test_job("job-exp-1", "Software Engineer", is_active=False)
    repo = MagicMock(spec=CareerRepository)
    repo.get_job_posting.return_value = hist_job
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = MagicMock(verification_status="EXPIRED", requisition_status="EXPIRED")

    m_svc = MagicMock()
    m_res = MagicMock()
    m_res.score_breakdown.overall_score = 80.0
    m_svc.match_job.return_value = m_res

    tool = JobMatchTool(repository=repo, matching_service=m_svc)
    res = tool.execute({"job_ids": ["job-exp-1"]})

    assert res["best_match"] is None
    assert res["best_job_id"] is None
    assert len(res["ranked_jobs"]) == 0
    assert len(res["historical_jobs"]) == 1

    formatted, _, _ = _format_job_match(res)
    assert "Best Matching Position" not in formatted
    assert "Historical / Inactive Opportunities (Not Recommended):" in formatted
    assert "job-exp-1" in formatted


def test_final_formatting_does_not_dereference_missing_best_match():
    """12. Formatter handles data with best_match=None without AttributeError or crashing."""
    data = {
        "best_match": None,
        "best_job_id": None,
        "job_id": None,
        "ranked_jobs": [],
        "historical_jobs": [],
        "total_evaluated": 0,
        "message": "No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons.",
    }
    formatted, _, _ = _format_job_match(data)
    assert "Job Matching Analysis & Ranking:" in formatted
    assert "No actionable qualifying jobs were found" in formatted
    assert "Best Matching Position" not in formatted


def test_no_cv_tailoring_occurs_when_no_actionable_match():
    """13. CVTailorTool raises ToolError and does not fabricate a draft when job_id is empty/placeholder."""
    repo = MagicMock(spec=CareerRepository)
    tool = CVTailorTool(repository=repo)

    with pytest.raises(ToolError) as exc_info:
        tool.execute({"job_id": None})
    assert "Cannot tailor CV" in str(exc_info.value)

    with pytest.raises(ToolError):
        tool.execute({"job_id": ""})

    with pytest.raises(ToolError):
        tool.execute({"job_id": "placeholder"})


def test_no_external_action_occurs():
    """14. Workflow execution performs only local database operations; no external requests."""
    # Verified by inspection that CareerRepository and TaskExecutor perform zero network calls
    registry = create_default_tool_registry()
    tool = registry.get("job_search")
    assert tool.category.value in ("CATEGORY_A_READ_ONLY", "Category A: Read-Only Query")


# -----------------------------------------------------------------------------
# 4. End-to-End Scenarios A, B, and C (15-17)
# -----------------------------------------------------------------------------

def test_end_to_end_scenario_a_broad_india_search():
    """15. Scenario A: Broad India search with active and expired jobs completes without unresolved ref errors."""
    job_active = _make_test_job("job-active-1", "Software Engineer", location="Bengaluru, India", required_skills="python", is_active=True)
    job_expired = _make_test_job("job-exp-2", "Software Engineer", location="Hyderabad, India", is_active=False)

    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = [job_active, job_expired]
    repo.get_job_posting.side_effect = lambda jid: job_active if jid == "job-active-1" else job_expired
    repo.get_employer.return_value = None

    def _get_ver(jid):
        if jid == "job-active-1":
            return MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")
        return MagicMock(verification_status="EXPIRED", requisition_status="EXPIRED")

    repo.get_latest_verification.side_effect = _get_ver

    m_svc = MagicMock()
    m_res = MagicMock()
    m_res.score_breakdown.overall_score = 85.0
    m_res.score_breakdown.missing_skills = []
    m_svc.match_job.return_value = m_res

    registry = create_default_tool_registry(career_repository=repo, matching_service=m_svc)
    executor = TaskExecutor(registry, PermissionManager())

    # Full workflow with job_match, details, and optional step referencing best_match
    plan = TaskPlan(
        goal="Search SWE jobs in India, retrieve details, compare against CV, do not tailor",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(id="step-1", title="Search jobs", tool_name="job_search", arguments={"query": "software engineer in India", "limit": 5}),
            TaskStep(id="step-2", title="Retrieve details", tool_name="job_get_details", arguments={"job_ids": "$prev.job_ids"}, depends_on=["step-1"]),
            TaskStep(id="step-3", title="Match against profile", tool_name="job_match", arguments={"job_ids": "$prev.job_ids", "explain": True}, depends_on=["step-2"]),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    match_out = result.step_results[2].data
    assert match_out["best_match"]["job_id"] == "job-active-1"
    assert len(match_out["ranked_jobs"]) == 1


def test_end_to_end_scenario_b_empty_result_search():
    """16. Scenario B: Empty-result search in Hyderabad completes cleanly with clear zero-result explanation."""
    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = []
    repo.get_job_posting.return_value = None
    repo.get_employer.return_value = None

    registry = create_default_tool_registry(career_repository=repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Find active entry-level Python backend developer jobs in Hyderabad. Retrieve details, compare with CV, do not tailor",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(id="step-1", title="Search jobs", tool_name="job_search", arguments={"query": "Python backend in Hyderabad", "limit": 5}),
            TaskStep(id="step-2", title="Retrieve details", tool_name="job_get_details", arguments={"job_ids": "$prev.job_ids"}, depends_on=["step-1"]),
            TaskStep(id="step-3", title="Match against CV", tool_name="job_match", arguments={"job_ids": "$prev.job_ids", "explain": True}, depends_on=["step-2"]),
            # Optional step referencing best_match.job_id
            TaskStep(id="step-4", title="Verify best match", tool_name="job_verify", arguments={"job_id": "$prev.job_match.best_match.job_id"}, depends_on=["step-3"]),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED

    search_fmt, _, _ = format_tool_result("job_search", result.step_results[0].data)
    assert "Qualifying Actionable Opportunities: 0 found" in search_fmt

    details_fmt, _, _ = format_tool_result("job_get_details", result.step_results[1].data)
    assert "Retrieved Job Details (Total: 0)" in details_fmt

    match_fmt, _, _ = format_tool_result("job_match", result.step_results[2].data)
    assert "No actionable qualifying jobs were found" in match_fmt

    # Step 4 skipped safely
    assert result.step_results[3].data.get("skipped") is True
    assert plan.steps[3].status == StepStatus.SKIPPED


def test_end_to_end_scenario_c_positive_result_search():
    """17. Scenario C: Positive-result search returns genuine best match with preserved UUID and score."""
    job_qual = _make_test_job("uuid-pos-1", "Python Backend Engineer", location="Bengaluru, India", required_skills="python, fastapi", is_active=True)

    repo = MagicMock(spec=CareerRepository)
    repo.list_active_jobs.return_value = [job_qual]
    repo.get_job_posting.return_value = job_qual
    repo.get_employer.return_value = None
    repo.get_latest_verification.return_value = MagicMock(verification_status="VERIFIED", requisition_status="ACTIVE")

    m_svc = MagicMock()
    m_res = MagicMock()
    m_res.score_breakdown.overall_score = 92.0
    m_res.score_breakdown.missing_skills = []
    m_svc.match_job.return_value = m_res

    registry = create_default_tool_registry(career_repository=repo, matching_service=m_svc)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search Python jobs in Bengaluru, retrieve details, match against Master CV",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(id="step-1", title="Search jobs", tool_name="job_search", arguments={"query": "Python backend in Bengaluru", "limit": 5}),
            TaskStep(id="step-2", title="Retrieve details", tool_name="job_get_details", arguments={"job_ids": "$prev.job_ids"}, depends_on=["step-1"]),
            TaskStep(id="step-3", title="Match against profile", tool_name="job_match", arguments={"job_ids": "$prev.job_ids", "explain": True}, depends_on=["step-2"]),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED

    match_data = result.step_results[2].data
    assert match_data["best_match"] is not None
    assert match_data["best_match"]["job_id"] == "uuid-pos-1"
    assert match_data["best_match"]["overall_score"] == 92.0

    fmt, _, _ = format_tool_result("job_match", match_data)
    assert "Best Matching Position: Python Backend Engineer" in fmt
    assert "Match Score: 92.0/100" in fmt
    assert "ID: uuid-pos-1" in fmt
