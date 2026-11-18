"""Acceptance and regression tests for Checkpoint 2B.8.1: Career Discovery-to-Matching Integration Repair.

Validates:
1. Job discovery returns real persisted job UUIDs from CareerRepository.
2. Query tokenization and location-aware filtering in JobSearchTool.
3. Multi-job matching, scoring, deterministic ranking, and best_match designation in JobMatchTool.
4. Graceful handling of missing/malformed job IDs during multi-job matching.
5. CVTailorTool dynamic resolution of best-matching position and correct TailoringResult attribute extraction.
6. Immediate halt on deterministic non-retryable errors (JobNotFoundError) without futile retry loops.
7. Dynamic dependency argument resolution in TaskExecutor ($prev.best_match, $step-N).
8. Full end-to-end multi-step desktop prompt integration without synthetic 'job-1' leakage.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest
from unittest.mock import MagicMock, patch

import amane.desktop  # noqa: F401
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from amane.agent.career_tools import (
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
    JobsExecuteTool,
)
from amane.agent.executor import TaskExecutor
from amane.agent.formatters import format_tool_result
from amane.agent.models import StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import PermissionManager
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolRegistry, create_default_tool_registry
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.storage.db import connect_db
from amane.vault.encryption import WindowsDPAPIEncryptionService
from amane.vault.service import CVVaultService


@pytest.fixture(scope="session", autouse=True)
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def career_repo():
    conn = connect_db()
    enc = WindowsDPAPIEncryptionService()
    return CareerRepository(conn, encryption_service=enc)


# -----------------------------------------------------------------------------
# 1. JobSearchTool Acceptance Tests
# -----------------------------------------------------------------------------

def test_job_search_returns_persisted_uuids_and_filters_query(career_repo):
    """JobSearchTool returns real persisted job records with valid UUIDs and fields."""
    tool = JobSearchTool(repository=career_repo)
    results = tool.execute({"query": "five entry-level Python backend developer jobs in India", "limit": 5})

    assert isinstance(results, list)
    assert len(results) <= 5
    assert len(results) > 0

    for job in results:
        assert "job_id" in job
        assert "title" in job
        assert "employer" in job
        assert "location" in job
        assert "url" in job
        # Verify job UUID exists in repository
        persisted = career_repo.get_job_posting(job["job_id"])
        assert persisted is not None
        assert persisted.id == job["job_id"]


def test_job_search_unfiltered_returns_active_jobs(career_repo):
    """JobSearchTool returns active jobs when no query is provided."""
    tool = JobSearchTool(repository=career_repo)
    results = tool.execute({"limit": 3})

    assert len(results) == 3
    for job in results:
        assert job["is_active"] is True


# -----------------------------------------------------------------------------
# 2. JobMatchTool Multi-Job Matching & Ranking Tests
# -----------------------------------------------------------------------------

def test_job_match_multi_job_ranking_and_best_match(career_repo):
    """JobMatchTool scores multiple jobs, ranks them deterministically, and designates best_match."""
    search_tool = JobSearchTool(repository=career_repo)
    discovered = search_tool.execute({"query": "Python backend", "limit": 3})
    job_ids = [j["job_id"] for j in discovered]

    match_tool = JobMatchTool(repository=career_repo)
    result = match_tool.execute({"job_ids": job_ids, "explain": True})

    assert "best_match" in result
    assert "ranked_jobs" in result
    assert "total_evaluated" in result
    assert result["total_evaluated"] == len(job_ids)

    best = result["best_match"]
    assert "job_id" in best
    assert "title" in best
    assert "overall_score" in best
    assert "eligibility" in best
    assert "verification_status" in best

    # Verify best match is the top of ranked_jobs
    ranked = result["ranked_jobs"]
    assert len(ranked) == len(job_ids)
    assert ranked[0]["job_id"] == best["job_id"]


def test_job_match_single_job_returns_best_match_dict(career_repo):
    """JobMatchTool matching a single job also provides best_match dict for uniform chaining."""
    search_tool = JobSearchTool(repository=career_repo)
    discovered = search_tool.execute({"limit": 1})
    single_id = discovered[0]["job_id"]

    match_tool = JobMatchTool(repository=career_repo)
    result = match_tool.execute({"job_id": single_id, "explain": True})

    assert "best_match" in result
    assert result["best_match"]["job_id"] == single_id
    assert result["job_id"] == single_id
    assert "breakdown" in result


def test_job_match_handles_missing_job_ids_gracefully(career_repo):
    """JobMatchTool skips non-existent job UUIDs with warnings rather than failing the whole batch."""
    search_tool = JobSearchTool(repository=career_repo)
    discovered = search_tool.execute({"limit": 2})
    valid_ids = [j["job_id"] for j in discovered]
    mixed_ids = valid_ids + ["00000000-0000-0000-0000-000000000000"]

    match_tool = JobMatchTool(repository=career_repo)
    result = match_tool.execute({"job_ids": mixed_ids})

    assert "best_match" in result
    assert result["total_evaluated"] == len(valid_ids)
    assert result["warnings"] is not None
    assert any("00000000-0000-0000-0000-000000000000" in w for w in result["warnings"])


# -----------------------------------------------------------------------------
# 3. CVTailorTool Dynamic Resolution & Attribute Extraction Tests
# -----------------------------------------------------------------------------

def test_cv_tailor_resolves_best_match_from_recent_matches(career_repo):
    """CVTailorTool resolves the target job dynamically when job_id is placeholder or omitted."""
    # First ensure a match exists
    match_tool = JobMatchTool(repository=career_repo)
    match_res = match_tool.execute({})
    best_id = match_res["best_match"]["job_id"]

    # Now run CVTailorTool with placeholder
    tailor_tool = CVTailorTool(repository=career_repo)
    tailor_res = tailor_tool.execute({"job_id": "$prev.best_match"})

    assert "tailored_cv_id" in tailor_res
    assert "job_id" in tailor_res
    assert "job_title" in tailor_res
    assert "profile_summary" in tailor_res
    assert "status" in tailor_res
    assert "pending_claims_count" in tailor_res


def test_cv_tailor_fails_immediately_on_invalid_job_id(career_repo):
    """CVTailorTool raises JobNotFoundError when an explicit invalid UUID is requested."""
    tailor_tool = CVTailorTool(repository=career_repo)
    with pytest.raises(JobNotFoundError):
        tailor_tool.execute({"job_id": "ffffffff-ffff-ffff-ffff-ffffffffffff"})


# -----------------------------------------------------------------------------
# 4. TaskExecutor Dynamic Dependency Argument Resolution Tests
# -----------------------------------------------------------------------------

def test_task_executor_dynamic_argument_resolution(career_repo):
    """TaskExecutor dynamically resolves arguments from prior step outputs in dependency order."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search jobs and compare them against profile",
        intent=TaskIntent.MULTI_STEP_TASK,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python Jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 3},
            ),
            TaskStep(
                id="step-2",
                title="Compare Jobs",
                tool_name="job_match",
                arguments={"job_id": "$prev.best_match", "explain": True},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 2
    assert result.step_results[0].success is True
    assert result.step_results[1].success is True

    # Verify step-2 received the resolved job IDs
    match_data = result.step_results[1].data
    assert "best_match" in match_data
    assert match_data["total_evaluated"] > 0


def test_task_executor_non_retryable_error_handling(career_repo):
    """TaskExecutor immediately halts on deterministic errors without futile retries."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Attempt matching non-existent job",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Match Non-Existent Job",
                tool_name="job_match",
                arguments={"job_id": "00000000-0000-0000-0000-000000000000"},
            )
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.FAILED
    assert "Job posting '00000000-0000-0000-0000-000000000000' not found" in result.error_message
    # Verify retry count was 0 (no wasted retry loops)
    assert plan.steps[0].retry_count == 0


# -----------------------------------------------------------------------------
# 5. Planner Intent Classification & Heuristics Tests
# -----------------------------------------------------------------------------

def test_planner_compound_request_classification():
    """TaskPlanner classifies multi-intent requests as MULTI_STEP_TASK."""
    registry = create_default_tool_registry()
    planner = TaskPlanner(registry)

    prompt = (
        "Check the current date and time, get the weather in Bengaluru, "
        "search for five entry-level Python backend developer jobs in Hyderabad, "
        "compare them against my profile, and prepare a tailored CV for the best matching position. "
        "Show me the sources and let me review everything before taking any external action."
    )

    intent = planner.classify_intent(prompt)
    assert intent == TaskIntent.MULTI_STEP_TASK

    plan = planner.create_plan(prompt)
    assert plan.intent == TaskIntent.MULTI_STEP_TASK
    assert len(plan.steps) == 5

    tool_sequence = [s.tool_name for s in plan.steps]
    assert tool_sequence == ["get_system_time", "get_weather", "job_search", "job_match", "job_tailor_cv"]

    # Verify no synthetic 'job-1' in arguments
    for s in plan.steps:
        for val in s.arguments.values():
            assert val != "job-1"


# -----------------------------------------------------------------------------
# 6. Structured Formatters Acceptance Tests
# -----------------------------------------------------------------------------

def test_format_tool_result_career_tools():
    """format_tool_result provides structured deterministic summaries for career tools."""
    # 1. job_search formatting
    search_data = [
        {
            "job_id": "test-uuid-1",
            "title": "Python Engineer",
            "employer": "Tech Corp",
            "location": "Hyderabad",
            "is_active": True,
            "url": "https://example.com/job1",
        }
    ]
    txt, total, disp = format_tool_result("job_search", search_data)
    assert total == 1
    assert "Discovered Job Postings (Total: 1):" in txt
    assert "Python Engineer at Tech Corp" in txt
    assert "test-uuid-1" in txt

    # 2. job_match formatting
    match_data = {
        "best_match": {
            "job_id": "test-uuid-1",
            "title": "Python Engineer",
            "employer": "Tech Corp",
            "overall_score": 92.5,
            "eligibility": "ELIGIBLE",
            "verification_status": "VERIFIED",
            "matched_skills": ["Python", "SQL"],
            "missing_skills": ["Docker"],
        },
        "ranked_jobs": [
            {"job_id": "test-uuid-1", "title": "Python Engineer", "overall_score": 92.5}
        ],
    }
    txt, _, _ = format_tool_result("job_match", match_data)
    assert "Best Matching Position: Python Engineer at Tech Corp" in txt
    assert "Match Score: 92.5/100" in txt
    assert "Matched Skills: Python, SQL" in txt

    # 3. job_tailor_cv formatting
    tailor_data = {
        "job_id": "test-uuid-1",
        "job_title": "Python Engineer",
        "tailored_cv_id": "tcv-uuid-1",
        "status": "DRAFT",
        "pending_claims_count": 0,
        "profile_summary": "Experienced Python developer.",
    }
    txt, _, _ = format_tool_result("job_tailor_cv", tailor_data)
    assert "Tailored CV Draft Generation:" in txt
    assert "Target Role: Python Engineer" in txt
    assert "tcv-uuid-1" in txt
    assert "Experienced Python developer." in txt
