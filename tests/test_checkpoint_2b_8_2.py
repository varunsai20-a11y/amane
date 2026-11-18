"""Acceptance and regression tests for Checkpoint 2B.8.2: Repair Unresolved Career Workflow References.

Validates:
1. JobSearchTool returns actual persisted job IDs from SQLite.
2. Multiple discovered job IDs reach JobMatchTool dynamically via $prev.job_ids.
3. JobMatchTool returns valid best-match object and best_job_id scalar reference.
4. TaskExecutor resolves actual best_job_id for CVTailorTool.
5. Nested and list dynamic references resolve correctly (e.g. ["$prev.job_ids"], string templates).
6. Unknown or unresolvable references strictly fail before tool invocation with ToolValidationError (0 retries).
7. Literal strings that resemble job IDs remain valid when explicitly supplied.
8. Complete career workflow executes without synthetic placeholders ($prev.best_job_id, job-1).
"""

from __future__ import annotations

import pytest

from amane.agent.career_tools import (
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
)
from amane.agent.executor import TaskExecutor
from amane.agent.models import StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.tools import ToolValidationError, create_default_tool_registry
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.storage.db import connect_db
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def career_repo():
    conn = connect_db()
    enc = WindowsDPAPIEncryptionService()
    return CareerRepository(conn, encryption_service=enc)


# -----------------------------------------------------------------------------
# 1. Job search returns actual persisted job IDs
# -----------------------------------------------------------------------------

def test_job_search_returns_actual_persisted_job_ids(career_repo):
    """JobSearchTool returns genuine persisted job UUIDs from SQLite."""
    search_tool = JobSearchTool(repository=career_repo)
    results = search_tool.execute({"query": "Python", "limit": 5})

    assert isinstance(results, list)
    assert len(results) > 0

    for job in results:
        jid = job.get("job_id")
        assert jid is not None
        assert not jid.startswith("$")
        assert jid != "job-1"

        # Verify UUID exists in SQLite database
        persisted = career_repo.get_job_posting(jid)
        assert persisted is not None
        assert persisted.id == jid


# -----------------------------------------------------------------------------
# 2. Multiple discovered job IDs reach JobMatchTool
# -----------------------------------------------------------------------------

def test_multiple_discovered_job_ids_reach_job_match(career_repo):
    """TaskExecutor resolves $prev.job_ids into a list of real job IDs for JobMatchTool."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Search Python jobs and match all of them",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 4},
            ),
            TaskStep(
                id="step-2",
                title="Evaluate and rank jobs",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids", "explain": True},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 2
    assert result.step_results[0].success is True
    assert result.step_results[1].success is True

    step1_data = result.step_results[0].data
    step2_data = result.step_results[1].data

    expected_ids = [j["job_id"] for j in step1_data]
    assert step2_data["total_evaluated"] == len(expected_ids)
    assert set(step2_data["job_ids"]) == set(expected_ids)


# -----------------------------------------------------------------------------
# 3. JobMatchTool returns valid best-match object and best_job_id
# -----------------------------------------------------------------------------

def test_job_match_returns_valid_best_match_object_and_best_job_id(career_repo):
    """JobMatchTool provides both best_match dict and scalar best_job_id."""
    search_tool = JobSearchTool(repository=career_repo)
    discovered = search_tool.execute({"limit": 3})
    job_ids = [j["job_id"] for j in discovered]

    match_tool = JobMatchTool(repository=career_repo)
    match_result = match_tool.execute({"job_ids": job_ids, "explain": True})

    assert "best_match" in match_result
    assert "best_job_id" in match_result
    assert "job_ids" in match_result
    assert "ranked_jobs" in match_result

    best_match = match_result["best_match"]
    assert isinstance(best_match, dict)
    assert best_match["job_id"] == match_result["best_job_id"]
    assert match_result["best_job_id"] in job_ids
    assert not match_result["best_job_id"].startswith("$")


# -----------------------------------------------------------------------------
# 4. Executor resolves actual best_job_id for CVTailorTool
# -----------------------------------------------------------------------------

def test_executor_resolves_actual_best_job_id_for_cv_tailor(career_repo):
    """TaskExecutor dynamically resolves $prev.best_job_id from JobMatchTool for CVTailorTool."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Find jobs, match, and tailor CV for top position",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 2},
            ),
            TaskStep(
                id="step-2",
                title="Match jobs",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids"},
                depends_on=["step-1"],
            ),
            TaskStep(
                id="step-3",
                title="Tailor CV for best match",
                tool_name="job_tailor_cv",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-2"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 3

    step2_best_id = result.step_results[1].data["best_job_id"]
    step3_job_id = result.step_results[2].data["job_id"]

    assert step3_job_id == step2_best_id
    assert not step3_job_id.startswith("$")


# -----------------------------------------------------------------------------
# 5. Nested and list dynamic references resolve correctly
# -----------------------------------------------------------------------------

def test_nested_and_list_dynamic_references_resolve_correctly(career_repo):
    """TaskExecutor resolves references in lists and nested dictionaries."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Test nested list reference resolution",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 2},
            ),
            TaskStep(
                id="step-2",
                title="Get details using list of references",
                tool_name="job_get_details",
                arguments={"job_ids": ["$step-1.job_ids"]},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[1].success is True
    details = result.step_results[1].data
    assert details["total_retrieved"] == 2


# -----------------------------------------------------------------------------
# 6. Unknown or unresolved references fail before tool invocation
# -----------------------------------------------------------------------------

def test_unknown_or_unresolved_references_fail_before_tool_invocation(career_repo):
    """TaskExecutor detects unresolvable reference and immediately halts with 0 retries."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Test unresolved reference rejection",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 1},
            ),
            TaskStep(
                id="step-2",
                title="Attempt to match using missing field",
                tool_name="job_match",
                arguments={"job_id": "$step-1.non_existent_key_xyz"},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.FAILED
    assert "Unresolved reference expression '$step-1.non_existent_key_xyz'" in result.error_message
    assert plan.steps[1].retry_count == 0


# -----------------------------------------------------------------------------
# 7. Literal strings that resemble job IDs remain valid
# -----------------------------------------------------------------------------

def test_literal_strings_resembling_job_ids_remain_valid(career_repo):
    """Explicit UUID strings that do not start with $ are treated as literal values."""
    search_tool = JobSearchTool(repository=career_repo)
    discovered = search_tool.execute({"limit": 1})
    real_uuid = discovered[0]["job_id"]

    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Test literal UUID preservation",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Inspect specific literal UUID",
                tool_name="job_get_details",
                arguments={"job_id": real_uuid},
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[0].data["job_id"] == real_uuid


# -----------------------------------------------------------------------------
# 8. Complete desktop career workflow succeeds without synthetic identifiers
# -----------------------------------------------------------------------------

def test_complete_career_workflow_without_synthetic_identifiers(career_repo):
    """Full career discovery -> detail -> match -> verify -> tailor workflow runs seamlessly."""
    registry = create_default_tool_registry(career_repository=career_repo)
    executor = TaskExecutor(registry, PermissionManager())

    plan = TaskPlan(
        goal="Full career workflow",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 3},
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
                title="Score and rank all jobs",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids", "explain": True},
                depends_on=["step-2"],
            ),
            TaskStep(
                id="step-4",
                title="Verify top job posting",
                tool_name="job_verify",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-3"],
            ),
            TaskStep(
                id="step-5",
                title="Prepare tailored CV draft for best match",
                tool_name="job_tailor_cv",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-4"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 5

    for step_res in result.step_results:
        assert step_res.success is True

    # Validate output of each step
    search_data = result.step_results[0].data
    assert len(search_data) > 0
    all_uuids = [j["job_id"] for j in search_data]

    details_data = result.step_results[1].data
    assert details_data["total_retrieved"] == len(all_uuids)

    match_data = result.step_results[2].data
    assert match_data["total_evaluated"] == len(all_uuids)
    best_id = match_data["best_job_id"]
    assert best_id in all_uuids

    verify_data = result.step_results[3].data
    assert verify_data["job_id"] == best_id
    assert verify_data["verification_status"] in ("VERIFIED", "PARTIALLY_VERIFIED", "UNVERIFIED", "EXPIRED", "SUSPICIOUS")

    tailor_data = result.step_results[4].data
    assert tailor_data["job_id"] == best_id
    assert tailor_data["tailored_cv_id"] != ""
    assert tailor_data["status"] in ("DRAFT", "ACTIVE", "SUCCESS")
