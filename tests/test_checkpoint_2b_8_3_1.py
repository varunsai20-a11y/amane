"""Acceptance and regression tests for Checkpoint 2B.8.3.1: Repair Planner/Executor Reference Contract Regression.

Validates the complete reference resolution contract:
1. $prev.job_search.job_ids resolves from named step output.
2. $prev.job_ids resolves from latest applicable output.
3. $prev.best_job_id resolves correctly from dict and list outputs.
4. $prev.best_match.job_id resolves correctly from nested match output.
5. $step-N.field resolves correctly by step identifier.
6. Nested references inside dictionaries resolve.
7. References inside lists resolve.
8. Missing named step raises descriptive ToolValidationError.
9. Missing field raises descriptive ToolValidationError.
10. Unresolved expressions never reach tool invocation.
11. Explicit literal job UUIDs remain valid and are not altered.
12. Job search returning zero qualifying jobs does not break subsequent workflow.
13. Job detail retrieval gracefully handles zero job IDs.
14. Existing 2B.8.1 and 2B.8.2 reference resolution behavior preserved.
15. Checkpoint 2B.8.3 relevance and eligibility evaluation preserved.
16. Full career workflow preserves all original location and experience constraints.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from amane.agent.career_tools import (
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
)
from amane.agent.executor import TaskExecutor
from amane.agent.formatters import format_tool_result
from amane.agent.models import StepResult, StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.planner import TaskPlanner
from amane.agent.tools import BaseTool, ToolCategory, ToolRegistry, ToolValidationError, create_default_tool_registry
from amane.storage.career_repository import JobNotFoundError
from tests.fixtures.career_fixtures import career_repo


@pytest.fixture
def tool_registry(career_repo):
    return create_default_tool_registry(career_repository=career_repo)


@pytest.fixture
def executor(tool_registry):
    return TaskExecutor(tool_registry, PermissionManager())


# -----------------------------------------------------------------------------
# Test 1: $prev.job_search.job_ids resolves from named step output
# -----------------------------------------------------------------------------

def test_1_prev_named_tool_job_ids_resolves(career_repo, executor):
    """$prev.job_search.job_ids resolves correctly when downstream references tool by name."""
    plan = TaskPlan(
        goal="Search Python jobs and get details",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 2},
            ),
            TaskStep(
                id="step-2",
                title="Get job details",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.job_search.job_ids"},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 2
    assert result.step_results[0].success is True
    assert result.step_results[1].success is True

    step1_ids = [j["job_id"] for j in result.step_results[0].data]
    step2_data = result.step_results[1].data
    assert step2_data["job_ids"] == step1_ids
    assert step2_data["total_retrieved"] == len(step1_ids)


# -----------------------------------------------------------------------------
# Test 2: $prev.job_ids resolves from latest applicable output
# -----------------------------------------------------------------------------

def test_2_prev_job_ids_resolves_latest_applicable(career_repo, executor):
    """$prev.job_ids resolves directly from the latest output containing job IDs."""
    plan = TaskPlan(
        goal="Search Python jobs and match them",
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
                title="Match jobs",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids", "explain": True},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[1].success is True
    match_data = result.step_results[1].data
    assert len(match_data["ranked_jobs"]) > 0


# -----------------------------------------------------------------------------
# Test 3: $prev.best_job_id resolves correctly
# -----------------------------------------------------------------------------

def test_3_prev_best_job_id_resolves_correctly(career_repo, executor):
    """$prev.best_job_id resolves to a real UUID string from matching step."""
    plan = TaskPlan(
        goal="Search, match, and tailor CV",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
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
                title="Tailor CV",
                tool_name="job_tailor_cv",
                arguments={"job_id": "$prev.best_job_id"},
                depends_on=["step-2"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[2].success is True
    tailor_data = result.step_results[2].data
    best_id = result.step_results[1].data["best_job_id"]
    assert tailor_data["job_id"] == best_id


# -----------------------------------------------------------------------------
# Test 4: $prev.best_match.job_id resolves correctly
# -----------------------------------------------------------------------------

def test_4_prev_best_match_job_id_resolves_correctly(career_repo, executor):
    """$prev.best_match.job_id traverses nested dictionary to resolve job ID."""
    plan = TaskPlan(
        goal="Match jobs and tailor via nested reference",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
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
                title="Tailor CV via nested reference",
                tool_name="job_tailor_cv",
                arguments={"job_id": "$prev.best_match.job_id"},
                depends_on=["step-2"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[2].success is True
    expected_id = result.step_results[1].data["best_match"]["job_id"]
    assert result.step_results[2].data["job_id"] == expected_id


# -----------------------------------------------------------------------------
# Test 5: $step-N.field resolves correctly
# -----------------------------------------------------------------------------

def test_5_step_n_field_resolves_correctly(career_repo, executor):
    """$step-1.job_ids and $step-1.job_search.job_ids resolve from specific step id."""
    plan = TaskPlan(
        goal="Resolve step by ID",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 2},
            ),
            TaskStep(
                id="step-2",
                title="Get details via step ID",
                tool_name="job_get_details",
                arguments={"job_ids": "$step-1.job_ids"},
                depends_on=["step-1"],
            ),
            TaskStep(
                id="step-3",
                title="Get details via qualified step ID",
                tool_name="job_get_details",
                arguments={"job_ids": "$step-1.job_search.job_ids"},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[1].success is True
    assert result.step_results[2].success is True
    assert result.step_results[1].data["job_ids"] == result.step_results[2].data["job_ids"]


# -----------------------------------------------------------------------------
# Test 6: Nested references inside dictionaries resolve
# -----------------------------------------------------------------------------

def test_6_nested_references_inside_dicts_resolve(career_repo, executor):
    """References embedded deeply within dictionary parameters resolve accurately."""
    step1 = TaskStep(
        id="step-1",
        title="Search jobs",
        tool_name="job_search",
        arguments={},
        status=StepStatus.COMPLETED,
        result=StepResult(
            success=True,
            data=[{"job_id": "test-uuid-001"}],
        ),
    )

    completed_by_id = {"step-1": step1}
    completed_steps = [step1]

    nested_args = {
        "filters": {
            "target": {
                "id": "$prev.job_ids",
                "first": "$step-1[0].job_id",
            }
        }
    }

    resolved = executor._resolve_data_structure(nested_args, completed_by_id, completed_steps)
    assert resolved["filters"]["target"]["id"] == ["test-uuid-001"]
    assert resolved["filters"]["target"]["first"] == "test-uuid-001"


# -----------------------------------------------------------------------------
# Test 7: References inside lists resolve
# -----------------------------------------------------------------------------

def test_7_references_inside_lists_resolve(career_repo, executor):
    """References within list items resolve and expand properly."""
    step1 = TaskStep(
        id="step-1",
        title="Search jobs",
        tool_name="job_search",
        arguments={},
        status=StepStatus.COMPLETED,
        result=StepResult(
            success=True,
            data=[{"job_id": "test-uuid-001"}, {"job_id": "test-uuid-002"}],
        ),
    )

    completed_by_id = {"step-1": step1}
    completed_steps = [step1]

    list_args = ["$step-1[0].job_id", "$step-1[1].job_id"]
    resolved = executor._resolve_data_structure(list_args, completed_by_id, completed_steps)
    assert resolved == ["test-uuid-001", "test-uuid-002"]


# -----------------------------------------------------------------------------
# Test 8: Missing named step raises descriptive ToolValidationError
# -----------------------------------------------------------------------------

def test_8_missing_named_step_raises_descriptive_validation_error(career_repo, executor):
    """Referencing a non-existent step or tool raises clear ToolValidationError."""
    step = TaskStep(
        id="step-1",
        title="Get details for non-existent step",
        tool_name="job_get_details",
        arguments={"job_ids": "$nonexistent_tool.job_ids"},
    )
    plan = TaskPlan(
        goal="Reference missing step",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[step],
    )

    # Direct resolution raises ToolValidationError
    with pytest.raises(ToolValidationError) as exc_info:
        executor._resolve_step_arguments(step, plan=plan)

    err = str(exc_info.value)
    assert "Parameter resolution error" in err
    assert "$nonexistent_tool" in err

    # Execution halts with FAILED status and records parameter resolution error
    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.FAILED
    assert "Parameter resolution error" in result.error_message


# -----------------------------------------------------------------------------
# Test 9: Missing field raises descriptive ToolValidationError
# -----------------------------------------------------------------------------

def test_9_missing_field_raises_descriptive_validation_error(career_repo, executor):
    """Referencing a non-existent field on valid output raises clear ToolValidationError."""
    plan = TaskPlan(
        goal="Reference missing field",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 1},
            ),
            TaskStep(
                id="step-2",
                title="Access nonexistent field",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.completely_invalid_field"},
                depends_on=["step-1"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.FAILED
    assert "Parameter resolution error" in result.error_message
    assert "completely_invalid_field" in result.error_message


# -----------------------------------------------------------------------------
# Test 10: Unresolved expressions never reach tool invocation
# -----------------------------------------------------------------------------

def test_10_unresolved_expressions_never_reach_tool_invocation(career_repo, tool_registry):
    """Tools are strictly never invoked with raw unresolved reference strings."""
    mock_tool = MagicMock()
    mock_tool.name = "mock_sensitive_tool"
    mock_tool.description = "Test tool"
    mock_tool.category = ToolCategory.CATEGORY_A_READ_ONLY
    mock_tool.parameters_schema = {"type": "object", "properties": {"target": {"type": "string"}}}
    tool_registry.register(mock_tool)

    executor = TaskExecutor(tool_registry, PermissionManager())

    plan = TaskPlan(
        goal="Test rejection before invocation",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Call tool with unresolved expression",
                tool_name="mock_sensitive_tool",
                arguments={"target": "$step-999.missing_field"},
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.FAILED
    assert "Parameter resolution error" in result.error_message

    # Tool execute must never have been called
    mock_tool.execute.assert_not_called()


# -----------------------------------------------------------------------------
# Test 11: Explicit literal job UUIDs remain valid
# -----------------------------------------------------------------------------

def test_11_explicit_literal_job_uuids_remain_valid(career_repo, executor):
    """Explicitly supplied literal UUID strings are preserved and validated as-is."""
    jobs = career_repo.list_active_jobs()
    assert len(jobs) > 0
    real_id = jobs[0].id

    plan = TaskPlan(
        goal="Get details with explicit UUID",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Get single job details",
                tool_name="job_get_details",
                arguments={"job_id": real_id},
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert result.step_results[0].success is True
    assert result.step_results[0].data["job_id"] == real_id


# -----------------------------------------------------------------------------
# Test 12: Job search returning zero qualifying jobs does not break subsequent workflow
# -----------------------------------------------------------------------------

def test_12_zero_qualifying_search_does_not_break_subsequent_workflow(career_repo, executor):
    """Zero qualifying search outputs [] which resolves cleanly for subsequent inspection."""
    plan = TaskPlan(
        goal="Search non-existent role in Hyderabad and inspect",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search entry-level Python backend in Hyderabad",
                tool_name="job_search",
                arguments={"query": "entry-level Python backend developer in Hyderabad", "limit": 5},
            ),
            TaskStep(
                id="step-2",
                title="Get job details",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.job_search.job_ids"},
                depends_on=["step-1"],
            ),
            TaskStep(
                id="step-3",
                title="Evaluate qualifying matches",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids", "explain": True},
                depends_on=["step-2"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert len(result.step_results) == 3
    assert result.step_results[0].success is True
    assert result.step_results[1].success is True
    assert result.step_results[2].success is True

    # Hyderabad has 0 qualifying Python backend jobs
    assert len(result.step_results[0].data) == 0
    assert result.step_results[1].data["total_retrieved"] == 0
    assert result.step_results[2].data["total_evaluated"] == 0


# -----------------------------------------------------------------------------
# Test 13: Job detail retrieval gracefully handles zero job IDs
# -----------------------------------------------------------------------------

def test_13_job_detail_gracefully_handles_zero_job_ids(career_repo):
    """JobGetDetailsTool handles empty list parameter without raising errors."""
    detail_tool = JobDetailTool(repository=career_repo)
    res = detail_tool.execute({"job_ids": []})

    assert isinstance(res, dict)
    assert res["total_retrieved"] == 0
    assert res["jobs"] == []
    assert res["job_ids"] == []
    assert res["best_job_id"] is None
    assert "No qualifying job postings" in res["message"]


# -----------------------------------------------------------------------------
# Test 14: Existing 2B.8.1 and 2B.8.2 reference tests remain passing
# -----------------------------------------------------------------------------

def test_14_existing_reference_tests_pass(career_repo, executor):
    """End-to-end multi-step flow with $prev.job_ids and $prev.best_job_id executes cleanly."""
    plan = TaskPlan(
        goal="Classic career workflow",
        intent=TaskIntent.CAREER_WORKFLOW,
        steps=[
            TaskStep(
                id="step-1",
                title="Search Python jobs",
                tool_name="job_search",
                arguments={"query": "Python", "limit": 2},
            ),
            TaskStep(
                id="step-2",
                title="Retrieve details",
                tool_name="job_get_details",
                arguments={"job_ids": "$prev.job_ids"},
                depends_on=["step-1"],
            ),
            TaskStep(
                id="step-3",
                title="Match candidates",
                tool_name="job_match",
                arguments={"job_ids": "$prev.job_ids"},
                depends_on=["step-2"],
            ),
        ],
    )

    result = executor.execute_plan(plan)
    assert result.status == TaskStatus.COMPLETED
    assert all(sr.success for sr in result.step_results)


# -----------------------------------------------------------------------------
# Test 15: Checkpoint 2B.8.3 relevance and eligibility tests remain passing
# -----------------------------------------------------------------------------

def test_15_relevance_and_eligibility_preserved(career_repo):
    """Location and seniority filtering are strictly preserved."""
    search_tool = JobSearchTool(repository=career_repo)
    results = search_tool.execute({"query": "entry-level Python backend developer in Hyderabad", "limit": 5})

    # Strict zero result when database lacks qualifying jobs in Hyderabad
    assert len(results) == 0
    assert results.total_qualifying == 0
    assert results.total_discovered > 0
    assert len(results.exclusion_reasons) > 0


# -----------------------------------------------------------------------------
# Test 16: Full career workflow preserves all original location and experience constraints
# -----------------------------------------------------------------------------

def test_16_full_career_workflow_preserves_constraints(career_repo, executor):
    """Format tool result for zero-qualifying scenario provides honest, transparent output."""
    career_repo.create_job_posting(
        title="Senior Python Backend Developer",
        location="Hyderabad, India",
        role_type="experienced",
        description="Senior backend developer. Requires six years of professional experience.",
        source_platform="test",
        source_url="https://example.com/jobs/senior-hyderabad",
    )
    search_tool = JobSearchTool(repository=career_repo)
    results = search_tool.execute({"query": "entry-level Python backend developer in Hyderabad", "limit": 5})

    formatted_text, total_items, returned_items = format_tool_result("job_search", results)
    assert "Qualifying Postings: 0" in formatted_text
    assert "Hyderabad" in formatted_text
    assert total_items == 0
