"""Unit and integration tests for Amane Agent Orchestration and Planning (Milestones 6.1, 6.2, 6.3).

Covers:
- Intent classification across conversational, research, inspection, and multi-step tasks.
- Multi-step task decomposition and dependency DAG tracking.
- Tool registry, schema validation, and parameter coercion.
- Permission categories (A, B, C), authorization checks, confirmation gates, and audit trails.
- Task execution, retry policies on transient failures, and user-facing progress callbacks.
- Task cancellation and graceful interruption.
- Windows tools (process awareness, app discovery, file search, app launching whitelist, file deletion).
- Task state SQLite persistence, task recovery, and memory context retrieval.
- End-to-end AgentOrchestrator request processing and response synthesis.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
import pytest

from amane.agent.file_access import AgentFileAccess
from amane.agent.executor import TaskExecutor
from amane.agent.memory import TaskMemoryManager
from amane.agent.models import (
    StepResult,
    StepStatus,
    TaskExecutionResult,
    TaskIntent,
    TaskPlan,
    TaskStatus,
    TaskStep,
)
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import (
    ConfirmationRequiredError,
    PermissionDeniedError,
    PermissionManager,
    ToolCategory,
)
from amane.agent.planner import TaskPlanner
from amane.agent.tools import (
    BaseTool,
    GetSystemInfoTool,
    ListDirectoryTool,
    ReadFileTool,
    ToolError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    WebSearchTool,
    create_default_tool_registry,
)
from amane.agent.windows_tools import (
    AppDiscoveryTool,
    DeleteFileTool,
    FileSearchTool,
    LaunchApplicationTool,
    ProcessListTool,
)


# ==============================================================================
# 1. Intent Classification Tests
# ==============================================================================


class TestIntentClassification:
    """Verify accurate intent detection across domains."""

    def test_conversational_intent(self) -> None:
        planner = TaskPlanner(tool_registry=ToolRegistry())
        assert planner.classify_intent("Hello Amane, how are you?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("こんにちは、お元気ですか？") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("") == TaskIntent.CONVERSATIONAL

    def test_research_intent(self) -> None:
        planner = TaskPlanner(tool_registry=ToolRegistry())
        assert planner.classify_intent("/research quantum computing") == TaskIntent.INFORMATION_RESEARCH
        assert planner.classify_intent("/search latest python release") == TaskIntent.INFORMATION_RESEARCH
        assert planner.classify_intent("look up the weather in Tokyo") == TaskIntent.INFORMATION_RESEARCH

    def test_system_inspection_intent(self) -> None:
        planner = TaskPlanner(tool_registry=ToolRegistry())
        assert planner.classify_intent("what is my cpu usage?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("show system info") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("check ram usage") == TaskIntent.LOCAL_INSPECTION

    def test_file_operation_intent(self) -> None:
        planner = TaskPlanner(tool_registry=ToolRegistry())
        assert planner.classify_intent("read file README.md") == TaskIntent.FILE_OPERATION
        assert planner.classify_intent("create file draft.txt") == TaskIntent.FILE_OPERATION

    def test_career_intent(self) -> None:
        planner = TaskPlanner(tool_registry=ToolRegistry())
        assert planner.classify_intent("/jobs match job-101") == TaskIntent.CAREER_WORKFLOW
        assert planner.classify_intent("tailor cv for backend role") == TaskIntent.CAREER_WORKFLOW

    def test_windows_tools_intent_classification(self) -> None:
        """Verify accurate intent classification for all registered Windows platform tools."""
        planner = TaskPlanner(tool_registry=create_default_tool_registry())
        # app_discovery
        assert planner.classify_intent("Find installed applications on my Windows computer.") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("list installed applications") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("show installed software") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("what apps do i have?") == TaskIntent.LOCAL_INSPECTION

        # process_list
        assert planner.classify_intent("Show me running processes.") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("list active processes") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("what processes are running?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("tasklist") == TaskIntent.LOCAL_INSPECTION

        # file_search
        assert planner.classify_intent("Find a file named README.md in my project.") == TaskIntent.FILE_OPERATION
        assert planner.classify_intent("search for a file called report.txt") == TaskIntent.FILE_OPERATION
        assert planner.classify_intent("where is the file config.json") == TaskIntent.FILE_OPERATION

        # launch_application (approved whitelist)
        assert planner.classify_intent("launch notepad") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("start calc") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("open calculator") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("run mspaint") == TaskIntent.LOCAL_INSPECTION

        # delete_file (Category C)
        assert planner.classify_intent("delete file temp.txt") == TaskIntent.FILE_OPERATION
        assert planner.classify_intent("remove file old_log.txt") == TaskIntent.FILE_OPERATION

        # get_system_info
        assert planner.classify_intent("Show me my system information.") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("what are my hardware specs?") == TaskIntent.LOCAL_INSPECTION

    def test_conversational_negative_controls(self) -> None:
        """Verify ordinary conversational questions are not falsely classified as actionable agent tasks."""
        planner = TaskPlanner(tool_registry=create_default_tool_registry())
        assert planner.classify_intent("What can you help me with?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("Hello Amane, introduce yourself.") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("Tell me about yourself.") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("How does Windows handle memory management?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("Can you open a discussion about AI?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("What is your favorite color?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("How do I write a good resume?") == TaskIntent.CONVERSATIONAL
        assert planner.classify_intent("Can you start talking about Python programming?") == TaskIntent.CONVERSATIONAL



# ==============================================================================
# 2. Tool Registry & Schema Validation Tests
# ==============================================================================


class TestToolRegistryAndValidation:
    """Verify tool registration, schema enforcement, and parameter validation."""

    def test_default_tool_registry_contains_standard_tools(self) -> None:
        registry = create_default_tool_registry()
        tools = {t.name: t for t in registry.list_tools()}
        assert "web_search" in tools
        assert "read_file" in tools
        assert "list_directory" in tools
        assert "get_system_info" in tools
        assert "write_draft_file" in tools
        assert "create_directory" in tools

    def test_tool_missing_required_parameter_raises(self) -> None:
        tool = ReadFileTool()
        with pytest.raises(ToolValidationError, match="Missing required parameter 'file_path'"):
            tool.validate({})

    def test_tool_type_coercion_and_validation(self) -> None:
        tool = WebSearchTool()
        cleaned = tool.validate({"query": "python 3.11", "max_results": "10"})
        assert cleaned["max_results"] == 10
        assert cleaned["query"] == "python 3.11"

    def test_unregistered_tool_call_raises(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError, match="Tool 'non_existent' is not registered."):
            registry.validate_call("non_existent", {})


# ==============================================================================
# 3. Permission Manager & Safety Boundaries Tests
# ==============================================================================


class TestPermissionManager:
    """Verify Categories A, B, and C enforcement and audit logging."""

    def test_category_a_auto_approved(self) -> None:
        pm = PermissionManager()
        authorized = pm.check_authorization("read_file", ToolCategory.CATEGORY_A_READ_ONLY, {"file_path": "test.txt"})
        assert authorized
        assert len(pm.audit_log) == 1
        assert pm.audit_log[0].authorized

    def test_category_b_auto_approved_by_default(self) -> None:
        pm = PermissionManager(auto_approve_category_b=True)
        authorized = pm.check_authorization("create_directory", ToolCategory.CATEGORY_B_REVERSIBLE, {"directory_path": "temp"})
        assert authorized
        assert pm.audit_log[0].authorized

    def test_category_b_requires_confirmation_when_configured(self) -> None:
        mock_cb = MagicMock(return_value=True)
        pm = PermissionManager(confirmation_callback=mock_cb, auto_approve_category_b=False)
        authorized = pm.check_authorization("create_directory", ToolCategory.CATEGORY_B_REVERSIBLE, {"directory_path": "temp"})
        assert authorized
        mock_cb.assert_called_once()
        assert pm.audit_log[0].confirmed_by_user

    def test_category_c_strictly_requires_confirmation(self) -> None:
        # Without confirmation callback -> raises ConfirmationRequiredError
        pm = PermissionManager()
        with pytest.raises(ConfirmationRequiredError):
            pm.check_authorization("delete_data", ToolCategory.CATEGORY_C_CONSEQUENTIAL, {"id": 123})

        # With user rejection -> raises PermissionDeniedError
        mock_reject = MagicMock(return_value=False)
        pm_reject = PermissionManager(confirmation_callback=mock_reject)
        with pytest.raises(PermissionDeniedError, match="explicitly rejected by the user"):
            pm_reject.check_authorization("delete_data", ToolCategory.CATEGORY_C_CONSEQUENTIAL, {"id": 123})

        # With user acceptance -> succeeds and logs
        mock_accept = MagicMock(return_value=True)
        pm_accept = PermissionManager(confirmation_callback=mock_accept)
        authorized = pm_accept.check_authorization("delete_data", ToolCategory.CATEGORY_C_CONSEQUENTIAL, {"id": 123})
        assert authorized
        assert pm_accept.audit_log[0].authorized
        assert pm_accept.audit_log[0].confirmed_by_user


# ==============================================================================
# 4. Task Decomposition & Planning Tests
# ==============================================================================


class TestTaskPlanning:
    def test_llm_plan_labeled_conversational_with_steps_reclassified(self) -> None:
        """Verify a non-empty plan incorrectly labeled CONVERSATIONAL by LLM is reclassified and executed."""
        mock_provider = MagicMock()
        mock_provider.chat.return_value = '''```json
{
  "intent": "CONVERSATIONAL",
  "goal": "Find installed applications on my Windows computer",
  "steps": [
    {
      "id": "step-1",
      "title": "Discover installed applications",
      "tool_name": "app_discovery",
      "arguments": {}
    }
  ]
}
```'''
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry, provider=mock_provider)
        plan = planner.create_plan("Find installed applications on my Windows computer")
        assert plan.intent == TaskIntent.LOCAL_INSPECTION
        assert len(plan.steps) == 1
        assert plan.steps[0].tool_name == "app_discovery"
        assert plan.status == TaskStatus.PENDING

    def test_empty_conversational_plan_status_completed(self) -> None:
        """Verify conversational plans with 0 steps have COMPLETED status and do not remain PENDING."""
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry)
        plan = planner.create_plan("What can you help me with?")
        assert plan.intent == TaskIntent.CONVERSATIONAL
        assert len(plan.steps) == 0
        assert plan.status == TaskStatus.COMPLETED

    def test_heuristic_planning_all_registered_windows_tools(self) -> None:
        """Verify deterministic heuristic planning covers all registered Windows tools."""
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry)

        # app_discovery
        p_app = planner.create_plan("Find installed applications on my Windows computer")
        assert p_app.steps[0].tool_name == "app_discovery"
        assert p_app.status == TaskStatus.PENDING

        # process_list
        p_proc = planner.create_plan("Show me running processes")
        assert p_proc.steps[0].tool_name == "process_list"
        assert p_proc.status == TaskStatus.PENDING

        # file_search
        p_file = planner.create_plan("Find a file named README.md in my project")
        assert p_file.steps[0].tool_name == "file_search"
        assert p_file.steps[0].arguments["pattern"] == "README.md"
        assert p_file.status == TaskStatus.PENDING

        # launch_application
        p_launch = planner.create_plan("launch notepad")
        assert p_launch.steps[0].tool_name == "launch_application"
        assert p_launch.steps[0].arguments["app_name"] == "notepad"
        assert p_launch.status == TaskStatus.PENDING

        # delete_file
        p_del = planner.create_plan("delete file temp.txt")
        assert p_del.steps[0].tool_name == "delete_file"
        assert p_del.steps[0].arguments["file_path"] == "temp.txt"
        assert p_del.status == TaskStatus.PENDING

    def test_invalid_tool_steps_filtered_and_fall_back(self) -> None:
        """Verify unrecognized tools proposed by LLM are filtered, falling back to heuristic planner."""
        mock_provider = MagicMock()
        mock_provider.chat.return_value = '''```json
{
  "intent": "LOCAL_INSPECTION",
  "goal": "Run nonexistent magical tool",
  "steps": [
    {
      "id": "step-1",
      "title": "Invalid Tool Action",
      "tool_name": "nonexistent_super_tool",
      "arguments": {}
    }
  ]
}
```'''
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry, provider=mock_provider)
        # Should filter invalid tool, see 0 valid steps, and fall back to heuristic planner for LOCAL_INSPECTION
        plan = planner.create_plan("Show me my system information")
        assert len(plan.steps) == 1
        assert plan.steps[0].tool_name == "get_system_info"

    """Verify decomposition into TaskPlan and dependency ordering."""

    def test_conversational_plan_has_no_steps(self) -> None:
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry)
        plan = planner.create_plan("Good morning!")
        assert plan.intent == TaskIntent.CONVERSATIONAL
        assert len(plan.steps) == 0
        assert plan.status == TaskStatus.COMPLETED

    def test_heuristic_planning_system_info(self) -> None:
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry)
        plan = planner.create_plan("show system info")
        assert plan.intent == TaskIntent.LOCAL_INSPECTION
        assert len(plan.steps) == 1
        assert plan.steps[0].tool_name == "get_system_info"

    def test_heuristic_planning_web_search(self) -> None:
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry)
        plan = planner.create_plan("/research latest AI news")
        assert plan.intent == TaskIntent.INFORMATION_RESEARCH
        assert len(plan.steps) == 1
        assert plan.steps[0].tool_name == "web_search"
        assert plan.steps[0].arguments["query"] == "latest AI news"

    def test_llm_planning_with_dependencies(self) -> None:
        mock_provider = MagicMock()
        mock_provider.chat.return_value = """```json
{
  "intent": "MULTI_STEP_TASK",
  "goal": "Check system specs and save report to draft",
  "steps": [
    {
      "id": "step-1",
      "title": "Get CPU and RAM specs",
      "tool_name": "get_system_info",
      "arguments": {},
      "depends_on": []
    },
    {
      "id": "step-2",
      "title": "Write report to draft file",
      "tool_name": "write_draft_file",
      "arguments": {"file_path": "scratch/specs.txt", "content": "Specs Report"},
      "depends_on": ["step-1"]
    }
  ]
}
```"""
        registry = create_default_tool_registry()
        planner = TaskPlanner(tool_registry=registry, provider=mock_provider)
        plan = planner.create_plan("check specs and save to draft")

        assert plan.intent == TaskIntent.MULTI_STEP_TASK
        assert len(plan.steps) == 2
        assert plan.steps[0].id == "step-1"
        assert plan.steps[1].depends_on == ["step-1"]

        # Verify dependency resolution order
        assert plan.next_executable_step.id == "step-1"
        plan.steps[0].status = StepStatus.COMPLETED
        assert plan.next_executable_step.id == "step-2"


# ==============================================================================
# 5. Task Execution & Error Handling Tests
# ==============================================================================


class TestTaskExecution:
    """Verify execution of multi-step plans, retries, cancellation, and callbacks."""

    def test_successful_multi_step_execution(self) -> None:
        registry = create_default_tool_registry()
        pm = PermissionManager()
        progress_msgs: list[str] = []

        executor = TaskExecutor(
            tool_registry=registry,
            permission_manager=pm,
            progress_callback=lambda step, msg: progress_msgs.append(msg),
        )

        plan = TaskPlan(
            goal="Test system inspection",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="step-1",
                    title="Get system info",
                    tool_name="get_system_info",
                    arguments={},
                )
            ],
        )

        result = executor.execute_plan(plan)
        assert result.status == TaskStatus.COMPLETED
        assert len(result.step_results) == 1
        assert result.step_results[0].success
        assert "ram_total_gb" in result.step_results[0].data
        assert any("[Done]" in m for m in progress_msgs)

    def test_step_retry_on_transient_failure(self) -> None:
        mock_tool = MagicMock(spec=BaseTool)
        mock_tool.name = "flaky_tool"
        mock_tool.category = ToolCategory.CATEGORY_A_READ_ONLY
        mock_tool.parameters_schema = {"type": "object", "properties": {}}
        mock_tool.validate.return_value = {}

        # Fail once, then succeed on 2nd attempt
        mock_tool.execute.side_effect = [RuntimeError("Temporary socket timeout"), {"status": "OK"}]

        registry = ToolRegistry()
        registry.register(mock_tool)
        pm = PermissionManager()
        progress_msgs: list[str] = []

        executor = TaskExecutor(
            tool_registry=registry,
            permission_manager=pm,
            progress_callback=lambda s, m: progress_msgs.append(m),
        )

        plan = TaskPlan(
            goal="Flaky step test",
            steps=[
                TaskStep(
                    id="step-1",
                    title="Flaky step",
                    tool_name="flaky_tool",
                    arguments={},
                    max_retries=2,
                )
            ],
        )

        result = executor.execute_plan(plan)
        assert result.status == TaskStatus.COMPLETED
        assert plan.steps[0].retry_count == 1
        assert any("[Retry 1]" in m for m in progress_msgs)

    def test_interrupted_consequential_step_is_not_replayed(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        memory = TaskMemoryManager(conn)
        tool = MagicMock(spec=BaseTool)
        tool.name = "submit_fixture"
        tool.category = ToolCategory.CATEGORY_C_CONSEQUENTIAL
        tool.parameters_schema = {"type": "object", "properties": {}}
        tool.validate.return_value = {}
        registry = ToolRegistry()
        registry.register(tool)
        plan = TaskPlan(goal="Fixture action", steps=[TaskStep(tool_name=tool.name)])

        def lost_connection(_args):
            saved = memory.get_task(plan.id)
            assert saved.steps[0].status == StepStatus.IN_PROGRESS
            raise SystemExit("simulated loss before result checkpoint")

        tool.execute.side_effect = lost_connection
        executor = TaskExecutor(registry, PermissionManager(confirmation_callback=lambda *_: True),
                                checkpoint=memory.save_task)
        with pytest.raises(SystemExit):
            executor.execute_plan(plan)
        conn.execute("UPDATE agent_task_owners SET process_started = 0")
        conn.commit()
        [recovered] = memory.recover_interrupted_tasks()
        assert recovered.steps[0].status == StepStatus.IN_PROGRESS
        with pytest.raises(ValueError, match="paused"):
            executor.execute_plan(recovered)
        tool.execute.assert_called_once()

    def test_unrecoverable_failure_halts_plan(self) -> None:
        mock_tool = MagicMock(spec=BaseTool)
        mock_tool.name = "failing_tool"
        mock_tool.category = ToolCategory.CATEGORY_A_READ_ONLY
        mock_tool.parameters_schema = {"type": "object", "properties": {}}
        mock_tool.validate.return_value = {}
        mock_tool.execute.side_effect = RuntimeError("Fatal hardware failure")

        registry = ToolRegistry()
        registry.register(mock_tool)
        pm = PermissionManager()

        executor = TaskExecutor(tool_registry=registry, permission_manager=pm)
        plan = TaskPlan(
            goal="Fatal test",
            steps=[
                TaskStep(id="step-1", title="Fail step", tool_name="failing_tool", arguments={}, max_retries=1),
                TaskStep(id="step-2", title="Subsequent step", tool_name="failing_tool", arguments={}, depends_on=["step-1"]),
            ],
        )

        result = executor.execute_plan(plan)
        assert result.status == TaskStatus.FAILED
        assert plan.steps[0].status == StepStatus.FAILED
        assert plan.steps[1].status == StepStatus.PENDING  # Was not executed

    def test_task_cancellation(self) -> None:
        registry = create_default_tool_registry()
        pm = PermissionManager()
        executor = TaskExecutor(tool_registry=registry, permission_manager=pm)

        plan = TaskPlan(
            goal="Cancelled task",
            steps=[
                TaskStep(id="step-1", title="Step 1", tool_name="get_system_info", arguments={}),
                TaskStep(id="step-2", title="Step 2", tool_name="get_system_info", arguments={}),
            ],
        )

        executor.cancel()
        result = executor.execute_plan(plan)
        assert result.status == TaskStatus.CANCELLED
        assert plan.status == TaskStatus.CANCELLED


# ==============================================================================
# 6. Windows Tools (Milestone 6.2)
# ==============================================================================


class TestWindowsTools:
    """Verify controlled Windows environment integration."""

    def test_process_list_tool(self) -> None:
        tool = ProcessListTool()
        results = tool.execute({"max_count": 5})
        assert isinstance(results, list)
        if results:
            assert "name" in results[0]
            assert "pid" in results[0]

    def test_file_search_tool(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").touch()
        tool = FileSearchTool(AgentFileAccess((str(tmp_path),)))
        results = tool.execute({"pattern": "pyproject.toml", "directory": str(tmp_path)})
        assert isinstance(results, list)
        assert any("pyproject.toml" in r["name"] for r in results)

    def test_launch_application_whitelist_rejection(self) -> None:
        tool = LaunchApplicationTool()
        import sys
        message = ("not in the approved application whitelist" if sys.platform == "win32"
                   else "Use an approved app name without command-line arguments")
        with pytest.raises(ToolValidationError, match=message):
            tool.execute({"app_name": "malicious_script.exe"})

    def test_delete_file_tool(self, tmp_path: Path) -> None:
        test_file = tmp_path / "temp_file.txt"
        test_file.write_text("temporary data")
        assert test_file.exists()

        tool = DeleteFileTool(AgentFileAccess((str(tmp_path),)))
        res = tool.execute({"file_path": str(test_file)})
        assert res["status"] == "SUCCESS"
        assert not test_file.exists()


# ==============================================================================
# 7. Task Memory & Persistence (Milestone 6.3)
# ==============================================================================


class TestTaskMemory:
    """Verify SQLite persistence of tasks, recovery of interrupted workflows, and memory context."""

    def test_save_and_retrieve_task(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        mem_mgr = TaskMemoryManager(conn)

        plan = TaskPlan(
            goal="Test persistent memory",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Inspect memory",
                    tool_name="get_system_info",
                    arguments={"opt": True},
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, output_summary="RAM nominal"),
                )
            ],
        )

        mem_mgr.save_task(plan)
        retrieved = mem_mgr.get_task(plan.id)

        assert retrieved is not None
        assert retrieved.goal == "Test persistent memory"
        assert retrieved.intent == TaskIntent.LOCAL_INSPECTION
        assert len(retrieved.steps) == 1
        assert retrieved.steps[0].title == "Inspect memory"
        assert retrieved.steps[0].result.output_summary == "RAM nominal"

    def test_recover_interrupted_tasks(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        mem_mgr = TaskMemoryManager(conn)

        running_plan = TaskPlan(
            goal="Interrupted operation",
            intent=TaskIntent.MULTI_STEP_TASK,
            status=TaskStatus.RUNNING,
            steps=[TaskStep(id="s1", title="Step 1", tool_name="get_system_info")],
        )
        mem_mgr.save_task(running_plan)

        # Another client must not pause a task owned by a live process.
        assert mem_mgr.recover_interrupted_tasks() == []
        conn.execute("UPDATE agent_task_owners SET process_started = 0")
        conn.commit()
        # A stale owner does not match the currently running process.
        recovered = mem_mgr.recover_interrupted_tasks()
        assert len(recovered) == 1
        assert recovered[0].id == running_plan.id
        assert recovered[0].status == TaskStatus.PAUSED

        # Verify persisted state was updated to PAUSED
        persisted = mem_mgr.get_task(running_plan.id)
        assert persisted.status == TaskStatus.PAUSED


# ==============================================================================
# 8. End-to-End Agent Orchestrator Tests
# ==============================================================================


class TestAgentOrchestrator:
    def test_orchestrator_executes_plan_even_if_intent_labeled_conversational(self, monkeypatch) -> None:
        """Verify orchestrator executes planned steps even when LLM output labeled intent CONVERSATIONAL."""
        from amane.agent.tools import GetSystemInfoTool
        monkeypatch.setattr(GetSystemInfoTool, "execute", lambda self, args: {"os": "Windows 11", "ram_total_gb": 16, "ram_available_gb": 8})
        mock_provider = MagicMock()
        # First call: planner LLM returns valid steps with intent CONVERSATIONAL
        # Second call: response synthesizer returns final grounded summary
        mock_provider.chat.side_effect = [
            '''```json
{
  "intent": "CONVERSATIONAL",
  "goal": "Check system specs",
  "steps": [
    {"id": "step-1", "title": "Get specs", "tool_name": "get_system_info", "arguments": {}}
  ]
}
```''',
            "Verified system specs: Windows with 16 GB RAM.",
        ]
        registry = create_default_tool_registry()
        orchestrator = AgentOrchestrator(tool_registry=registry, provider=mock_provider)
        response = orchestrator.process_request("Check system specs")

        assert "Verified system specs" in response
        assert orchestrator.active_plan is not None
        assert orchestrator.active_plan.is_complete
        assert len(orchestrator.active_plan.steps) == 1

    def test_orchestrator_grounded_synthesis_prompt_constraints(self, monkeypatch) -> None:
        """Verify synthesis prompt strictly mandates grounded answers and prohibits hallucination."""
        from amane.agent.tools import GetSystemInfoTool
        monkeypatch.setattr(GetSystemInfoTool, "execute", lambda self, args: {"os": "Windows 11", "ram_total_gb": 16, "ram_available_gb": 8})
        mock_provider = MagicMock()
        mock_provider.chat.return_value = "Grounded response."

        registry = create_default_tool_registry()
        orchestrator = AgentOrchestrator(tool_registry=registry, provider=mock_provider)
        orchestrator.process_request("show system info")

        # Check synthesis prompt contents
        synthesis_call_args = mock_provider.chat.call_args[0][0]
        synthesis_prompt = synthesis_call_args[0]["content"]
        assert "Strictly base your answer ONLY on the verified results provided above." in synthesis_prompt
        assert "Do not invent, assume, or hallucinate" in synthesis_prompt

    """Verify complete lifecycle handling via AgentOrchestrator."""

    def test_conversational_pass_through(self) -> None:
        mock_provider = MagicMock()
        mock_provider.chat.return_value = "Hello! I am Amane. How can I assist you today?"

        orchestrator = AgentOrchestrator(provider=mock_provider)
        response = orchestrator.process_request("Hello Amane!")

        assert "Hello! I am Amane" in response
        assert orchestrator.active_plan.intent == TaskIntent.CONVERSATIONAL

    def test_multi_step_inspection_and_synthesis(self, monkeypatch) -> None:
        from amane.agent.tools import GetSystemInfoTool
        monkeypatch.setattr(GetSystemInfoTool, "execute", lambda self, args: {"os": "Windows 11", "ram_total_gb": 16, "ram_available_gb": 8})
        mock_provider = MagicMock()
        # Synthesis call returns natural response
        mock_provider.chat.return_value = "Your Windows system is operating normally with 16.0 GB total RAM and low CPU load."

        orchestrator = AgentOrchestrator(provider=mock_provider)
        response = orchestrator.process_request("show system info")

        assert orchestrator.active_plan.intent == TaskIntent.LOCAL_INSPECTION
        assert orchestrator.active_plan.is_complete
        assert "Windows system" in response
