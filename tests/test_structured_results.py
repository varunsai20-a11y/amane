"""Focused regression tests for Structured Tool Results, Task Memory, and Response Reliability.

Validates:
1. Deterministic tool result formatting (app_discovery, process_list, file_search, get_system_info).
2. Pagination and data preservation in formatters.
3. /tasks show structured data display and pagination.
4. Conversational task memory bridging (show remaining, specific item lookup, restart persistence).
5. Grounded truthfulness and anti-hallucination guarantees.
6. Application discovery filter sanitization and empty-result reporting (M7.2 patch).
7. Anaphoric conversational follow-up recognition ("Show me their names and shortcut locations").
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
import pytest

from amane.agent.follow_up import handle_task_follow_up
from amane.agent.formatters import format_tool_result, search_tool_result_items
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
from amane.agent.tools import ToolRegistry, create_default_tool_registry
from amane.agent.windows_tools import AppDiscoveryTool, sanitize_app_filter
from amane.cli import run_repl
from amane.storage.db import connect_db, init_db
from amane.storage.repository import ConversationRepository


class MockProvider:
    """Mock LLM provider for deterministic testing."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.prompts: list[str] = []
        self.closed = False

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return "Synthesized result."

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        content = " ".join(m.get("content", "") for m in messages)
        self.prompts.append(content)
        if self.responses:
            return self.responses.pop(0)
        return "Synthesized chat result."

    def close(self) -> None:
        self.closed = True


# ==============================================================================
# 1. Deterministic Structured Formatting Tests
# ==============================================================================


class TestStructuredFormatting:
    """Verify deterministic formatting and pagination across tools."""

    def test_app_discovery_first_25_and_pagination(self) -> None:
        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        text, total, displayed = format_tool_result("app_discovery", records, start_index=0, limit=25)

        assert total == 90
        assert displayed == 25
        assert "Discovered Start Menu Shortcuts (Total: 90):" in text
        assert "1. App_01" in text
        assert "C:\\Shortcuts\\App_01.lnk" in text
        assert "25. App_25" in text
        assert "26. App_26" not in text
        assert "Showing 1–25 of 90 entries." in text

    def test_app_discovery_pagination_slice(self) -> None:
        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        text, total, displayed = format_tool_result("app_discovery", records, start_index=25, limit=25)

        assert total == 90
        assert displayed == 25
        assert "26. App_26" in text
        assert "50. App_50" in text
        assert "1. App_01" not in text
        assert "Showing 26–50 of 90 entries." in text

    def test_process_list_formatting(self) -> None:
        processes = [
            {"name": "System Idle Process", "pid": 0, "memory": "8 K"},
            {"name": "explorer.exe", "pid": 4242, "memory": "120,400 K"},
        ]
        text, total, displayed = format_tool_result("process_list", processes)
        assert total == 2
        assert displayed == 2
        assert "Active Windows Processes (Total: 2):" in text
        assert "1. System Idle Process (PID: 0, Memory: 8 K)" in text
        assert "2. explorer.exe (PID: 4242, Memory: 120,400 K)" in text

    def test_file_search_formatting(self) -> None:
        files = [
            {"name": "README.md", "path": "C:\\Project\\README.md", "is_dir": False, "size_bytes": 1024},
            {"name": "docs", "path": "C:\\Project\\docs", "is_dir": True, "size_bytes": None},
        ]
        text, total, displayed = format_tool_result("file_search", files)
        assert total == 2
        assert "1. README.md (1024 bytes)" in text
        assert "2. docs (Directory)" in text
        assert "C:\\Project\\README.md" in text and "C:\\Project\\docs" in text

    def test_system_info_formatting(self) -> None:
        sys_data = {
            "os": "Windows 11 Pro (10.0.26100)",
            "machine": "AMD64",
            "cpu_count": 16,
            "ram_total_gb": 32.0,
            "ram_available_gb": 18.5,
            "ram_percent": 42,
        }
        text, total, displayed = format_tool_result("get_system_info", sys_data)
        assert total == 1
        assert text.splitlines()[0] == "Windows System Specifications:"
        assert "Operating System: Windows 11 Pro" in text
        assert "- Memory: 13.5 GB used / 32.0 GB total (18.5 GB available, 42% used)" in text

    def test_empty_dataset_handling(self) -> None:
        text, total, displayed = format_tool_result("app_discovery", [])
        assert total == 0
        assert displayed == 0
        assert "No Start Menu shortcuts were discovered in the scanned directories." in text

    def test_malformed_record_handling(self) -> None:
        malformed = ["Not a dict", None, 123]
        text, total, displayed = format_tool_result("app_discovery", malformed)
        assert total == 3
        assert displayed == 3
        assert "1. Not a dict" in text

    def test_orchestrator_deterministic_data_unaltered_by_llm(self) -> None:
        mock_provider = MagicMock()
        mock_provider.chat.return_value = "Here is a general summary of your apps."

        orchestrator = AgentOrchestrator(provider=mock_provider)

        fake_plan = TaskPlan(
            goal="Find applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="step-1",
                    title="Discover Apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(
                        success=True,
                        data=[{"name": "Chrome", "shortcut_path": "C:\\Chrome.lnk"}],
                        output_summary="Tool 'app_discovery' succeeded.",
                    ),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        orchestrator._active_plan = fake_plan

        exec_res = TaskExecutionResult(
            task_id=fake_plan.id,
            goal=fake_plan.goal,
            status=TaskStatus.COMPLETED,
            summary="Success",
            step_results=[fake_plan.steps[0].result],
            total_duration_seconds=0.01,
        )

        resp = orchestrator._synthesize_task_response(fake_plan.goal, exec_res)

        assert "Here is a general summary of your apps." in resp
        assert "Discovered Start Menu Shortcuts (Total: 1):" in resp
        assert "1. Chrome" in resp
        assert "C:\\Chrome.lnk" in resp


# ==============================================================================
# 2. Task Inspection Commands (/tasks show)
# ==============================================================================


class TestTaskInspectionCommands:
    """Verify /tasks show displays structured data and supports pagination."""

    def test_tasks_show_displays_structured_data(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_tasks_show.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        plan = TaskPlan(
            id="task-show-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Scan shortcuts",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records, output_summary="Tool 'app_discovery' succeeded."),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        outputs: list[str] = []
        inputs = iter(["/tasks show task-show-1", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        full_text = "\n".join(outputs)
        assert "task-show-1" in full_text
        assert "Discovered Start Menu Shortcuts (Total: 90):" in full_text
        assert "1. App_01" in full_text
        assert "25. App_25" in full_text
        assert "Showing 1–25 of 90 entries." in full_text

    def test_tasks_show_pagination_range(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_tasks_show_page.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        plan = TaskPlan(
            id="task-show-2",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Scan shortcuts",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records, output_summary="Tool 'app_discovery' succeeded."),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        outputs: list[str] = []
        inputs = iter(["/tasks show task-show-2 26 50", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        full_text = "\n".join(outputs)
        assert "26. App_26" in full_text
        assert "50. App_50" in full_text
        assert "1. App_01" not in full_text
        assert "Showing 26–50 of 90 entries." in full_text

    def test_tasks_show_invalid_range_handled(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_invalid_range.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        plan = TaskPlan(
            id="task-inv-1",
            goal="Find apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        outputs: list[str] = []
        inputs = iter(["/tasks show task-inv-1 50 20", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        full_text = "\n".join(outputs)
        assert "[Error] Invalid pagination range" in full_text

    def test_tasks_show_missing_task_id(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_missing_id.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)

        outputs: list[str] = []
        inputs = iter(["/tasks show nonexistent-task-id", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        full_text = "\n".join(outputs)
        assert "[Agent] Task 'nonexistent-task-id' not found." in full_text


# ==============================================================================
# 3. Conversational Task Memory Bridge Tests
# ==============================================================================


class TestConversationalTaskMemoryBridge:
    """Verify follow-up retrieval, specific item lookup, and restart persistence."""

    def test_follow_up_show_remaining_applications(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_follow_up.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        plan = TaskPlan(
            id="task-apps-90",
            goal="Find installed applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records, output_summary="Tool 'app_discovery' succeeded."),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Show me the remaining applications.", task_mem)
        assert answer is not None
        assert "Retrieved remaining records from task 'task-apps-90'" in answer
        assert "26. App_26" in answer
        assert "90. App_90" in answer
        assert "1. App_01" not in answer

    def test_follow_up_specific_lookup_existing(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_lookup.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": "Google Chrome", "shortcut_path": "C:\\ProgramData\\Start Menu\\Google Chrome.lnk"},
            {"name": "Visual Studio Code", "shortcut_path": "C:\\Users\\User\\Start Menu\\Visual Studio Code.lnk"},
        ]
        plan = TaskPlan(
            id="task-lookup-1",
            goal="Find installed applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Where is Visual Studio Code located?", task_mem)
        assert answer is not None
        assert "Found in previous task findings (Task 'task-lookup-1'):" in answer
        assert "Visual Studio Code" in answer
        assert "C:\\Users\\User\\Start Menu\\Visual Studio Code.lnk" in answer

    def test_follow_up_specific_lookup_missing(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_lookup_missing.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": "Google Chrome", "shortcut_path": "C:\\ProgramData\\Start Menu\\Google Chrome.lnk"},
        ]
        plan = TaskPlan(
            id="task-lookup-2",
            goal="Find installed applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Where is NonexistentApp located?", task_mem)
        assert answer is not None
        assert "'nonexistentapp' was not found in the 1 Start Menu shortcuts discovered during task 'task-lookup-2'." in answer

    def test_follow_up_works_after_restart(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_restart_follow_up.db")
        conn1 = connect_db(db_path)
        init_db(conn1)
        mem1 = TaskMemoryManager(conn1)

        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 91)
        ]
        plan = TaskPlan(
            id="task-persisted-90",
            goal="Find installed applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        mem1.save_task(plan)
        conn1.close()

        conn2 = connect_db(db_path)
        mem2 = TaskMemoryManager(conn2)
        repo2 = ConversationRepository(conn2)

        outputs: list[str] = []
        inputs = iter(["Show me the remaining applications.", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo2,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        full_text = "\n".join(outputs)
        assert "Retrieved remaining records from task 'task-persisted-90'" in full_text
        assert "26. App_26" in full_text
        assert "90. App_90" in full_text
        conn2.close()

    def test_ordinary_conversation_unaffected(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_ordinary_chat.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        assert handle_task_follow_up("What can you help me with?", task_mem) is None
        assert handle_task_follow_up("Hello Amane!", task_mem) is None
        assert handle_task_follow_up("Tell me about Python", task_mem) is None


# ==============================================================================
# 4. App Discovery Filter & Follow-Up Reliability Tests (M7.2 Patch)
# ==============================================================================


class TestAppDiscoveryReliabilityAndAnaphora:
    """Verify application discovery filter sanitization, empty-result formatting, and anaphoric follow-ups."""

    def test_filter_sanitization_rules(self) -> None:
        """Verify generic discovery terminology is stripped while application names are preserved."""
        assert sanitize_app_filter("Find Start Menu applications on my Windows computer.") is None
        assert sanitize_app_filter("Find Start Menu applications") is None
        assert sanitize_app_filter("Find installed applications") is None
        assert sanitize_app_filter("List applications on my computer") is None
        assert sanitize_app_filter("Show Start Menu shortcuts") is None
        assert sanitize_app_filter("Start Menu") is None
        assert sanitize_app_filter("installed") is None
        assert sanitize_app_filter("applications") is None

        # Legitimate application names preserved
        assert sanitize_app_filter("Find Chrome") == "Chrome"
        assert sanitize_app_filter("Find Visual Studio Code") == "Visual Studio Code"
        assert sanitize_app_filter("Find applications containing Code") == "Code"
        assert sanitize_app_filter("Chrome") == "Chrome"
        assert sanitize_app_filter("Visual Studio Code") == "Visual Studio Code"
        assert sanitize_app_filter("Chrome in start menu") == "Chrome"

    def test_app_discovery_tool_ignores_generic_discovery_filter(self) -> None:
        """AppDiscoveryTool should treat generic discovery filters as unfiltered."""
        tool = AppDiscoveryTool()
        args = {"filter_query": "Start Menu"}
        results = tool.execute(args)
        # Should return all unique shortcuts on this Windows machine (>25)
        assert len(results) >= 25
        assert args.get("filter_query") is None

    def test_app_discovery_tool_applies_legitimate_filter(self) -> None:
        """AppDiscoveryTool should preserve legitimate filters (e.g. Chrome)."""
        tool = AppDiscoveryTool()
        args = {"filter_query": "Chrome"}
        results = tool.execute(args)
        # All returned items should match chrome
        assert len(results) >= 1
        assert any("chrome" in r["name"].lower() for r in results)
        assert args.get("filter_query") == "Chrome"

    def test_empty_unfiltered_result_reporting(self) -> None:
        text, total, displayed = format_tool_result("app_discovery", [], arguments={})
        assert total == 0
        assert displayed == 0
        assert "No Start Menu shortcuts were discovered in the scanned directories." in text

    def test_empty_filtered_result_reporting(self) -> None:
        text, total, displayed = format_tool_result("app_discovery", [], arguments={"filter_query": "Chrome"})
        assert total == 0
        assert displayed == 0
        assert "No application shortcuts matching the filter 'Chrome' were discovered." in text

    def test_failed_tool_execution_reporting(self) -> None:
        text, total, displayed = format_tool_result("app_discovery", [], success=False, error_message="Permission denied")
        assert total == 0
        assert displayed == 0
        assert "Tool execution failed: Permission denied" in text

    def test_malformed_tool_data_reporting(self) -> None:
        text, total, displayed = format_tool_result("app_discovery", "not-a-list")
        assert total == 0
        assert displayed == 0
        assert "Malformed tool data received: expected list, got str." in text

    def test_anaphoric_follow_up_show_their_names_and_locations(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_anaphoric_names.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": "Google Chrome", "shortcut_path": "C:\\Chrome.lnk"},
            {"name": "Visual Studio Code", "shortcut_path": "C:\\Code.lnk"},
        ]
        plan = TaskPlan(
            id="task-anaphora-1",
            goal="Find Start Menu applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Show me their names and shortcut locations.", task_mem)
        assert answer is not None
        assert "Retrieved records from previous task 'task-anaphora-1'" in answer
        assert "Google Chrome" in answer
        assert "C:\\Chrome.lnk" in answer
        assert "Visual Studio Code" in answer

    def test_anaphoric_follow_up_show_them(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_anaphoric_them.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "Discord", "shortcut_path": "C:\\Discord.lnk"}]
        plan = TaskPlan(
            id="task-them-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Show them.", task_mem)
        assert answer is not None
        assert "Retrieved records from previous task 'task-them-1'" in answer
        assert "Discord" in answer

    def test_anaphoric_follow_up_list_their_details(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_anaphoric_details.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "OBS Studio", "shortcut_path": "C:\\OBS.lnk"}]
        plan = TaskPlan(
            id="task-details-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("List their details.", task_mem)
        assert answer is not None
        assert "OBS Studio" in answer

    def test_anaphoric_follow_up_can_you_show_their_paths(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_anaphoric_paths.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "Slack", "shortcut_path": "C:\\Slack.lnk"}]
        plan = TaskPlan(
            id="task-paths-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Can you show their paths?", task_mem)
        assert answer is not None
        assert "C:\\Slack.lnk" in answer

    def test_anaphoric_follow_up_give_me_full_list(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_full_list.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [
            {"name": f"App_{i:02d}", "shortcut_path": f"C:\\Shortcuts\\App_{i:02d}.lnk"}
            for i in range(1, 35)
        ]
        plan = TaskPlan(
            id="task-full-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Give me the full list.", task_mem)
        assert answer is not None
        assert "App_01" in answer
        assert "App_34" in answer
        assert "Showing all 34 entries." in answer

    def test_anaphoric_follow_up_show_those_applications_again(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_those_apps.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "Steam", "shortcut_path": "C:\\Steam.lnk"}]
        plan = TaskPlan(
            id="task-steam-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Show me those applications again.", task_mem)
        assert answer is not None
        assert "Steam" in answer

    def test_anaphoric_follow_up_where_are_their_shortcuts_located(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_where_shortcuts.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "Word", "shortcut_path": "C:\\Word.lnk"}]
        plan = TaskPlan(
            id="task-word-1",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Where are their shortcuts located?", task_mem)
        assert answer is not None
        assert "C:\\Word.lnk" in answer

    def test_anaphoric_follow_up_does_not_trigger_discovery_scan(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_no_rescan.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        records = [{"name": "Calculator", "shortcut_path": "C:\\calc.lnk"}]
        plan = TaskPlan(
            id="task-no-scan",
            goal="Find installed apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        with patch("amane.agent.windows_tools.AppDiscoveryTool.execute") as mock_exec:
            answer = handle_task_follow_up("Show me their names and shortcut locations.", task_mem)
            assert answer is not None
            assert "Calculator" in answer
            mock_exec.assert_not_called()

    def test_anaphoric_follow_up_empty_task_explained_truthfully(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_empty_task.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        plan = TaskPlan(
            id="task-empty-1",
            goal="Find non-existent app",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover applications",
                    tool_name="app_discovery",
                    arguments={"filter_query": "GhostApp"},
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=[]),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        answer = handle_task_follow_up("Show them.", task_mem)
        assert answer is not None
        assert "completed with 0 records matching the filter 'GhostApp'" in answer

    def test_anaphoric_follow_up_ambiguous_domains_requests_clarification(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_ambig.db")
        conn = connect_db(db_path)
        init_db(conn)
        task_mem = TaskMemoryManager(conn)

        # Task 1: app_discovery
        p1 = TaskPlan(
            id="task-ambig-app",
            goal="Find apps",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=[{"name": "App1", "shortcut_path": "C:\\App1.lnk"}]),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        # Task 2: process_list
        p2 = TaskPlan(
            id="task-ambig-proc",
            goal="List processes",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="List processes",
                    tool_name="process_list",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=[{"name": "proc1.exe", "pid": 123}]),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(p1)
        task_mem.save_task(p2)

        answer = handle_task_follow_up("Show them.", task_mem)
        assert answer is not None
        assert "Multiple recent tasks have findings" in answer
        assert "Please clarify which results you would like to view" in answer

    def test_anaphoric_follow_up_works_after_restart(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "test_anaphora_restart.db")
        conn1 = connect_db(db_path)
        init_db(conn1)
        mem1 = TaskMemoryManager(conn1)

        records = [
            {"name": "Visual Studio Code", "shortcut_path": "C:\\Code.lnk"},
            {"name": "Google Chrome", "shortcut_path": "C:\\Chrome.lnk"},
        ]
        plan = TaskPlan(
            id="task-restart-anaphora",
            goal="Find Start Menu applications",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="s1",
                    title="Discover apps",
                    tool_name="app_discovery",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, data=records),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        mem1.save_task(plan)
        conn1.close()

        # Session 2
        conn2 = connect_db(db_path)
        mem2 = TaskMemoryManager(conn2)

        answer = handle_task_follow_up("Show me their names and shortcut locations.", mem2)
        assert answer is not None
        assert "Retrieved records from previous task 'task-restart-anaphora'" in answer
        assert "Visual Studio Code" in answer
        assert "C:\\Code.lnk" in answer
        conn2.close()
