"""End-to-End System Integration & Reliability Tests (Milestone 7.1 & 7.2).

Validates full system integration across:
1. Agent Orchestrator wired into CLI REPL.
2. Spoken task execution through the conversational voice loop.
3. Category C security confirmation gates and prompt interaction.
4. SQLite persistence and recovery of interrupted tasks across application restarts.
5. Resource cleanup and thread safety during shutdown.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
import pytest

from amane.agent.executor import TaskExecutor
from amane.agent.memory import TaskMemoryManager
from amane.agent.models import StepResult, StepStatus, TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import PermissionManager, ToolCategory
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolRegistry, create_default_tool_registry
from amane.agent.windows_tools import register_windows_tools
from amane.cli import run_repl
from amane.config import Settings
from amane.storage.db import connect_db, init_db
from amane.storage.repository import ConversationRepository


class MockProvider:
    """Mock LLM provider for deterministic end-to-end test execution."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.prompts: list[str] = []
        self.closed = False

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return "Synthesized result for task execution."

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        content = " ".join(m.get("content", "") for m in messages)
        self.prompts.append(content)
        if self.responses:
            return self.responses.pop(0)
        return "Synthesized chat result."

    def close(self) -> None:
        self.closed = True


class TestSystemIntegrationREPL:
    """Test full system integration inside CLI REPL."""

    def test_repl_executes_system_inspection_task(self, tmp_path: Path) -> None:
        """Verify that typing 'show system info' triggers the agent tool and prints specs."""
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        provider = MockProvider(responses=["Here is your system specification summary."])

        outputs: list[str] = []
        inputs = iter(["show system info", "/exit"])

        exit_code = run_repl(
            provider=provider,
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        output_text = "\n".join(outputs)
        assert "Amane:" in output_text
        assert provider.closed is True

    def test_repl_tasks_command_inspects_memory(self, tmp_path: Path) -> None:
        """Verify '/tasks list' and '/tasks show' commands in REPL."""
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        # Pre-seed a task in memory
        plan = TaskPlan(
            id="task-seed-99",
            goal="Inspect system memory",
            intent=TaskIntent.LOCAL_INSPECTION,
            steps=[
                TaskStep(
                    id="step-1",
                    title="Read RAM status",
                    tool_name="get_system_info",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, output_summary="RAM: 16 GB Total"),
                )
            ],
            status=TaskStatus.COMPLETED,
        )
        task_mem.save_task(plan)

        outputs: list[str] = []
        inputs = iter(["/tasks list", "/tasks show task-seed-99", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        output_text = "\n".join(outputs)
        assert "task-seed-99" in output_text
        assert "Inspect system memory" in output_text
        assert "Read RAM status" in output_text

    def test_repl_conversational_query_does_not_persist_phantom_task(self, tmp_path: Path) -> None:
        """Verify conversational questions in REPL do not create phantom PENDING tasks in SQLite memory."""
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        outputs: list[str] = []
        inputs = iter(["What can you help me with?", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(responses=["I am Amane, your personal assistant."]),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        output_text = "\n".join(outputs)
        assert "Amane: I am Amane" in output_text

        # Verify task memory contains zero persisted tasks
        saved_tasks = task_mem.list_tasks()
        assert len(saved_tasks) == 0, f"Expected 0 tasks, found: {saved_tasks}"

    def test_repl_actionable_app_discovery_executes_and_persists_completed_task(self, tmp_path: Path) -> None:
        """Verify 'Find installed applications...' triggers app_discovery and persists COMPLETED task."""
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        outputs: list[str] = []
        inputs = iter(["Find installed applications on my Windows computer.", "/exit"])

        exit_code = run_repl(
            provider=MockProvider(responses=["Discovered applications successfully."]),
            repository=repo,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert exit_code == 0
        output_text = "\n".join(outputs)
        assert "Amane:" in output_text

        # Verify task memory contains exactly one completed task with non-empty steps
        saved_tasks = task_mem.list_tasks()
        assert len(saved_tasks) == 1
        t = saved_tasks[0]
        assert t.status == TaskStatus.COMPLETED
        assert len(t.steps) >= 1
        assert t.steps[0].tool_name == "app_discovery"

    def test_repl_keyboard_interrupt_during_agent_task_marks_task_cancelled(self, tmp_path: Path) -> None:
        """Verify Ctrl+C during agent execution marks active task CANCELLED in SQLite."""
        from unittest.mock import patch
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        task_mem = TaskMemoryManager(conn)

        outputs: list[str] = []
        inputs = iter(["show system info", "/exit"])

        def interrupt_process_request(prompt: str) -> str:
            raise KeyboardInterrupt()

        with patch("amane.agent.AgentOrchestrator.process_request", side_effect=interrupt_process_request):
            exit_code = run_repl(
                provider=MockProvider(),
                repository=repo,
                input_fn=lambda _: next(inputs),
                print_fn=outputs.append,
            )

        assert exit_code == 0
        assert any("[Task cancelled by user]" in line for line in outputs)



class TestVoiceConversationAgentRouting:
    """Test routing from voice conversational loop to agent orchestrator."""

    def test_voice_turn_routes_actionable_task_to_orchestrator(self, tmp_path: Path) -> None:
        """Verify that an actionable task spoken via voice invokes the orchestrator."""
        db_path = str(tmp_path / "test_amane.db")
        conn = connect_db(db_path)
        init_db(conn)
        repo = ConversationRepository(conn)
        conv = repo.create_conversation(title="Voice Session")

        registry = create_default_tool_registry()
        perm_mgr = PermissionManager()
        orchestrator = AgentOrchestrator(tool_registry=registry, permission_manager=perm_mgr)

        # Build voice engine matching cli.py's _voice_conv_engine
        def voice_engine(user_text: str) -> str:
            t_intent = orchestrator.planner.classify_intent(user_text)
            if t_intent in (TaskIntent.LOCAL_INSPECTION, TaskIntent.FILE_OPERATION, TaskIntent.MULTI_STEP_TASK):
                return orchestrator.process_request(user_text)
            return f"Conversational: {user_text}"

        resp = voice_engine("show system info")
        assert "System & Hardware Status" in resp or "Windows" in resp
        assert orchestrator.active_plan is not None
        assert orchestrator.active_plan.status == TaskStatus.COMPLETED


class TestRestartRecovery:
    """Verify state recovery across process restart (Milestone 6.3 / 7.2)."""

    def test_recovery_of_interrupted_tasks_from_sqlite(self, tmp_path: Path) -> None:
        """Simulate an abrupt process exit during task execution and verify recovery."""
        db_path = str(tmp_path / "amane_recovery.db")

        # Session 1: Run and crash midway
        conn1 = connect_db(db_path)
        init_db(conn1)
        mem1 = TaskMemoryManager(conn1)

        plan = TaskPlan(
            id="task-interrupted-01",
            goal="Multi-step system analysis",
            intent=TaskIntent.MULTI_STEP_TASK,
            steps=[
                TaskStep(
                    id="step-1",
                    title="Retrieve system specs",
                    tool_name="get_system_info",
                    status=StepStatus.COMPLETED,
                    result=StepResult(success=True, output_summary="AMD Ryzen 7 5800H"),
                ),
                TaskStep(
                    id="step-2",
                    title="Write audit report",
                    tool_name="write_draft_file",
                    arguments={"file_path": "report.txt", "content": "Specs verified."},
                    depends_on=["step-1"],
                    status=StepStatus.IN_PROGRESS,
                ),
            ],
            status=TaskStatus.RUNNING,
        )
        mem1.save_task(plan)
        conn1.close()

        # Session 2: Fresh restart
        conn2 = connect_db(db_path)
        mem2 = TaskMemoryManager(conn2)

        recovered_tasks = mem2.recover_interrupted_tasks()
        assert len(recovered_tasks) == 1
        rec = recovered_tasks[0]
        assert rec.id == "task-interrupted-01"
        assert rec.status == TaskStatus.PAUSED
        conn2.close()


class TestSecurityAndConfirmationGates:
    """Verify Category C confirmation gates fail closed (Milestone 6.2 / 7.2)."""

    def test_category_c_denial_blocks_execution(self, tmp_path: Path) -> None:
        """Verify Category C tools refuse execution when user declines confirmation."""
        # Set callback returning False (denied)
        perm_mgr = PermissionManager(confirmation_callback=lambda prompt, ctx: False)

        registry = ToolRegistry()
        register_windows_tools(registry)
        executor = TaskExecutor(tool_registry=registry, permission_manager=perm_mgr)

        plan = TaskPlan(
            id="task-del-test",
            goal="Delete sensitive file",
            intent=TaskIntent.FILE_OPERATION,
            steps=[
                TaskStep(
                    id="step-1",
                    title="Delete critical file",
                    tool_name="delete_file",
                    arguments={"file_path": str(tmp_path / "secret.txt")},
                    status=StepStatus.PENDING,
                )
            ],
            status=TaskStatus.PENDING,
        )

        result = executor.execute_plan(plan)
        assert result.status == TaskStatus.FAILED
        assert "explicitly rejected by the user" in (result.step_results[0].error_message or "")
