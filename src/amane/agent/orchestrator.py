"""Agent Orchestrator for Amane (Milestone 6.1 / 6.2).

Coordinates TaskPlanner, TaskExecutor, and TaskMemoryManager.
Provides high-level processing of user requests through plan decomposition,
dependency-aware execution, and grounded LLM synthesis.
"""

from __future__ import annotations

import logging
from typing import Any

from amane.agent.executor import ProgressCallback, TaskExecutor
from amane.agent.formatters import format_tool_result
from amane.agent.memory import TaskMemoryManager
from amane.agent.models import (
    TaskExecutionResult,
    TaskIntent,
    TaskPlan,
    TaskStatus,
)
from amane.agent.permissions import PermissionManager, ToolCategory
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolRegistry, create_default_tool_registry

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """Central coordinator for planning, executing, and persisting agentic tasks."""

    def __init__(
        self,
        tool_registry: ToolRegistry | None = None,
        permission_manager: PermissionManager | None = None,
        task_memory: TaskMemoryManager | None = None,
        provider: Any | None = None,
        system_prompt: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.permission_manager = permission_manager or PermissionManager()
        self.tool_registry = tool_registry or create_default_tool_registry()
        self.provider = provider
        self.task_memory = task_memory
        self.system_prompt = system_prompt
        self.progress_callback = progress_callback

        self.planner = TaskPlanner(
            tool_registry=self.tool_registry,
            provider=self.provider,
        )
        self.executor = TaskExecutor(
            tool_registry=self.tool_registry,
            permission_manager=self.permission_manager,
            progress_callback=self.progress_callback,
            checkpoint=task_memory.save_task if task_memory is not None else None,
        )

        self._active_plan: TaskPlan | None = None

    @property
    def active_plan(self) -> TaskPlan | None:
        """Currently formulated or executed TaskPlan."""
        return self._active_plan

    def cancel_active_task(self, task_id: str | None = None) -> None:
        """Cancel execution of the currently running plan immediately."""
        target_id = task_id or (self._active_plan.id if self._active_plan else None)
        if target_id is not None:
            self.executor.cancel(target_id)

    def process_request(self, user_prompt: str) -> str:
        """Orchestrate end-to-end task understanding, planning, execution, and synthesis."""
        plan = self.planner.create_plan(user_prompt)

        # Check if an existing automation task is currently running
        is_background_task_running = (
            self._active_plan is not None
            and self._active_plan.status == TaskStatus.RUNNING
        )

        # Check if the incoming request is a read-only basic inspection query
        is_read_only_inspection = (
            len(plan.steps) == 1
            and plan.intent in (TaskIntent.LOCAL_INSPECTION, TaskIntent.CONVERSATIONAL)
            and self.tool_registry.get(plan.steps[0].tool_name) is not None
            and getattr(self.tool_registry.get(plan.steps[0].tool_name), "category", None) == ToolCategory.CATEGORY_A_READ_ONLY
        )

        # Only overwrite _active_plan if no background task is running or if this is a new primary task
        if not is_background_task_running or not is_read_only_inspection:
            self.executor.reset(plan.id)
            self._active_plan = plan

        # If zero steps were formulated, mark plan completed and return direct message
        if not plan.steps:
            plan.status = TaskStatus.COMPLETED
            if plan.intent == TaskIntent.CONVERSATIONAL and self.provider is not None:
                try:
                    if callable(getattr(self.provider, "chat", None)):
                        return self.provider.chat(
                            [{"role": "user", "content": user_prompt}],
                            system=self.system_prompt,
                        )
                    elif callable(getattr(self.provider, "generate", None)):
                        return self.provider.generate(user_prompt)
                except Exception as exc:
                    logger.warning("Conversational provider call failed: %s", exc)
            return f"I understand your request: '{user_prompt}'. No executable tool steps were required."

        # Execute multi-step task plan (or isolated inspection plan)
        exec_result = self.executor.execute_plan(plan)

        # Synthesize final grounded response
        response = self._synthesize_task_response(user_prompt, exec_result, current_plan=plan)

        return response

    def _synthesize_task_response(
        self,
        original_goal: str,
        exec_result: TaskExecutionResult,
        current_plan: TaskPlan | None = None,
    ) -> str:
        """Generate final user-facing response grounded strictly in verified tool outputs."""
        if exec_result.status == TaskStatus.CANCELLED:
            return "The active task was cancelled."

        if exec_result.status == TaskStatus.FAILED:
            return f"I was unable to complete the task. Failure details: {exec_result.error_message}"

        # Collect deterministic structured formatted findings
        structured_findings: list[str] = []
        external_data_present = False
        for idx, res in enumerate(exec_result.step_results, 1):
            if res.data is not None:
                tool_name = ""
                step_args = None
                plan_ref = current_plan or self._active_plan
                if plan_ref and idx - 1 < len(plan_ref.steps):
                    tool_name = plan_ref.steps[idx - 1].tool_name
                    step_args = plan_ref.steps[idx - 1].arguments
                if isinstance(res.data, dict) and isinstance(res.data.get("untrusted_external_text"), str):
                    external_data_present = True
                    lines = res.data["untrusted_external_text"].splitlines()
                    quoted = "\n".join(f"> {line}" for line in lines)
                    structured_findings.append(f"Untrusted external MCP result from {tool_name or 'external tool'}\n{quoted}")
                    continue
                fmt_text, _, _ = format_tool_result(
                    tool_name=tool_name,
                    data=res.data,
                    start_index=0,
                    limit=25,
                    arguments=step_args,
                    success=res.success,
                    error_message=res.error_message,
                )
                structured_findings.append(fmt_text)

        deterministic_data = "\n\n".join(structured_findings) if structured_findings else "Task executed successfully."
        # A local Linux system inspection is already complete and factual. Returning
        # its measurements directly avoids invented or contradictory model commentary.
        if (current_plan and len(current_plan.steps) == 1
                and current_plan.steps[0].tool_name == "get_system_info"
                and len(exec_result.step_results) == 1
                and isinstance(exec_result.step_results[0].data, dict)
                and "Linux" in str(exec_result.step_results[0].data.get("os", ""))):
            return deterministic_data
        if external_data_present:
            return deterministic_data
        context_data = deterministic_data

        commentary: str | None = None
        if self.provider is not None:
            synthesis_prompt = (
                f"You are Amane, a helpful AI assistant.\n"
                f"The user requested: '{original_goal}'.\n\n"
                f"The following actions were executed and returned these verified results:\n"
                f"{context_data}\n\n"
                f"Please provide a clean, helpful, and concise answer directly addressing the user's objective, "
                f"incorporating the facts from the steps above.\n"
                f"Strictly base your answer ONLY on the verified results provided above. "
                f"Do not invent, assume, or hallucinate any system information, applications, processes, or paths that are not present in the verified results."
            )
            try:
                if callable(getattr(self.provider, "chat", None)):
                    commentary = self.provider.chat(
                        [{"role": "user", "content": synthesis_prompt}],
                        system=self.system_prompt,
                    )
                elif callable(getattr(self.provider, "generate", None)):
                    commentary = self.provider.generate(synthesis_prompt)
            except Exception as exc:
                logger.warning("Synthesis with provider failed: %s; using direct summary", exc)

        if commentary:
            clean_c = commentary.strip()
            # If the LLM output does not include the deterministic data block, append it
            # so exact paths/counts are never omitted
            if structured_findings and not any(f in clean_c for f in structured_findings):
                return f"{clean_c}\n\n{deterministic_data}"
            return clean_c

        return (
            f"Task completed successfully in {exec_result.total_duration_seconds}s.\n\n"
            f"{deterministic_data}"
        )
