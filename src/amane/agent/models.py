"""Core models and schemas for Amane Agent Orchestration and Planning (Milestone 6.1).

Defines structured representations for intents, task steps, execution lifecycle,
plans, and execution results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


class TaskIntent(str, Enum):
    """Classified user request intent."""

    CONVERSATIONAL = "CONVERSATIONAL"
    INFORMATION_RESEARCH = "INFORMATION_RESEARCH"
    LOCAL_INSPECTION = "LOCAL_INSPECTION"
    FILE_OPERATION = "FILE_OPERATION"
    MULTI_STEP_TASK = "MULTI_STEP_TASK"
    CAREER_WORKFLOW = "CAREER_WORKFLOW"
    UNKNOWN = "UNKNOWN"


class StepStatus(str, Enum):
    """Lifecycle status for a discrete task step."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    WAITING_CONFIRMATION = "WAITING_CONFIRMATION"


class TaskStatus(str, Enum):
    """Lifecycle status for a high-level agent task."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class StepResult:
    """Outcome of a single executed step."""

    success: bool
    data: Any = None
    error_message: str | None = None
    output_summary: str = ""
    duration_seconds: float = 0.0


@dataclass
class TaskStep:
    """A discrete, planned operation within a task execution plan."""

    id: str = field(default_factory=lambda: f"step-{uuid.uuid4().hex[:8]}")
    title: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING
    depends_on: list[str] = field(default_factory=list)
    result: StepResult | None = None
    max_retries: int = 2
    retry_count: int = 0
    requires_confirmation: bool = False
    confirmation_prompt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize step to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "status": self.status.value,
            "depends_on": self.depends_on,
            "requires_confirmation": self.requires_confirmation,
            "confirmation_prompt": self.confirmation_prompt,
            "retry_count": self.retry_count,
            "result": {
                "success": self.result.success,
                "output_summary": self.result.output_summary,
                "error_message": self.result.error_message,
                "duration_seconds": self.result.duration_seconds,
            }
            if self.result
            else None,
        }


@dataclass
class TaskPlan:
    """Structured multi-step plan decomposed from a user prompt."""

    id: str = field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    goal: str = ""
    intent: TaskIntent = TaskIntent.UNKNOWN
    steps: list[TaskStep] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: str | None = None
    error_message: str | None = None

    @property
    def is_complete(self) -> bool:
        """True if all steps have succeeded or been skipped."""
        return bool(
            self.steps
            and all(s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED) for s in self.steps)
        )

    @property
    def is_failed(self) -> bool:
        """True if any step failed without recovery."""
        return any(s.status == StepStatus.FAILED for s in self.steps)

    @property
    def next_executable_step(self) -> TaskStep | None:
        """Return the next pending step whose dependencies are satisfied."""
        completed_step_ids = {
            s.id for s in self.steps if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        }
        for s in self.steps:
            if s.status == StepStatus.PENDING:
                if not s.depends_on or all(dep in completed_step_ids for dep in s.depends_on):
                    return s
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize plan to dictionary."""
        return {
            "id": self.id,
            "goal": self.goal,
            "intent": self.intent.value,
            "status": self.status.value,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error_message": self.error_message,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class TaskExecutionResult:
    """Final outcome summary for a completed or terminated agent task."""

    task_id: str
    goal: str
    status: TaskStatus
    summary: str
    step_results: list[StepResult] = field(default_factory=list)
    total_duration_seconds: float = 0.0
    error_message: str | None = None
