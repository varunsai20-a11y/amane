"""Task Memory and Persistence for Amane Agent (Milestone 6.3).

Provides SQLite-backed persistence for TaskPlans, StepResults, and execution audit history.
Supports:
- Atomic plan and step state transitions.
- Interrupted task detection and graceful state recovery across restarts.
- Short-term conversational context retrieval from recent task completions.
"""

from __future__ import annotations

import json
import logging
import sqlite3

import psutil
from typing import Any

from amane.agent.models import (
    StepResult,
    StepStatus,
    TaskIntent,
    TaskPlan,
    TaskStatus,
    TaskStep,
)
from amane.storage.repository import ConversationRepository

logger = logging.getLogger(__name__)

AGENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_tasks (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    intent TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS agent_task_steps (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    title TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    depends_on_json TEXT NOT NULL,
    status TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    FOREIGN KEY (task_id) REFERENCES agent_tasks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_task_owners (
    task_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    process_started REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_tasks_status
    ON agent_tasks (status);

CREATE INDEX IF NOT EXISTS idx_agent_task_steps_task_id
    ON agent_task_steps (task_id);
"""


class TaskMemoryManager:
    """Manages SQLite persistence of agent task plans, step results, and memory retrieval."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        conversation_repo: ConversationRepository | None = None,
    ) -> None:
        self.conn = conn
        self.conversation_repo = conversation_repo
        owner = psutil.Process()
        self._owner = (owner.pid, owner.create_time())
        self.init_schema()

    def init_schema(self) -> None:
        """Create agent task tables idempotently."""
        self.conn.executescript(AGENT_SCHEMA_SQL)
        self.conn.commit()

    def save_task(self, plan: TaskPlan) -> None:
        """Persist or update a task plan and its discrete steps atomically."""
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO agent_tasks (id, goal, intent, status, created_at, completed_at, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan.id,
                    plan.goal,
                    plan.intent.value,
                    plan.status.value,
                    plan.created_at,
                    plan.completed_at,
                    plan.error_message,
                ),
            )

            if plan.status == TaskStatus.RUNNING:
                self.conn.execute(
                    "INSERT OR IGNORE INTO agent_task_owners VALUES (?, ?, ?)",
                    (plan.id, *self._owner),
                )
            else:
                self.conn.execute("DELETE FROM agent_task_owners WHERE task_id = ?", (plan.id,))

            # Update steps
            for s in plan.steps:
                res_dict = None
                if s.result is not None:
                    res_dict = {
                        "success": s.result.success,
                        "data": s.result.data,
                        "error_message": s.result.error_message,
                        "output_summary": s.result.output_summary,
                        "duration_seconds": s.result.duration_seconds,
                    }

                step_row_id = f"{plan.id}_{s.id}" if not s.id.startswith(f"{plan.id}_") else s.id
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO agent_task_steps
                    (id, task_id, title, tool_name, arguments_json, depends_on_json, status, retry_count, result_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        step_row_id,
                        plan.id,
                        s.title,
                        s.tool_name,
                        json.dumps(s.arguments, ensure_ascii=False),
                        json.dumps(s.depends_on),
                        s.status.value,
                        s.retry_count,
                        json.dumps(res_dict, ensure_ascii=False) if res_dict else None,
                    ),
                )

    def get_task(self, task_id: str) -> TaskPlan | None:
        """Retrieve a task plan and its steps from SQLite."""
        cur = self.conn.execute(
            "SELECT id, goal, intent, status, created_at, completed_at, error_message FROM agent_tasks WHERE id = ?",
            (task_id,),
        )
        row = cur.fetchone()
        if not row:
            return None

        # Retrieve steps
        s_cur = self.conn.execute(
            """
            SELECT id, title, tool_name, arguments_json, depends_on_json, status, retry_count, result_json
            FROM agent_task_steps WHERE task_id = ?
            """,
            (task_id,),
        )
        steps: list[TaskStep] = []
        for s_row in s_cur.fetchall():
            res_obj = None
            if s_row["result_json"]:
                try:
                    rd = json.loads(s_row["result_json"])
                    res_obj = StepResult(
                        success=rd.get("success", False),
                        data=rd.get("data"),
                        error_message=rd.get("error_message"),
                        output_summary=rd.get("output_summary", ""),
                        duration_seconds=rd.get("duration_seconds", 0.0),
                    )
                except Exception:
                    pass

            raw_s_id = s_row["id"]
            prefix = f"{task_id}_"
            step_id = raw_s_id[len(prefix):] if raw_s_id.startswith(prefix) else raw_s_id

            steps.append(
                TaskStep(
                    id=step_id,
                    title=s_row["title"],
                    tool_name=s_row["tool_name"],
                    arguments=json.loads(s_row["arguments_json"]),
                    depends_on=json.loads(s_row["depends_on_json"]),
                    status=StepStatus(s_row["status"]),
                    retry_count=s_row["retry_count"],
                    result=res_obj,
                )
            )

        return TaskPlan(
            id=row["id"],
            goal=row["goal"],
            intent=TaskIntent(row["intent"]),
            status=TaskStatus(row["status"]),
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            error_message=row["error_message"],
            steps=steps,
        )

    def list_tasks(self, status: TaskStatus | None = None, limit: int = 20) -> list[TaskPlan]:
        """List tasks with optional status filter."""
        if status:
            cur = self.conn.execute(
                "SELECT id FROM agent_tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status.value, limit),
            )
        else:
            cur = self.conn.execute(
                "SELECT id FROM agent_tasks ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        plans: list[TaskPlan] = []
        for r in cur.fetchall():
            p = self.get_task(r["id"])
            if p:
                plans.append(p)
        return plans

    def recover_interrupted_tasks(self) -> list[TaskPlan]:
        """Find tasks interrupted by application exit or restart and transition to PAUSED."""
        rows = self.conn.execute(
            """SELECT tasks.id, owners.pid, owners.process_started
               FROM agent_tasks AS tasks LEFT JOIN agent_task_owners AS owners ON owners.task_id = tasks.id
               WHERE tasks.status = ?""",
            (TaskStatus.RUNNING.value,),
        ).fetchall()
        recovered = []
        for row in rows:
            if row["pid"] is not None:
                try:
                    if psutil.Process(row["pid"]).create_time() == row["process_started"]:
                        continue
                except psutil.AccessDenied:
                    continue
                except psutil.NoSuchProcess:
                    pass
            with self.conn:
                updated = self.conn.execute(
                    """UPDATE agent_tasks SET status = ?, error_message = ?
                       WHERE id = ? AND status = ?""",
                    (TaskStatus.PAUSED.value,
                     "Interrupted. Inspect in-progress steps before starting another action.",
                     row["id"], TaskStatus.RUNNING.value),
                )
                if updated.rowcount:
                    self.conn.execute("DELETE FROM agent_task_owners WHERE task_id = ?", (row["id"],))
            if updated.rowcount:
                recovered.append(self.get_task(row["id"]))
                logger.info("Recovered an interrupted task to PAUSED state.")
        return recovered

    def retrieve_context_summary(self, max_tasks: int = 3) -> str:
        """Retrieve recent completed tasks formatted as background memory context."""
        recent = self.list_tasks(status=TaskStatus.COMPLETED, limit=max_tasks)
        if not recent:
            return ""

        lines = ["[Agent Task History]"]
        for p in reversed(recent):
            lines.append(f"- Task '{p.id}': {p.goal} (Status: {p.status.value})")
            for s in p.steps:
                if s.result:
                    summary = s.result.output_summary or f"Tool '{s.tool_name}' executed."
                    if isinstance(s.result.data, list):
                        summary += f" ({len(s.result.data)} items recorded)"
                    lines.append(f"  * Step '{s.title}' [{s.tool_name}]: {summary}")
        return "\n".join(lines)
