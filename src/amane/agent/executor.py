"""Task execution engine with dependency resolution, error recovery, and progress reporting (Milestone 6.1 & Checkpoints 2B.4–2B.8.2).

Executes steps from a TaskPlan, enforces authorization boundaries, performs retries on transient errors,
resolves dynamic step dependencies recursively, rejects unresolved references, and emits user-facing progress callbacks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
import time
from typing import Any, Callable

from amane.agent.models import (
    StepResult,
    StepStatus,
    TaskExecutionResult,
    TaskPlan,
    TaskStatus,
    TaskStep,
)
from amane.agent.file_access import FileAccessError
from amane.agent.permissions import PermissionDeniedError, PermissionManager, ToolCategory
from amane.agent.tools import ToolError, ToolRegistry, ToolValidationError
from amane.storage.career_repository import JobNotFoundError

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[TaskStep, str], None]


class TaskExecutor:
    """Executes multi-step plans with permission checks, retries, and monitoring."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        permission_manager: PermissionManager,
        progress_callback: ProgressCallback | None = None,
        checkpoint: Callable[[TaskPlan], None] | None = None,
    ) -> None:
        self.tool_registry = tool_registry
        self.permission_manager = permission_manager
        self.progress_callback = progress_callback
        self._checkpoint = checkpoint or (lambda _plan: None)
        self._cancelled = False
        self._cancelled_tasks: set[str] = set()

    def cancel(self, task_id: str | None = None) -> None:
        """Signal cancellation of tasks. If task_id is given, cancel only that task."""
        if task_id:
            self._cancelled_tasks.add(str(task_id))
        else:
            self._cancelled = True

    def reset(self, task_id: str | None = None) -> None:
        """Reset execution state for a fresh task."""
        if task_id:
            self._cancelled_tasks.discard(str(task_id))
        else:
            self._cancelled = False
            self._cancelled_tasks.clear()

    def is_task_cancelled(self, task_id: str | None) -> bool:
        """Check if global cancellation or this specific task was cancelled."""
        if self._cancelled:
            return True
        if task_id and str(task_id) in self._cancelled_tasks:
            return True
        return False

    def execute_plan(self, plan: TaskPlan) -> TaskExecutionResult:
        """Execute all steps in plan in topological/dependency order."""
        t0 = time.perf_counter()
        step_results: list[StepResult] = []
        if plan.status != TaskStatus.PENDING:
            raise ValueError("This task is closed or paused. Inspect its recorded outcome before planning another action.")

        if self.is_task_cancelled(plan.id):
            plan.status = TaskStatus.CANCELLED
            plan.completed_at = datetime.now(timezone.utc).isoformat()
            for s in plan.steps:
                if s.status == StepStatus.PENDING:
                    s.status = StepStatus.SKIPPED
            self._checkpoint(plan)
            return TaskExecutionResult(
                task_id=plan.id,
                goal=plan.goal,
                status=TaskStatus.CANCELLED,
                summary="Task was cancelled by user.",
                step_results=step_results,
                total_duration_seconds=0.0,
            )

        plan.status = TaskStatus.RUNNING
        self._checkpoint(plan)

        self._emit_progress(
            None, f"Beginning execution of task '{plan.id}': {plan.goal}"
        )

        while True:
            if self.is_task_cancelled(plan.id):
                plan.status = TaskStatus.CANCELLED
                plan.completed_at = datetime.now(timezone.utc).isoformat()
                for s in plan.steps:
                    if s.status == StepStatus.PENDING:
                        s.status = StepStatus.SKIPPED
                self._checkpoint(plan)
                return TaskExecutionResult(
                    task_id=plan.id,
                    goal=plan.goal,
                    status=TaskStatus.CANCELLED,
                    summary="Task was cancelled by user.",
                    step_results=step_results,
                    total_duration_seconds=round(time.perf_counter() - t0, 3),
                )

            step = plan.next_executable_step
            if step is None:
                # All steps resolved or remaining steps blocked
                break

            result = self._execute_step(step, plan=plan)
            self._checkpoint(plan)
            step_results.append(result)

            if self.is_task_cancelled(plan.id):
                continue

            if not result.success:
                plan.status = TaskStatus.FAILED
                plan.error_message = result.error_message
                plan.completed_at = datetime.now(timezone.utc).isoformat()
                self._checkpoint(plan)
                return TaskExecutionResult(
                    task_id=plan.id,
                    goal=plan.goal,
                    status=TaskStatus.FAILED,
                    summary=f"Task failed at step '{step.title}': {result.error_message}",
                    step_results=step_results,
                    total_duration_seconds=round(time.perf_counter() - t0, 3),
                    error_message=result.error_message,
                )

        total_time = round(time.perf_counter() - t0, 3)
        plan.status = TaskStatus.COMPLETED
        plan.completed_at = datetime.now(timezone.utc).isoformat()
        self._checkpoint(plan)
        summary = f"Successfully executed all {len(plan.steps)} steps for task '{plan.goal}'."

        self._emit_progress(None, f"[Completed] {summary} (Duration: {total_time}s)")

        return TaskExecutionResult(
            task_id=plan.id,
            goal=plan.goal,
            status=TaskStatus.COMPLETED,
            summary=summary,
            step_results=step_results,
            total_duration_seconds=total_time,
        )

    def _resolve_single_ref(
        self,
        ref: str,
        completed_by_id: dict[str, TaskStep],
        completed_steps: list[TaskStep],
        step_title: str = "",
    ) -> Any:
        """Resolve a dot/bracket separated reference like '$prev.best_job_id', '$prev.job_search.job_ids', '$step-1.job_ids'."""
        if not ref.startswith("$"):
            return None

        m = re.match(r"^(\$(?:prev|step-\d+|[a-zA-Z0-9_-]+))((?:\.[a-zA-Z0-9_-]+|\[\d+\])*)$", ref)
        if not m:
            prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
            if step_title:
                prefix += f" in step '{step_title}'"
            raise ToolValidationError(f"{prefix}. Malformed reference expression.")

        root = m.group(1)
        path_str = m.group(2)

        tokens: list[str] = []
        if path_str:
            raw_tokens = re.findall(r"\.([a-zA-Z0-9_-]+)|\[(\d+)\]", path_str)
            for dot_tok, bracket_tok in raw_tokens:
                tokens.append(dot_tok if dot_tok else bracket_tok)

        step: TaskStep | None = None
        tokens_to_resolve = list(tokens)

        if root == "$prev":
            # Check if tokens[0] is an explicit named step / tool name
            if tokens_to_resolve:
                cand_name = tokens_to_resolve[0].lower()
                named_step = next(
                    (s for s in reversed(completed_steps)
                     if s.tool_name.lower() == cand_name
                     or s.id.lower() == cand_name
                     or re.sub(r"[^a-z0-9]", "", s.title.lower()) == re.sub(r"[^a-z0-9]", "", cand_name)),
                    None,
                )
                if named_step:
                    is_dict_field = (
                        isinstance(named_step.result.data, dict)
                        and cand_name in named_step.result.data
                    )
                    if not is_dict_field:
                        step = named_step
                        tokens_to_resolve = tokens_to_resolve[1:]

            if step is None:
                # Career domain backward search if targeting career keys
                career_keys = {"job_id", "job_ids", "best_job_id", "best_match", "ranked_jobs", "jobs"}
                if tokens_to_resolve and any(t in career_keys for t in tokens_to_resolve):
                    step = next(
                        (s for s in reversed(completed_steps) if s.tool_name.startswith("job_") or s.tool_name in ("job_search", "job_get_details", "job_match")),
                        None,
                    )
                if step is None and completed_steps:
                    step = completed_steps[-1]

            if step is None:
                prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
                if step_title:
                    prefix += f" in step '{step_title}'"
                raise ToolValidationError(
                    f"{prefix}. No previous completed step found in execution context."
                )

        elif root.startswith("$step-"):
            step_id = root[1:]
            step = completed_by_id.get(step_id)
            if step is None:
                prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
                if step_title:
                    prefix += f" in step '{step_title}'"
                raise ToolValidationError(
                    f"{prefix}. Referenced step '{root}' was not found in completed execution steps."
                )
            if tokens_to_resolve:
                cand_name = tokens_to_resolve[0].lower()
                if cand_name == step.tool_name.lower():
                    is_dict_field = isinstance(step.result.data, dict) and cand_name in step.result.data
                    if not is_dict_field:
                        tokens_to_resolve = tokens_to_resolve[1:]

        else:
            # root is a tool name or step identifier (e.g. $job_search)
            cand_name = root[1:].lower()
            step = next(
                (s for s in reversed(completed_steps)
                 if s.tool_name.lower() == cand_name
                 or s.id.lower() == cand_name
                 or re.sub(r"[^a-z0-9]", "", s.title.lower()) == re.sub(r"[^a-z0-9]", "", cand_name)),
                None,
            )
            if step is None:
                prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
                if step_title:
                    prefix += f" in step '{step_title}'"
                raise ToolValidationError(
                    f"{prefix}. Referenced step or tool '{root}' was not found in completed execution steps."
                )

        if not step or not step.result or not step.result.success:
            prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
            if step_title:
                prefix += f" in step '{step_title}'"
            raise ToolValidationError(
                f"{prefix}. Step '{step.title if step else root}' did not succeed or has no result."
            )

        if getattr(self.tool_registry.get(step.tool_name), "external_result", False):
            raise ToolValidationError("External MCP output cannot supply arguments to another tool.")
        val = step.result.data
        if not tokens_to_resolve:
            return val

        prefix = f"Parameter resolution error: Unresolved reference expression '{ref}'"
        if step_title:
            prefix += f" in step '{step_title}'"

        for p in tokens_to_resolve:
            if val is None:
                return None

            if isinstance(val, list):
                if p.isdigit():
                    idx = int(p)
                    if 0 <= idx < len(val):
                        val = val[idx]
                    else:
                        raise ToolValidationError(
                            f"{prefix}. Index {idx} out of range (list length: {len(val)})."
                        )
                elif p == "job_ids":
                    val = [item["job_id"] for item in val if isinstance(item, dict) and "job_id" in item]
                elif p in ("jobs", "results", "data", "items"):
                    val = val
                elif p in ("job_id", "best_job_id", "first_job_id"):
                    if len(val) > 0 and isinstance(val[0], dict):
                        val = val[0].get("job_id")
                    elif len(val) == 0:
                        val = None
                    else:
                        raise ToolValidationError(
                            f"{prefix}. Cannot extract '{p}' from list."
                        )
                elif p in ("best_match", "first"):
                    val = val[0] if len(val) > 0 else None
                elif hasattr(val, p):
                    val = getattr(val, p)
                elif len(val) > 0 and isinstance(val[0], dict) and p in val[0]:
                    val = val[0].get(p)
                else:
                    raise ToolValidationError(
                        f"{prefix}. Field '{p}' does not exist on output of step '{step.title}'."
                    )

            elif isinstance(val, dict):
                if p in val:
                    val = val[p]
                elif p == "best_job_id":
                    val = (
                        (val.get("best_match", {}).get("job_id") if isinstance(val.get("best_match"), dict) else None)
                        or val.get("best_job_id")
                        or val.get("job_id")
                        or (val.get("ranked_jobs")[0].get("job_id") if val.get("ranked_jobs") and isinstance(val.get("ranked_jobs"), list) and val.get("ranked_jobs") else None)
                    )
                    if val is None and not any(k in val for k in ("best_match", "best_job_id", "job_id", "ranked_jobs")):
                        raise ToolValidationError(
                            f"{prefix}. Field 'best_job_id' not found in dictionary output from step '{step.title}'. Available fields: {list(val.keys())}"
                        )
                elif p == "job_id":
                    val = (
                        (val.get("best_match", {}).get("job_id") if isinstance(val.get("best_match"), dict) else None)
                        or val.get("best_job_id")
                        or val.get("job_id")
                        or (val.get("ranked_jobs")[0].get("job_id") if val.get("ranked_jobs") and isinstance(val.get("ranked_jobs"), list) and val.get("ranked_jobs") else None)
                    )
                    if val is None and not any(k in val for k in ("best_match", "best_job_id", "job_id", "ranked_jobs")):
                        raise ToolValidationError(
                            f"{prefix}. Field 'job_id' not found in dictionary output from step '{step.title}'. Available fields: {list(val.keys())}"
                        )
                elif p == "job_ids":
                    if "job_ids" in val:
                        val = val["job_ids"]
                    elif "ranked_jobs" in val and isinstance(val["ranked_jobs"], list):
                        val = [j.get("job_id") for j in val["ranked_jobs"] if isinstance(j, dict) and "job_id" in j]
                    elif "jobs" in val and isinstance(val["jobs"], list):
                        val = [j.get("job_id") for j in val["jobs"] if isinstance(j, dict) and "job_id" in j]
                    elif "job_id" in val and val["job_id"]:
                        val = [val["job_id"]]
                    elif "best_job_id" in val and val["best_job_id"]:
                        val = [val["best_job_id"]]
                    else:
                        raise ToolValidationError(
                            f"{prefix}. Field 'job_ids' not found in dictionary output from step '{step.title}'. Available fields: {list(val.keys())}"
                        )
                elif p == "best_match":
                    val = val.get("best_match") or (val.get("ranked_jobs")[0] if val.get("ranked_jobs") and isinstance(val.get("ranked_jobs"), list) and val.get("ranked_jobs") else None)
                    if val is None and "best_match" not in val and "ranked_jobs" not in val:
                        raise ToolValidationError(
                            f"{prefix}. Field 'best_match' not found in dictionary output from step '{step.title}'. Available fields: {list(val.keys())}"
                        )
                else:
                    raise ToolValidationError(
                        f"{prefix}. Field '{p}' does not exist on output of step '{step.title}'. Available fields: {list(val.keys())}"
                    )
            else:
                raise ToolValidationError(
                    f"{prefix}. Cannot access field '{p}': output of step '{step.title}' is a primitive ({type(val).__name__})."
                )

        return val

    def _resolve_data_structure(
        self,
        val: Any,
        completed_by_id: dict[str, TaskStep],
        completed_steps: list[TaskStep],
        step_title: str = "",
    ) -> Any:
        """Recursively resolve dynamic reference expressions in dicts, lists, and strings."""
        if isinstance(val, dict):
            resolved_dict: dict[str, Any] = {}
            for k, v in val.items():
                res_v = self._resolve_data_structure(v, completed_by_id, completed_steps, step_title=step_title)
                if (k == "job_id" or k.endswith("_job_id")) and isinstance(res_v, dict):
                    res_v = res_v.get("job_id") or res_v.get("best_job_id") or res_v.get("id") or res_v
                resolved_dict[k] = res_v
            return resolved_dict
        elif isinstance(val, list):
            res_list: list[Any] = []
            for item in val:
                resolved = self._resolve_data_structure(item, completed_by_id, completed_steps, step_title=step_title)
                if isinstance(resolved, list):
                    res_list.extend(resolved)
                else:
                    res_list.append(resolved)
            return res_list
        elif isinstance(val, str):
            # 1. Exact reference expression (e.g. "$prev.best_job_id", "$prev.job_search.job_ids", "$step-1.job_ids")
            if val.startswith(("$prev", "$step-")) or re.match(r"^\$[a-zA-Z_][a-zA-Z0-9_-]*(?:\.[a-zA-Z0-9_-]+|\[\d+\])+$", val):
                return self._resolve_single_ref(val, completed_by_id, completed_steps, step_title=step_title)

            # 2. String template with embedded references (e.g. "show $prev.best_job_id")
            if "$prev" in val or "$step-" in val:
                def _replace(match: re.Match[str]) -> str:
                    sub_ref = match.group(0)
                    r = self._resolve_single_ref(sub_ref, completed_by_id, completed_steps, step_title=step_title)
                    return str(r) if r is not None else ""

                replaced = re.sub(r"\$(?:prev|step-\d+|[a-zA-Z0-9_-]+)(?:\.[a-zA-Z0-9_-]+|\[\d+\])*", _replace, val)
                return replaced

            return val
        return val

    def _validate_no_unresolved_references(self, val: Any, step_title: str) -> None:
        """Scan arguments recursively and reject unresolved reference expressions before tool execution."""
        if isinstance(val, dict):
            for v in val.values():
                self._validate_no_unresolved_references(v, step_title)
        elif isinstance(val, list):
            for item in val:
                self._validate_no_unresolved_references(item, step_title)
        elif isinstance(val, str):
            m = re.search(r"(\$(?:prev|step-\d+|[a-zA-Z_][a-zA-Z0-9_-]*)(?:\.[a-zA-Z0-9_-]+|\[\d+\])*)", val)
            if m:
                candidate = m.group(1)
                if any(candidate.startswith(p) for p in ("$prev", "$step-")) or "." in candidate:
                    raise ToolValidationError(
                        f"Unresolved reference expression '{candidate}' in step '{step_title}'. "
                        "The referenced step or field was not available in execution context."
                    )

    def _resolve_step_arguments(self, step: TaskStep, plan: TaskPlan | None = None) -> None:
        """Dynamically resolve argument placeholders and dependency outputs from completed prior steps."""
        if not plan or not plan.steps:
            return

        completed_steps = [s for s in plan.steps if s.status == StepStatus.COMPLETED and s.result and s.result.success]
        completed_by_id = {s.id: s for s in completed_steps}

        placeholders = {
            "job-1", "placeholder", "job_search_output", "best_match", "$best_match",
            "$prev", "$prev.best_match", "$prev.job_id", "$prev.best_job_id", "$prev.job_ids",
        }

        # 1. Pre-resolution domain fallback: job_match with job_id placeholder -> evaluate all discovered jobs
        if step.tool_name == "job_match":
            jid = step.arguments.get("job_id")
            jids = step.arguments.get("job_ids")
            if not jids and (not jid or (isinstance(jid, str) and jid.strip() in placeholders)):
                prior_step = next(
                    (s for s in reversed(completed_steps) if s.tool_name in ("job_get_details", "job_search")),
                    None,
                )
                if prior_step and prior_step.result and prior_step.result.data:
                    data = prior_step.result.data
                    found_ids: list[str] = []
                    if isinstance(data, list):
                        found_ids = [x["job_id"] for x in data if isinstance(x, dict) and "job_id" in x and x["job_id"]]
                    elif isinstance(data, dict):
                        found_ids = data.get("job_ids") or ([data["job_id"]] if "job_id" in data and data["job_id"] else [])
                    if found_ids:
                        step.arguments.pop("job_id", None)
                        step.arguments["job_ids"] = found_ids

        # 2. Recursive resolution of all references across dicts, lists, and strings
        step.arguments = self._resolve_data_structure(step.arguments, completed_by_id, completed_steps, step_title=step.title)

        # 3. Post-resolution domain fallbacks if arguments were omitted or remain placeholders
        if step.tool_name == "job_tailor_cv":
            jid = step.arguments.get("job_id")
            if not jid or (isinstance(jid, str) and jid.strip() in placeholders):
                prior_step = next(
                    (s for s in reversed(completed_steps) if s.tool_name in ("job_match", "job_get_details", "job_search")),
                    None,
                )
                if prior_step and prior_step.result and prior_step.result.data:
                    data = prior_step.result.data
                    resolved_id = None
                    if isinstance(data, dict):
                        best_m = data.get("best_match")
                        resolved_id = (
                            data.get("best_job_id")
                            or (best_m.get("job_id") if isinstance(best_m, dict) else None)
                            or data.get("job_id")
                        )
                        if not resolved_id and data.get("ranked_jobs"):
                            resolved_id = data["ranked_jobs"][0].get("job_id")
                    elif isinstance(data, list) and data and isinstance(data[0], dict):
                        resolved_id = data[0].get("job_id")
                    if resolved_id:
                        step.arguments["job_id"] = resolved_id

        elif step.tool_name in ("job_get_details", "job_verify"):
            jid = step.arguments.get("job_id")
            jids = step.arguments.get("job_ids")
            if not jids and (not jid or (isinstance(jid, str) and jid.strip() in placeholders)):
                prior_step = next(
                    (s for s in reversed(completed_steps) if s.tool_name in ("job_match", "job_get_details", "job_search")),
                    None,
                )
                if prior_step and prior_step.result and prior_step.result.data:
                    data = prior_step.result.data
                    if isinstance(data, dict):
                        best_m = data.get("best_match")
                        resolved_id = (
                            data.get("best_job_id")
                            or (best_m.get("job_id") if isinstance(best_m, dict) else None)
                            or data.get("job_id")
                        )
                        if resolved_id:
                            step.arguments["job_id"] = resolved_id
                    elif isinstance(data, list) and data and isinstance(data[0], dict):
                        step.arguments["job_id"] = data[0].get("job_id")

        # 4. Strictly unwrap dict/list if passed into a scalar job_id parameter
        for id_key in ("job_id", "target_job_id"):
            val = step.arguments.get(id_key)
            if isinstance(val, dict):
                extracted = val.get("job_id") or val.get("best_job_id") or val.get("id")
                if extracted and isinstance(extracted, str):
                    step.arguments[id_key] = extracted
            elif isinstance(val, list) and val and isinstance(val[0], str):
                step.arguments[id_key] = val[0]

        # 5. Strictly reject any unresolved references before tool invocation
        self._validate_no_unresolved_references(step.arguments, step.title)

    def _is_non_retryable(self, exc: Exception) -> bool:
        """Determine if an execution error is deterministic and non-retryable."""
        if isinstance(exc, FileAccessError):
            return True
        if isinstance(exc, (JobNotFoundError, ToolValidationError, PermissionDeniedError, FileNotFoundError)):
            return True

        msg = str(exc).lower()
        non_retryable_markers = (
            "job posting",
            "not found",
            "no target job",
            "permission denied",
            "validation error",
            "parameter validation",
            "parameter resolution",
            "unresolved reference",
            "unknown package action",
        )
        return any(m in msg for m in non_retryable_markers)

    def _execute_step(self, step: TaskStep, plan: TaskPlan | None = None) -> StepResult:
        """Execute an individual step with dynamic resolution, authorization, and retries."""
        step.status = StepStatus.IN_PROGRESS
        self._emit_progress(step, f"Executing: {step.title} [{step.tool_name}]")
        t_step0 = time.perf_counter()

        tool = self.tool_registry.get(step.tool_name)
        if tool is None:
            err = f"Tool '{step.tool_name}' not found in registry."
            step.status = StepStatus.FAILED
            step.result = StepResult(success=False, error_message=err)
            return step.result

        # Resolve dynamic arguments from dependencies
        try:
            self._resolve_step_arguments(step, plan=plan)
        except Exception as res_exc:
            dur = round(time.perf_counter() - t_step0, 3)
            step.status = StepStatus.FAILED
            msg = str(res_exc)
            if not msg.startswith("Parameter resolution error"):
                msg = f"Parameter resolution error: {msg}"
            step.result = StepResult(
                success=False,
                error_message=msg,
                duration_seconds=dur,
            )
            self._emit_progress(step, f"[Failed] {step.title}: {res_exc}")
            return step.result

        # Skip optional downstream step if target job is missing (e.g. zero qualifying results)
        if step.tool_name in ("job_tailor_cv", "job_verify", "job_apply"):
            jid = step.arguments.get("job_id")
            if not jid:
                dur = round(time.perf_counter() - t_step0, 3)
                step.status = StepStatus.SKIPPED
                step.result = StepResult(
                    success=True,
                    data={"skipped": True, "reason": f"No actionable job opportunity available for {step.tool_name}."},
                    output_summary=f"Skipped '{step.title}': No actionable best match.",
                    duration_seconds=dur,
                )
                self._emit_progress(step, f"[Skipped] {step.title}: No actionable job match available.")
                return step.result

        # Validate external arguments before displaying the exact payload for approval.
        external = getattr(tool, "private_audit_arguments", False)
        if external:
            try:
                step.arguments = tool.validate(step.arguments)
            except Exception:
                step.status = StepStatus.FAILED
                step.result = StepResult(success=False, error_message="External tool argument validation failed.")
                return step.result

        # Authorization check
        try:
            self.permission_manager.check_authorization(
                tool_name=step.tool_name,
                category=tool.category,
                arguments=step.arguments,
                description=tool.approval_description if external else step.title,
                **({"private_audit_arguments": True} if external else {}),
            )
        except PermissionDeniedError as p_err:
            step.status = StepStatus.FAILED
            step.result = StepResult(success=False, error_message=str(p_err))
            self._emit_progress(step, f"[Permission Denied] {p_err}")
            return step.result
        except Exception as auth_exc:
            step.status = StepStatus.FAILED
            step.result = StepResult(success=False, error_message=f"Authorization failure: {auth_exc}")
            return step.result

        # Argument validation
        try:
            _, validated_args = self.tool_registry.validate_call(step.tool_name, step.arguments)
        except Exception as val_exc:
            step.status = StepStatus.FAILED
            step.result = StepResult(success=False, error_message=f"Parameter validation error: {val_exc}")
            return step.result

        # Record the attempt before crossing the boundary. If the process stops
        # here, the outcome may be unknown and this plan cannot be replayed.
        if plan is not None:
            self._checkpoint(plan)
        if self.is_task_cancelled(plan.id if plan else None):
            step.status = StepStatus.SKIPPED
            step.result = StepResult(success=False, error_message="Task cancelled before tool execution.")
            return step.result

        # Only read-only tools may retry an ambiguous failure.
        attempt = 0
        last_error = None

        while attempt <= step.max_retries:
            attempt += 1
            step.retry_count = attempt - 1
            try:
                if external:
                    out = tool.execute_authorized(validated_args, lambda: self.is_task_cancelled(plan.id if plan else None))
                else:
                    out = tool.execute(validated_args)
                dur = round(time.perf_counter() - t_step0, 3)
                step.status = StepStatus.COMPLETED
                step.result = StepResult(
                    success=True,
                    data=out,
                    output_summary=f"Tool '{step.tool_name}' succeeded.",
                    duration_seconds=dur,
                )
                self._emit_progress(step, f"[Done] {step.title} ({dur}s)")
                return step.result
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Error executing step '%s' (attempt %d/%d): %s",
                    step.id,
                    attempt,
                    step.max_retries + 1,
                    type(exc).__name__,
                )
                if (tool.category != ToolCategory.CATEGORY_A_READ_ONLY or getattr(tool, "no_retry", False)
                        or self._is_non_retryable(exc) or self.is_task_cancelled(plan.id if plan else None)):
                    logger.info("Deterministic non-retryable failure detected for step '%s'; halting retries immediately.", step.id)
                    dur = round(time.perf_counter() - t_step0, 3)
                    step.status = StepStatus.FAILED
                    step.result = StepResult(
                        success=False,
                        error_message=f"Execution failed: {last_error}",
                        duration_seconds=dur,
                    )
                    self._emit_progress(step, f"[Failed] {step.title}: {last_error}")
                    return step.result

                if attempt <= step.max_retries:
                    self._emit_progress(step, f"[Retry {attempt}] Transient failure: {exc}. Retrying...")
                    time.sleep(0.05 * attempt)

        # Retries exhausted
        dur = round(time.perf_counter() - t_step0, 3)
        step.status = StepStatus.FAILED
        step.result = StepResult(
            success=False,
            error_message=f"Execution failed after {attempt} attempts: {last_error}",
            duration_seconds=dur,
        )
        self._emit_progress(step, f"[Failed] {step.title}: {last_error}")
        return step.result

    def _emit_progress(self, step: TaskStep | None, message: str) -> None:
        """Send progress notification to user callback."""
        if self.progress_callback:
            try:
                self.progress_callback(step or TaskStep(title="Task"), message)
            except Exception as exc:
                logger.error("Error in progress_callback: %s", exc)
