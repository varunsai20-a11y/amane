"""Task Memory Follow-Up Bridge for Amane (Milestone 7.2 / Amane v1.0).

Bridges stored task execution results from SQLite TaskMemoryManager into conversational follow-ups.
Handles:
- Pagination and remaining record retrieval ('Show me the remaining applications', 'Show next 25').
- Specific record lookups ('Where is Visual Studio Code located?').
- Anaphoric pronoun follow-ups ('Show me their names and shortcut locations', 'Show them', 'List their details').
- Historic task findings inspection ('What files did you discover?').
- Disambiguation and graceful 'not found' reporting without LLM hallucination.
Works across application restarts by querying persisted SQLite task records.
"""

from __future__ import annotations

import re
from typing import Any

from amane.agent.formatters import format_tool_result, search_tool_result_items
from amane.agent.memory import TaskMemoryManager
from amane.agent.models import TaskPlan, TaskStep, TaskStatus


def handle_task_follow_up(
    prompt: str,
    task_memory: TaskMemoryManager | None,
) -> str | None:
    """Inspect and resolve conversational follow-up questions against recent task memory.

    Args:
        prompt: User input string.
        task_memory: TaskMemoryManager connected to SQLite.

    Returns:
        Formatted deterministic answer string if follow-up resolved, or None if ordinary conversation.
    """
    if task_memory is None:
        return None

    p = prompt.strip()
    p_lower = p.lower()
    if not p_lower or p.startswith("/"):
        return None

    # 1. Specific item lookup: "Where is Visual Studio Code located?", "path of Chrome"
    lookup_res = _try_handle_specific_lookup(p, p_lower, task_memory)
    if lookup_res is not None:
        return lookup_res

    # 2. Pagination / remaining items: "Show me the remaining applications", "Show next 25"
    pagination_res = _try_handle_pagination(p_lower, task_memory)
    if pagination_res is not None:
        return pagination_res

    # 3. Anaphoric pronoun follow-ups: "Show me their names and shortcut locations.", "Show them.", "List their details."
    anaphoric_res = _try_handle_anaphoric_follow_up(p, p_lower, task_memory)
    if anaphoric_res is not None:
        return anaphoric_res

    # 4. Reviewing previous task findings by topic: "What files did you discover?", "Show me the processes you found"
    review_res = _try_handle_review_findings(p_lower, task_memory)
    if review_res is not None:
        return review_res

    return None


def _try_handle_specific_lookup(
    prompt: str,
    p_lower: str,
    task_memory: TaskMemoryManager,
) -> str | None:
    """Handle queries looking for a specific item from previous task findings."""
    patterns = [
        r"\bwhere is (?:the )?(.+?)(?: located)?(?:\?|$|\.)",
        r"\bwhere's (?:the )?(.+?)(?: located)?(?:\?|$|\.)",
        r"\b(?:what is the |what's the )?(?:shortcut|path) (?:for|of) (?:the )?(.+?)(:\?|$|\.)",
        r"\bfind (?:the )?(.+?)(?: in the results| in (?:the )?list)?(?:\?|$|\.)",
        r"\blookup (?:the )?(.+?)(?:\?|$|\.)",
    ]

    target: str | None = None
    for pat in patterns:
        m = re.search(pat, p_lower)
        if m:
            target = m.group(1).strip(" '\",;.?")
            break

    if not target or target in ("you", "amane", "amani", "this", "that", "it", "here", "them", "those", "their", "these"):
        return None

    completed_tasks = task_memory.list_tasks(status=TaskStatus.COMPLETED, limit=5)
    if not completed_tasks:
        return None

    # Search relevant task (prefer app_discovery or file_search)
    for task in completed_tasks:
        for step in task.steps:
            if not step.result or not isinstance(step.result.data, list):
                continue
            matches = search_tool_result_items(step.tool_name, step.result.data, target)
            total = len(step.result.data)
            if matches:
                lines = [f"Found in previous task findings (Task '{task.id}'):"]
                for item in matches[:5]:
                    if step.tool_name == "app_discovery":
                        name = item.get("name", "Unknown")
                        shortcut = item.get("shortcut_path", "N/A")
                        lines.append(f"- Name: {name}")
                        lines.append(f"  Shortcut: {shortcut}")
                    elif step.tool_name == "file_search":
                        name = item.get("name", "Unknown")
                        path = item.get("path", "N/A")
                        lines.append(f"- File: {name}")
                        lines.append(f"  Path: {path}")
                    elif step.tool_name == "process_list":
                        name = item.get("name", "Unknown")
                        pid = item.get("pid", "?")
                        mem = item.get("memory", "")
                        lines.append(f"- Process: {name} (PID: {pid}, Memory: {mem})")
                    else:
                        lines.append(f"- {item}")
                return "\n".join(lines)
            else:
                if step.tool_name == "app_discovery" and any(k in p_lower for k in ("where", "path", "shortcut", "located", "app")):
                    return f"'{target}' was not found in the {total} Start Menu shortcuts discovered during task '{task.id}'."
                elif step.tool_name == "file_search" and any(k in p_lower for k in ("where", "path", "file")):
                    return f"'{target}' was not found in the {total} files discovered during task '{task.id}'."

    return None


def _try_handle_pagination(
    p_lower: str,
    task_memory: TaskMemoryManager,
) -> str | None:
    """Handle requests for remaining or paginated records."""
    pagination_keywords = (
        "remaining",
        "next 25",
        "next page",
        "show more",
        "show the rest",
        "the rest of the",
        "more apps",
        "more processes",
        "more files",
    )
    if not any(k in p_lower for k in pagination_keywords):
        return None

    # Determine domain filter if specified
    tool_domain: str | None = None
    if any(k in p_lower for k in ("app", "application", "shortcut")):
        tool_domain = "app_discovery"
    elif any(k in p_lower for k in ("process", "processes", "tasklist")):
        tool_domain = "process_list"
    elif any(k in p_lower for k in ("file", "files")):
        tool_domain = "file_search"

    completed_tasks = task_memory.list_tasks(status=TaskStatus.COMPLETED, limit=5)
    matching_tasks: list[tuple[TaskPlan, Any, str, TaskStep]] = []

    for task in completed_tasks:
        for step in task.steps:
            if step.result and isinstance(step.result.data, list):
                if tool_domain is None or step.tool_name == tool_domain:
                    matching_tasks.append((task, step.result.data, step.tool_name, step))

    if not matching_tasks:
        return "No recent completed tasks with structured records were found to display."

    # Ambiguity check: if user asked generic 'show remaining' and multiple distinct domains exist
    if tool_domain is None and len(matching_tasks) > 1:
        domains = list(dict.fromkeys(m[2] for m in matching_tasks[:2]))
        if len(domains) > 1:
            domain_names = " and ".join(f"'{d}'" for d in domains)
            return (
                f"Multiple recent tasks have remaining records ({domain_names}). "
                f"Please specify which results you would like to view (e.g. 'Show remaining applications' or 'Show remaining processes')."
            )

    start_index = 25
    if "next" in p_lower:
        num_m = re.search(r"\bnext\s+(\d+)\b", p_lower)
        limit = int(num_m.group(1)) if num_m else 25
    else:
        limit = None

    # Find the most recent matching task that has remaining records (total > start_index)
    selected = None
    for m in matching_tasks:
        if len(m[1]) > start_index:
            selected = m
            break
    if selected is None:
        selected = matching_tasks[0]

    task, data, tool_name, step = selected
    total = len(data)

    if limit is None:
        # 'remaining', 'rest', 'more'
        limit = max(0, total - start_index)

    if start_index >= total:
        return f"All {total} entries from task '{task.id}' were already displayed in the initial response."

    formatted_text, _, displayed = format_tool_result(
        tool_name=tool_name,
        data=data,
        start_index=start_index,
        limit=limit,
        arguments=step.arguments,
        success=step.result.success if step.result else True,
        error_message=step.result.error_message if step.result else None,
    )

    return f"Retrieved remaining records from task '{task.id}' ({task.goal}):\n\n{formatted_text}"


def _try_handle_anaphoric_follow_up(
    prompt: str,
    p_lower: str,
    task_memory: TaskMemoryManager,
) -> str | None:
    """Handle conversational anaphoric pronoun references to the relevant recent completed task."""
    anaphoric_patterns = [
        r"\bshow (?:me )?(?:their|the) (?:names|shortcuts|locations|paths|details)\b",
        r"\bshow (?:me )?(?:them|those|these)\b",
        r"\blist (?:me )?(?:their|the) (?:details|names|paths|shortcuts)\b",
        r"\blist (?:them|those|these)\b",
        r"\b(?:can you )?(?:show|display|get) (?:me )?(?:their|the) (?:paths|shortcuts|locations)\b",
        r"\b(?:give|show) (?:me )?(?:the )?full (?:list|results?)\b",
        r"\bshow (?:me )?those (?:applications?|apps?|files?|processes?)(?: again)?\b",
        r"\bwhere are (?:their|the) (?:shortcuts|paths|locations)(?: located)?\b",
        r"\bwhat are (?:their|the) (?:names|shortcuts|paths|locations)\b",
    ]
    if not any(re.search(pat, p_lower) for pat in anaphoric_patterns):
        return None

    # Determine domain filter if explicitly mentioned
    tool_domain: str | None = None
    if any(k in p_lower for k in ("app", "application", "shortcut")):
        tool_domain = "app_discovery"
    elif any(k in p_lower for k in ("process", "processes", "task")):
        tool_domain = "process_list"
    elif any(k in p_lower for k in ("file", "files", "folder", "directory")):
        tool_domain = "file_search"

    completed_tasks = task_memory.list_tasks(status=TaskStatus.COMPLETED, limit=5)
    matching_tasks: list[tuple[TaskPlan, TaskStep]] = []

    for task in completed_tasks:
        for step in task.steps:
            if step.tool_name in ("app_discovery", "process_list", "file_search"):
                if tool_domain is None or step.tool_name == tool_domain:
                    matching_tasks.append((task, step))

    if not matching_tasks:
        return "No recent completed tasks with structured records were found to display."

    # Ambiguity check: if user asked generic pronoun ('show them', 'list their details')
    # and multiple distinct domains exist within the top 2 recent tasks
    if tool_domain is None and len(matching_tasks) > 1:
        distinct_domains = list(dict.fromkeys(step.tool_name for _, step in matching_tasks[:2]))
        if len(distinct_domains) > 1:
            domain_names = " and ".join(f"'{d}'" for d in distinct_domains)
            return (
                f"Multiple recent tasks have findings ({domain_names}). "
                f"Please clarify which results you would like to view (e.g., 'Show applications' or 'Show processes')."
            )

    task, step = matching_tasks[0]
    data = step.result.data if step.result else None

    # Handle 0-record or missing task data accurately
    if not data or not isinstance(data, list):
        filter_q = step.arguments.get("filter_query") if step.arguments else None
        if filter_q:
            return (
                f"The referenced task '{task.id}' ({task.goal}) completed with 0 records "
                f"matching the filter '{filter_q}'. No records are available to display."
            )
        return (
            f"The referenced task '{task.id}' ({task.goal}) completed with 0 records. "
            f"No records are available to display."
        )

    total = len(data)

    # Determine slice range
    if "full" in p_lower or "all" in p_lower:
        start_index = 0
        limit = total
    elif "next" in p_lower:
        num_m = re.search(r"\bnext\s+(\d+)\b", p_lower)
        limit = int(num_m.group(1)) if num_m else 25
        start_index = 25
    else:
        start_index = 0
        limit = 25

    formatted_text, _, _ = format_tool_result(
        tool_name=step.tool_name,
        data=data,
        start_index=start_index,
        limit=limit,
        arguments=step.arguments,
        success=step.result.success if step.result else True,
        error_message=step.result.error_message if step.result else None,
    )

    return f"Retrieved records from previous task '{task.id}' ({task.goal}):\n\n{formatted_text}"


def _try_handle_review_findings(
    p_lower: str,
    task_memory: TaskMemoryManager,
) -> str | None:
    """Handle requests to review findings from previous scans."""
    app_phrases = (
        "show me the applications you found",
        "show the applications found",
        "what applications did you find",
        "what apps did you discover",
        "show discovered applications",
    )
    proc_phrases = (
        "show me the processes you found",
        "show the processes found",
        "what processes did you find",
        "what processes were running",
    )
    file_phrases = (
        "what files did you discover",
        "what files did you find",
        "show me the files you found",
        "show discovered files",
    )

    target_tool: str | None = None
    if any(k in p_lower for k in app_phrases):
        target_tool = "app_discovery"
    elif any(k in p_lower for k in proc_phrases):
        target_tool = "process_list"
    elif any(k in p_lower for k in file_phrases):
        target_tool = "file_search"

    if not target_tool:
        return None

    completed_tasks = task_memory.list_tasks(status=TaskStatus.COMPLETED, limit=5)
    for task in completed_tasks:
        for step in task.steps:
            if step.tool_name == target_tool and step.result and step.result.data:
                formatted_text, total, _ = format_tool_result(
                    tool_name=target_tool,
                    data=step.result.data,
                    start_index=0,
                    limit=25,
                    arguments=step.arguments,
                    success=step.result.success if step.result else True,
                    error_message=step.result.error_message if step.result else None,
                )
                return f"Findings from previous task '{task.id}' ({task.goal}):\n\n{formatted_text}"

    return f"No previous task findings for '{target_tool}' are recorded."
