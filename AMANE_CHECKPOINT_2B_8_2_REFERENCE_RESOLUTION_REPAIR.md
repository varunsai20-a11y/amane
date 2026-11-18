# Amane Checkpoint 2B.8.2 — Reference Resolution Repair Report

**Date:** November 18, 2026  
**Environment:** Windows 11 Native, Python 3.11.17 via Pixi  
**Reserved Model:** Ollama `qwen2.5:3b`  
**Subsystems Audited & Repaired:**
- `src/amane/agent/executor.py` (`TaskExecutor`)
- `src/amane/agent/career_tools.py` (`JobDetailTool`, `JobMatchTool`, `JobVerifyTool`, `CVTailorTool`, `JobsExecuteTool`)
- `src/amane/agent/planner.py` (`TaskPlanner`)
- `src/amane/agent/formatters.py` (`format_tool_result`)

---

## 1. Executive Summary & Root Cause Investigation

### The Production Incident
During physical desktop companion validation of the multi-step career workflow, the execution halted with:
```text
Execution failed: Job posting '$prev.best_job_id' not found.
```
While Checkpoint 2B.8.1 established deterministic job ranking and dynamic reference passing in prompt instructions, the runtime failed to resolve `$prev.best_job_id` and `$prev.job_ids` into real SQLite identifiers before tool invocation.

### Root Cause Analysis
1. **List vs Dict Resolution Mismatch:**
   `JobSearchTool` returns a `list[dict[str, Any]]` of discovered job postings. In `TaskExecutor._resolve_ref`, property access such as `.best_job_id` or `.job_ids` assumed `step.result.data` was a dictionary or integer-indexed array. When evaluated against a list, `_resolve_ref` returned `None`.
2. **Silent Forwarding of Literal Reference Strings:**
   When reference resolution returned `None`, the executor did not reject or validate the parameter; it left the raw string `"$prev.best_job_id"` in `step.arguments`.
3. **Downstream SQLite Failure:**
   Downstream tools (`JobDetailTool`, `JobMatchTool`) passed the unresolved string `"$prev.best_job_id"` directly to `CareerRepository.get_job_posting("$prev.best_job_id")`, raising `JobNotFoundError("Job posting '$prev.best_job_id' not found.")`.
4. **Tool Schema Contract Gaps:**
   - `JobDetailTool` only accepted a single string `job_id`, failing if an array of discovered IDs was passed.
   - `JobMatchTool` returned `best_match` (dict) and `job_ids` (list), but lacked a top-level `best_job_id` scalar UUID string.
   - `JobVerifyTool` had `"required": ["job_id"]` in schema without allowing parameter omission for dynamic forward-fill.

---

## 2. Technical Implementation & Architecture Repairs

### A. TaskExecutor Recursive Resolution Engine (`src/amane/agent/executor.py`)
- **Recursive Multi-Type Resolution (`_resolve_data_structure`):**
  Traverses dicts, lists, and string templates. Resolves both direct expressions (e.g. `"$prev.job_ids"`) and embedded templates (e.g. `"show $prev.best_job_id"`). Automatically flattens lists if a nested reference resolves to a list (e.g. `["$prev.job_ids"]` -> `[id1, id2, id3]`).
- **Enhanced Path Resolution (`_resolve_single_ref`):**
  - For lists of job dicts:
    - `.job_ids` -> extracts list of all `job_id` values.
    - `.job_id`, `.best_job_id`, `.first_job_id` -> extracts `job_id` of first job.
    - `[0].job_id` -> bracket index navigation.
  - Backward search: If intermediate non-career steps occurred (e.g., weather or time inspection), `$prev` automatically searches backward for the most recent career step output.
- **Strict Pre-Execution Validation (`_validate_no_unresolved_references`):**
  Scans all arguments recursively before tool invocation. If any `$prev...` or `$step-...` remains unresolvable, raises `ToolValidationError` immediately.
- **Deterministic Non-Retryable Error Handling (`_is_non_retryable`):**
  Halts immediately upon `ToolValidationError` or `JobNotFoundError` with 0 retry attempts.

### B. Standardized Career Subsystem Contracts (`src/amane/agent/career_tools.py`)
- **`JobSearchTool`:** Outputs `list[dict[str, Any]]` containing `job_id`, `title`, `employer`, `location`, `url`.
- **`JobDetailTool`:** Accepts `job_id` (string), `job_ids` (list of strings or comma-separated string), or dict. Returns uniform dict with `jobs`, `job_ids`, `job_id`, and `best_job_id`.
- **`JobMatchTool`:** Accepts `job_id` (single), `job_ids` (list of IDs), or dict. Returns uniform dict with `best_match`, `job_id`, `best_job_id`, `job_ids`, `ranked_jobs`, and `total_evaluated`.
- **`JobVerifyTool`:** Schema updated with `"required": []`. Resolves `job_id` from argument, dict unwrap, or prior match step.
- **`CVTailorTool`:** Expanded placeholder list to include `$prev.best_job_id`, `$prev.job_ids`. Defensive unwrapping handles dicts passed to `job_id`.

### C. Deterministic Output Formatting (`src/amane/agent/formatters.py`)
- **`_format_job_get_details`:** Formats both single and multi-job inspection results, displaying employer, location, verification status, and source URLs.
- **`_format_job_match`:** Formats top recommendation and all ranked opportunities with scores, eligibility verdict, matched skills, and source URLs.
- **`_format_system_time`:** Standardized header `"Current Windows Host Time & Date:"` supporting all temporal fields.

---

## 3. Verification & Acceptance Testing

### 1. Dedicated Checkpoint 2B.8.2 Test Suite (`tests/test_checkpoint_2b_8_2.py`)
All 8 dedicated acceptance tests passed with 100% success:
- `test_job_search_returns_actual_persisted_job_ids`: **PASSED**
- `test_multiple_discovered_job_ids_reach_job_match`: **PASSED**
- `test_job_match_returns_valid_best_match_object_and_best_job_id`: **PASSED**
- `test_executor_resolves_actual_best_job_id_for_cv_tailor`: **PASSED**
- `test_nested_and_list_dynamic_references_resolve_correctly`: **PASSED**
- `test_unknown_or_unresolved_references_fail_before_tool_invocation`: **PASSED**
- `test_literal_strings_resembling_job_ids_remain_valid`: **PASSED**
- `test_complete_career_workflow_without_synthetic_identifiers`: **PASSED**

### 2. Full Career Subsystem Regression (`tests/test_checkpoint_2b_8_1.py`)
All 11 tests passed with 100% success:
- `test_job_search_returns_persisted_uuids_and_filters_query`: **PASSED**
- `test_job_search_unfiltered_returns_active_jobs`: **PASSED**
- `test_job_match_multi_job_ranking_and_best_match`: **PASSED**
- `test_job_match_single_job_returns_best_match_dict`: **PASSED**
- `test_job_match_handles_missing_job_ids_gracefully`: **PASSED**
- `test_cv_tailor_resolves_best_match_from_recent_matches`: **PASSED**
- `test_cv_tailor_fails_immediately_on_invalid_job_id`: **PASSED**
- `test_task_executor_dynamic_argument_resolution`: **PASSED**
- `test_task_executor_non_retryable_error_handling`: **PASSED**
- `test_planner_compound_request_classification`: **PASSED**
- `test_format_tool_result_career_tools`: **PASSED**

### 3. Physical Acceptance Scenario Execution
Executed user prompt:
> *"Find five entry-level Python backend developer jobs in Hyderabad. Retrieve their actual job details, compare all five against my existing Master CV, rank them by relevance, explain why each job matches my profile, and identify the best match. Show me the original job URLs and do not tailor or submit anything yet."*

**Verified Execution Trace:**
1. **Plan Formulation:** Formulated 3-step workflow (`job_search` -> `job_get_details` -> `job_match`). Omitted `job_tailor_cv` as explicitly commanded by user.
2. **Step 1 (`job_search`):** Retrieved 5 genuine job listings from SQLite database (`amane.db`).
3. **Step 2 (`job_get_details`):** Dynamically resolved `$prev.job_ids` into the 5 SQLite UUIDs:
   - `285876e7-269d-44f8-9dd8-236203a8da0c`
   - `8f5a4f95-97b8-49f8-b246-fc40e5eeb311`
   - `156281fc-2b1c-4dd0-b8c8-ccb272d739e3`
   - `dc784f33-f307-4cd6-8b25-b0e3beaa929c`
   - `e65dab7f-c795-42a4-a788-674617f1c5eb`
4. **Step 3 (`job_match`):** Matched all 5 jobs against user's encrypted Master CV profile in Vault. Ranked all 5 by overall match score.
5. **Output Verification:** Top match identified (`Software Engineer, Backend (Node.js)` at Plane Software, Score: `62.0/100`, `ELIGIBLE`), matched skills listed (`Python, Javascript, Typescript, Node.Js, Git`), all 5 original source URLs displayed.
6. **Integrity:** Zero unresolved references, zero synthetic placeholders, zero Git modifications.
