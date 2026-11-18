# Amane Checkpoint 2B.8.4.1 — Optional Best-Match and Zero-Result Workflow Repair Report

**Date:** 2026-11-18  
**Scope:** Checkpoint 2B.8.4.1 — Optional Best-Match and Zero-Result Workflow Repair  
**Target:** Safe handling of optional career workflow matching results, zero qualifying records, empty references, and conditional step execution without execution failures or fabricated results.

---

## 1. Executive Summary & Incident Investigation

### 1.1 The Incident Under Investigation
During physical testing of the Amane career workflow following Checkpoint 2B.8.4, submitting a search request for a constrained query with zero qualifying jobs or no matching candidates resulted in:
```text
Parameter resolution error: Unresolved reference expression '$prev.job_match.best_match.job_id' in step 'Show qualifying jobs and near matches'. Cannot access field 'job_id' because intermediate value is None.
```

### 1.2 Root Cause Analysis
Detailed tracing of the execution path from job search through job details, matching, ranking, and step execution identified three interconnected failure points:

1. **Unsafe Intermediate Dereferencing in `executor.py` (`_resolve_single_ref`):**
   When resolving nested dot-separated expressions such as `$prev.job_match.best_match.job_id`, the resolution loop evaluated each token sequentially. When `best_match` was legitimately `None` (because no qualifying candidate existed), the loop raised `ToolValidationError: Cannot access field 'job_id': output of step 'Match against CV' is a primitive (NoneType)`. Dynamic references had no concept of optional chaining through `None`.
2. **Dictionary Default Masking in Fallback Resolvers (`executor.py`):**
   In fallback resolution code (e.g. lines 459 and 480), `data.get("best_match", {}).get("job_id")` was called. In Python, `dict.get(key, default)` returns the dictionary's value when the key exists. When `data = {"best_match": None}`, `data.get("best_match", {})` returns `None` (not `{}`), causing `.get("job_id")` to throw an unhandled `AttributeError: 'NoneType' object has no attribute 'get'`.
3. **Missing Conditional Step Execution for Absent Target Jobs:**
   When `best_job_id` or `best_match` was `None`, downstream steps that operate specifically on a chosen best match (such as `job_verify` or `job_tailor_cv`) attempted to execute anyway with missing or unresolved IDs, triggering downstream `JobNotFoundError` or tailoring profile crashes instead of cleanly marking the step as `StepStatus.SKIPPED`.
4. **Coercion of `None` to String `"None"` in `tools.py`:**
   In `ToolRegistry._validate_arguments` (line 82), optional string parameters with value `None` were coerced via `cleaned[key] = str(val)` into the literal string `"None"`, preventing tools from detecting the absence of a value.

---

## 2. Exact Files Changed & Remediations Applied

### 2.1 `src/amane/agent/executor.py`
- **Safe Optional Chaining:** In `_resolve_single_ref`, added safe evaluation when traversing path tokens: `if val is None: return None`. If an optional intermediate property (like `best_match`) is `None`, the expression cleanly evaluates to `None` rather than raising a dereference error.
- **Safe Dictionary Unwrapping:** Replaced `data.get("best_match", {}).get("job_id")` with `(best_m.get("job_id") if isinstance(best_m, dict) else None)` across all post-resolution domain fallbacks.
- **Conditional Step Execution (Skipping):** Added guard before authorization and execution:
  ```python
  if step.tool_name in ("job_tailor_cv", "job_verify", "job_apply"):
      jid = step.arguments.get("job_id")
      if not jid:
          step.status = StepStatus.SKIPPED
          step.result = StepResult(
              success=True,
              data={"skipped": True, "reason": f"No actionable job opportunity available for {step.tool_name}."},
              output_summary=f"Skipped '{step.title}': No actionable best match.",
              duration_seconds=dur,
          )
          return step.result
  ```

### 2.2 `src/amane/agent/tools.py`
- **Preserved `None` Values:** Fixed argument cleaning on line 82: `cleaned[key] = str(val) if val is not None else None` so that `None` optional arguments are preserved rather than converted to `"None"`.
- **Registry Factory Extensibility:** Updated `create_default_tool_registry(search_provider=..., career_repository=..., matching_service=...)` to accept and forward `matching_service` directly to `JobMatchTool`.

### 2.3 `src/amane/agent/career_tools.py`
- **Canonical Empty-Result Contract:**
  - `JobDetailTool.execute`: returns empty-result dictionary safely when `not target_ids`:
    ```python
    {"jobs": [], "job_ids": [], "job_id": None, "best_job_id": None, "total_retrieved": 0, "message": "No qualifying job postings to inspect."}
    ```
  - `JobMatchTool.execute`: returns canonical contract when `not target_ids` or when no records can be scored:
    ```python
    {
        "best_match": None,
        "job_id": None,
        "best_job_id": None,
        "job_ids": [],
        "ranked_jobs": [],
        "historical_jobs": [],
        "total_evaluated": 0,
        "message": "No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons.",
    }
    ```
  - `CVTailorTool.execute`: removed database querying fallback when `job_id` is missing/placeholder; strictly requires a valid, verified job identifier.

### 2.4 `src/amane/agent/formatters.py`
- Updated `_format_job_match` to detect when `total_evaluated == 0 and not best`, cleanly emitting the explanation without dereferencing missing keys:
  `"No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons."`
- Never prints a fabricated best-match card when `best_match` is `None`.

### 2.5 `src/amane/agent/planner.py`
- Refined `PLANNER_SYSTEM_PROMPT` Rule 4 to clarify that formatting and presenting results must not be emitted as distinct tool calls and that tailoring/application steps must be omitted unless explicitly instructed.

### 2.6 `tests/test_checkpoint_2b_8_4_1.py`
- Created dedicated test suite with 17 rigorous test cases covering all Checkpoint 2B.8.4.1 requirements.

---

## 3. Canonical Empty-Result Contract

When a search returns zero qualifying jobs or CV matching identifies no eligible actionable opportunities, `JobMatchTool` returns:

| Field | Empty Contract Value | Invariant |
|---|---|---|
| `best_match` | `None` | Never a synthetic, expired, or closed job |
| `best_job_id` | `None` | Preserved as `None` (not string `"None"`) |
| `job_id` | `None` | Preserved as `None` |
| `ranked_jobs` | `[]` | Empty list |
| `job_ids` | `[]` | Empty list |
| `historical_jobs` | `list[dict]` | Preserves near-matches/expired records for reference |
| `total_evaluated` | `0` (or count of historical records) | Accurate count of evaluated records |
| `message` | `"No actionable qualifying jobs were found..."` | Clear, user-facing explanation |

---

## 4. Optional-Reference Behavior & Conditional Execution

1. **Resolution through None:** If a reference expression points to an optional path (e.g. `$prev.job_match.best_match.job_id`) and `best_match` is `None`, the executor resolves the expression to `None`.
2. **Distinction from Missing References:** If a reference specifies a step or field that does not exist in the execution schema (e.g. `$step-999.nonexistent_field`), `ToolValidationError` is still raised immediately before tool invocation.
3. **Graceful Step Skipping:** Downstream steps depending on `job_id` (`job_verify`, `job_tailor_cv`, `job_apply`) detect when `job_id` is `None`. Instead of attempting an invalid operation, they complete with `StepStatus.SKIPPED` and `{"skipped": True}` without breaking the overall plan.

---

## 5. Verification & Test Results

### 5.1 Dedicated Test Suite (`tests/test_checkpoint_2b_8_4_1.py`)
All 17 requirements and scenarios passed:

```text
tests/test_checkpoint_2b_8_4_1.py::test_job_match_canonical_empty_result_structure PASSED [  5%]
tests/test_checkpoint_2b_8_4_1.py::test_none_best_match_does_not_fail_execution PASSED [ 11%]
tests/test_checkpoint_2b_8_4_1.py::test_none_best_job_id_remains_none PASSED [ 17%]
tests/test_checkpoint_2b_8_4_1.py::test_nested_optional_reference_through_none_handled_safely PASSED [ 23%]
tests/test_checkpoint_2b_8_4_1.py::test_missing_required_reference_still_fails_clearly PASSED [ 29%]
tests/test_checkpoint_2b_8_4_1.py::test_optional_reference_not_converted_to_literal_string PASSED [ 35%]
tests/test_checkpoint_2b_8_4_1.py::test_empty_job_ids_propagate_safely PASSED [ 41%]
tests/test_checkpoint_2b_8_4_1.py::test_zero_qualifying_jobs_completes_entire_workflow PASSED [ 47%]
tests/test_checkpoint_2b_8_4_1.py::test_qualifying_jobs_with_no_cv_match_still_appear_in_output PASSED [ 52%]
tests/test_checkpoint_2b_8_4_1.py::test_near_matches_remain_visible_when_no_best_match PASSED [ 58%]
tests/test_checkpoint_2b_8_4_1.py::test_historical_postings_remain_visible_when_no_best_match PASSED [ 64%]
tests/test_checkpoint_2b_8_4_1.py::test_final_formatting_does_not_dereference_missing_best_match PASSED [ 70%]
tests/test_checkpoint_2b_8_4_1.py::test_no_cv_tailoring_occurs_when_no_actionable_match PASSED [ 76%]
tests/test_checkpoint_2b_8_4_1.py::test_no_external_action_occurs PASSED [ 82%]
tests/test_checkpoint_2b_8_4_1.py::test_end_to_end_scenario_a_broad_india_search PASSED [ 88%]
tests/test_checkpoint_2b_8_4_1.py::test_end_to_end_scenario_b_empty_result_search PASSED [ 94%]
tests/test_checkpoint_2b_8_4_1.py::test_end_to_end_scenario_c_positive_result_search PASSED [100%]

============================= 17 passed in 0.96s ==============================
```

### 5.2 Career Subsystem Regressions
All 77 previous regression tests across Checkpoints 2B.8.4, 2B.8.3.1, 2B.8.3, and 2B.8.2 passed with 0 failures:

```text
============================= 77 passed in 51.95s =============================
```

### 5.3 Core Matching & Agent Orchestration Regressions
All 73 tests in `tests/test_matching.py` and `tests/test_agent_orchestration.py` passed with 0 failures:

```text
============================= 73 passed in 4.62s ==============================
```

**Total Verified Test Count:** **167 passed, 0 failed.**

---

## 6. End-to-End Acceptance Scenarios

### Scenario A — Broad India Search (Active + Expired Postings)
- **Input Query:** `"Search my existing job database for all entry-level software engineering and backend developer opportunities in India... Compare qualifying jobs against Master CV... Show near matches separately. Do not tailor."`
- **Output:**
  - Active jobs in Bengaluru qualify and are ranked by match score.
  - Expired / inactive jobs in Hyderabad are placed into the `Historical / Inactive Opportunities (Not Recommended)` section with explicit `[EXPIRED]` tags.
  - No unresolved reference errors; no fabricated best-match card.

### Scenario B — Empty-Result Search (Hyderabad)
- **Input Query:** `"Find active entry-level Python backend developer jobs in Hyderabad. Retrieve details, compare with CV, do not tailor."`
- **Output:**
  - `job_search`: `Qualifying Actionable Opportunities: 0 found`.
  - `job_get_details`: `Retrieved Job Details (Total: 0)`.
  - `job_match`:
    ```text
    Job Matching Analysis & Ranking:
    No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons.
    ```
  - Downstream step `job_verify` referencing `$prev.job_match.best_match.job_id` evaluates to `None` and is marked `StepStatus.SKIPPED` cleanly.
  - Plan completes with status `TaskStatus.COMPLETED`.

### Scenario C — Positive-Result Search
- **Input Query:** `"Find active Python backend opportunities in Bengaluru matching profile."`
- **Output:**
  - Discovered job `uuid-pos-1` (`Python Backend Engineer`, Bengaluru) is retrieved.
  - `JobMatchTool` scores candidate at `92.0/100`.
  - `best_match` is correctly populated with `job_id: "uuid-pos-1"`.
  - UUID is preserved without truncation or synthetic replacement.

---

## 7. Remaining Limitations & Operating Notes

1. **Local Database Grounding:** Search operates exclusively over records in the local SQLite database. External network requests remain disabled.
2. **Physical Desktop User Acceptance:** Automated regression tests are 100% green. Physical GUI interaction testing in the PySide6 companion window is left to the user as requested.
3. **No Commit Operations:** In accordance with constraints, zero git operations were performed.
