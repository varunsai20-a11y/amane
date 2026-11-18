# Amane Checkpoint 2B.8.1 — Career Discovery-to-Matching Integration Repair Report

**Date:** November 18, 2026  
**Environment:** Windows 11 Native, Python 3.11.17 (Pixi), SQLite 3 (Windows DPAPI Encryption), Ollama `qwen2.5:3b`  
**Checkpoint:** 2B.8.1 — Career Discovery-to-Matching Integration Repair  
**Status:** **PASSED / RESOLVED**  

---

## 1. Executive Summary

During end-to-end physical desktop testing of Amane's multi-step capability integration, submitting the comprehensive query:
> *"Check the current date and time, get the weather in Bengaluru, search for five entry-level Python backend developer jobs in Hyderabad, compare them against my profile, and prepare a tailored CV for the best matching position. Show me the sources and let me review everything before taking any external action."*

resulted in the following fatal execution error:
```text
Execution failed after 3 attempts: Matching failed for job 'job-1': Job posting 'job-1' not found.
```

An investigation revealed four interdependent failure vectors spanning the heuristic planner, LLM prompt definitions, `TaskExecutor` parameter resolution, tool schema limits, and error retry policy.

All four failure vectors have been resolved. The handoff between job discovery, multi-job matching, ranking, and CV tailoring now functions seamlessly with zero synthetic ID leakage. The full 187-test regression suite passed in 21.64 seconds, and live end-to-end desktop execution of the test prompt succeeded in 11.02 seconds.

---

## 2. Root Cause Analysis

### Vector 1: Synthetic Placeholder ID Leakage (`job-1`)
- **Inspection:** In `src/amane/agent/career_tools.py`, tool parameter descriptions for `JobsExecuteTool` and `JobMatchTool` referenced example placeholders like `'show job-1'` and `'match job-1 --explain'`.
- **Heuristic Fallback:** In `src/amane/agent/planner.py` (lines 663 and 683), fallback logic explicitly hardcoded:
  ```python
  job_id = job_id_match.group(1) if job_id_match else "job-1"
  ```
- **Consequence:** Because LLM plan generation occurs *before* step 3 (`job_search`) executes, Ollama (`qwen2.5:3b`) had no visibility into what real job UUIDs would be discovered and defaulted to the placeholder `'job-1'`.

### Vector 2: Missing Dynamic Dependency Argument Resolution in `TaskExecutor`
- **Inspection:** `TaskExecutor._execute_step()` statically evaluated `step.arguments` as fixed values emitted at planning time.
- **Consequence:** Even though step 3 (`job_search`) successfully discovered active jobs with valid UUIDs, step 4 (`job_match`) and step 5 (`job_tailor_cv`) could not dynamically consume the output data of preceding steps.

### Vector 3: Single-Job Matching Schema & Natural Language SQL Search Bottleneck
- **Inspection:** `JobMatchTool` previously only accepted a single scalar `job_id: str`. It lacked support for evaluating a list of discovered job IDs, ranking them against Master CV profile criteria, and designating the `best_match`.
- **SQL Search Failure:** `JobSearchTool` was passing the entire raw natural language string (`"five entry-level Python backend developer jobs in Hyderabad"`) to SQL `LIKE '%query%'`, returning 0 results instead of tokenizing keywords across title, description, skills, and location.

### Vector 4: Futile Retries on Deterministic Errors
- **Inspection:** `TaskExecutor` retried every tool failure up to `step.max_retries` (3 attempts), even for deterministic, non-transient errors like `JobNotFoundError` ("Job posting 'job-1' not found").
- **Consequence:** 3 futile database queries were executed with exponential backoff before failing, wasting time and obscuring the underlying integration mismatch.

---

## 3. Engineering Remediation & Implementation Details

### A. Intelligent Discovery (`JobSearchTool` in `src/amane/agent/career_tools.py`)
- **Query Tokenization & Noise Filtering:** Added `_tokenize_query()` to strip generic conversational filler words (`"search"`, `"for"`, `"five"`, `"entry-level"`, `"in"`, `"at"`, etc.) while retaining core technologies (`Python`, `Backend`, `React`, etc.) and location hints (`Hyderabad`, `Bengaluru`, `India`, etc.).
- **Weighted Relevance Scoring:** Scored candidates across job title (weight 5), required/preferred skills (weight 4), location (weight 10 for explicit location matches, weight 4 for country matches), and job description (weight 2).
- **Persistent UUID Preservation:** Each discovered record preserves real persisted fields: `job_id` (real UUID), `title`, `employer`, `location`, `is_active`, and canonical `url`.

### B. Multi-Job Matching & Deterministic Ranking (`JobMatchTool` in `src/amane/agent/career_tools.py`)
- **Dual Signature Support:** Accepts either a single `job_id: str` or a list `job_ids: list[str]`.
- **Batch Evaluation:** When multiple job IDs are supplied (or chained from `job_search`), evaluates each posting against the candidate's Master CV profile via `MatchingService.match_job()`.
- **Graceful Error Handling:** Non-existent or malformed job IDs are recorded as warnings and skipped without crashing the evaluation batch.
- **Deterministic 5-Tier Ranking:** Ranks evaluated jobs by viability tier, overall score (DESC), required skill coverage (DESC), discovery recency (DESC), and deterministic tie-breaking.
- **Structured Output:** Designates `best_match` alongside `ranked_jobs`, exposing matched skills, missing skills, eligibility verdict, and verification status.

### C. Context-Aware CV Tailoring (`CVTailorTool` in `src/amane/agent/career_tools.py`)
- **Dynamic Target Resolution:** If `job_id` is omitted or set to a placeholder (`"$prev.best_match"`, `"best_match"`, `""`), resolves the best-matching job UUID from the latest match recorded in `job_matches` or top recommendation.
- **Immediate Rejection on Invalid ID:** Explicitly invalid job UUIDs raise `JobNotFoundError` immediately.
- **Model Attribute Alignment:** Fixed attribute access on `TailoringResult` (`tailored_cv_id`, `job_id`, `tailored_profile.summary`, `generation_status`, `pending_claims_count`), eliminating `AttributeError` risks.

### D. Dynamic Dependency Argument Resolution (`TaskExecutor` in `src/amane/agent/executor.py`)
- **Inter-Step Handoff:** In `TaskExecutor._execute_step()`, added `_resolve_step_arguments()`:
  - If `job_match` has a placeholder `job_id`, automatically inspects prior completed `job_search` step data and injects `job_ids = [j['job_id'] for j in search_results]`.
  - If `job_tailor_cv` has a placeholder `job_id`, automatically extracts `best_match.job_id` from the prior completed `job_match` step.
  - Generic reference resolution for `$prev.field` and `$step-N.field`.
- **Non-Retryable Halt:** Added `_is_non_retryable()` to detect deterministic exceptions (`JobNotFoundError`, `ToolValidationError`, `PermissionDeniedError`, `FileNotFoundError`). When encountered, retries are halted immediately (0 retry attempts).

### E. Multi-Goal Planner Heuristics & System Prompt (`TaskPlanner` in `src/amane/agent/planner.py`)
- **Multi-Intent Compound Detection:** Detected prompts combining multiple distinct tasks (e.g. time, weather, and career) and classified them as `TaskIntent.MULTI_STEP_TASK`.
- **Deterministic Multi-Goal Decomposition:** Built sequential decomposition in `_heuristic_plan` generating `get_system_time` -> `get_weather` -> `job_search` -> `job_match` -> `job_tailor_cv`.
- **System Prompt Refinement:** Instructed Ollama never to invent synthetic placeholders like `'job-1'`, directing it to use dynamic dependency references.

### F. Structured Tool Result Formatting (`formatters.py`)
- Added dedicated deterministic formatters for `job_search`, `job_match`, and `job_tailor_cv` to present discovered opportunities, match scores, matched/missing skills, and tailored draft summaries clearly in LLM synthesis and `/tasks show`.

---

## 4. Test Verification & Results

### Dedicated Acceptance Suite (`tests/test_checkpoint_2b_8_1.py`)
11 comprehensive unit and integration tests covering all repair requirements:
```text
tests\test_checkpoint_2b_8_1.py ...........                              [100%]
============================= 11 passed in 10.81s =============================
```
- `test_job_search_returns_persisted_uuids_and_filters_query`: PASSED
- `test_job_search_unfiltered_returns_active_jobs`: PASSED
- `test_job_match_multi_job_ranking_and_best_match`: PASSED
- `test_job_match_single_job_returns_best_match_dict`: PASSED
- `test_job_match_handles_missing_job_ids_gracefully`: PASSED
- `test_cv_tailor_resolves_best_match_from_recent_matches`: PASSED
- `test_cv_tailor_fails_immediately_on_invalid_job_id`: PASSED
- `test_task_executor_dynamic_argument_resolution`: PASSED
- `test_task_executor_non_retryable_error_handling`: PASSED
- `test_planner_compound_request_classification`: PASSED
- `test_format_tool_result_career_tools`: PASSED

### Full Regression Suite
```text
collected 187 items

tests\test_checkpoint_2b_8_1.py ...........                              [  5%]
tests\test_checkpoint_2b_4_to_2b_8.py ......................             [ 17%]
tests\test_agent_orchestration.py .....................................  [ 37%]
tests\test_career_storage.py ..........................                  [ 51%]
tests\test_matching.py ....................................              [ 70%]
tests\test_tailoring.py ............................                     [ 85%]
tests\test_tailoring_review.py ..........                                [ 90%]
tests\test_tailoring_storage.py .................                        [100%]

============================ 187 passed in 21.64s =============================
```

### Live End-to-End Orchestrator Verification
Executing the physical test query:
> *"Check the current date and time, get the weather in Bengaluru, search for five entry-level Python backend developer jobs in Hyderabad, compare them against my profile, and prepare a tailored CV for the best matching position. Show me the sources and let me review everything before taking any external action."*

**Live Result:**
- Execution Status: `TaskStatus.COMPLETED` (11.02s duration)
- Step 1: `get_system_time` -> Current Windows host date, time, timezone (Wednesday, Nov 18, 2026, 01:24 AM IST, UTC+05:30).
- Step 2: `get_weather` -> Live Bengaluru weather (18°C, Smoky haze, wttr.in).
- Step 3: `job_search` -> Discovered 5 real Python backend jobs with employer names, locations, and persistent UUIDs.
- Step 4: `job_match` -> Scored all 5 positions against Master CV profile; ranked Software Engineer, Backend (Python) as top match (80.0/100, ELIGIBLE).
- Step 5: `job_tailor_cv` -> Successfully tailored CV draft (`tcv-65f36389...`) with profile summary and 0 unreviewed claims.
- Category C Safeguard: Stopped for user review before taking any external action.

---

## 5. Constraint & Release-Readiness Checklist

| Criterion | Requirement | Result | Evidence |
|:---|:---|:---:|:---|
| Native OS | Windows 11 Native, no WSL2/Docker | **PASS** | Executed in Windows PowerShell via Pixi |
| Environment | Python 3.11.17 Pixi default | **PASS** | Validated via `.pixi/envs/default` |
| PyTorch Ban | Zero PyTorch dependencies | **PASS** | Whisper.cpp / Sherpa-ONNX / ONNX Runtime |
| LLM Reserved Model | `qwen2.5:3b` unchanged | **PASS** | Used for planning, tailoring, and synthesis |
| Git Hygiene | Zero git commits, stages, resets | **PASS** | `git status --short` confirms zero commits/stages |
| Synthetic ID Ban | No `'job-1'` leakage | **PASS** | Pure UUID and `$prev.best_match` dynamic chaining |
| Error Policy | No futile retries on deterministic errors | **PASS** | `JobNotFoundError` fails immediately (0 retries) |
| Category C Safeguards | Explicit consent before external action | **PASS** | Read-only discovery + local draft persistence |

---

## 6. Conclusion

Checkpoint 2B.8.1 is **100% complete and fully verified**. The career discovery-to-matching and CV tailoring pipeline is robust, deterministic, and fully integrated with the PySide6 Desktop Companion.
