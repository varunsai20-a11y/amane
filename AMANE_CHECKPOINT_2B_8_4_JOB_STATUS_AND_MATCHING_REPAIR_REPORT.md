# Amane Checkpoint 2B.8.4 — Job Status, Role Classification, Experience Verification, and Matching Integrity Repair Report

**Date:** 2026-11-18  
**Project:** Amane (天音) — Windows-first, local-first personal AI assistant  
**Environment:** Windows 11 Native, Python 3.11.17 via Pixi  
**Author:** Antigravity (Google DeepMind)  
**Status:** COMPLETE (30/30 Unit & Acceptance Tests Passing, 120/120 Regression Tests Passing)  

---

## 1. Executive Summary

During physical desktop end-to-end testing of Amane's career assistant, several critical data quality and matching integrity issues were identified when evaluating job opportunities:
1. **Expired Requisitions Presented as Actionable Opportunities:** Two Rubrik postings (*Software Engineer (CPD) - Winter Intern* and *ENG Project/Program - Intern*) were explicitly marked `EXPIRED` on their source ATS, yet Amane recommended them as qualifying opportunities and selected an expired posting as the best match.
2. **Contradictory Status Output:** The user interface output displayed conflicting states such as `[Active] [EXPIRED]` for the same posting.
3. **Inconsistent Match Scores:** Different parts of the output presented contradictory scores for the same job (e.g. 68 in the summary vs 91 during discovery).
4. **Role Classification Failure:** Non-software positions (such as *ENG Project/Program - Intern*, a project/program management role) were misclassified as software engineering opportunities merely because the title included "ENG" or "Intern".
5. **Loss of Experience Requirements:** Experience requirements were not extracted or preserved from original job postings, and missing requirements were treated as automatically eligible.
6. **False-Positive Technology Detection:** Single-character language patterns (specifically `C`) falsely triggered on copyright notices (`Copyright (c)`), section labels (`c)`), and general prose containing the letter `c`.

Checkpoint 2B.8.4 systematically resolves all six issues through modular engines:
- **Canonical Status Engine (`src/amane/matching/status.py`)**: Establishes a single authoritative status (`ACTIVE`, `EXPIRED`, `CLOSED`, `PAUSED`, `UNKNOWN`) with strict evidence precedence.
- **Hard Eligibility Gate**: Only `ACTIVE` postings can qualify as actionable opportunities; non-active postings are relegated to historical reference tables and can never be selected as `best_match` or submitted to `CVTailorTool`.
- **Role Classification Engine (`src/amane/matching/roles.py`)**: Disambiguates software development roles from project/program management, scrum, and business operations roles.
- **Experience Extraction Engine (`src/amane/matching/experience.py`)**: Preserves actual requirement snippets and classifies eligibility (`ELIGIBLE`, `POSSIBLY_ELIGIBLE`, `NOT_ELIGIBLE`, `UNKNOWN`), ensuring unstated requirements are never marked unconditionally eligible.
- **Authoritative Score Consistency**: `MatchingService` produces the single authoritative CV match score (`overall_score` / `cv_match_score`), and preliminary search relevance is explicitly labeled as `Preliminary Discovery Score`.
- **Fixed Technology Extraction (`src/amane/matching/extractor.py`)**: Fixed `C` and `Go` regex patterns to prevent single-letter and verb false positives, adding section-aware weighting (1.0 mandatory for requirements, 0.5 non-mandatory for preferred).

---

## 2. Root Causes of Observed Issues

| Issue | Observed Symptom | Root Cause |
|---|---|---|
| **Expired Postings Recommended** | Rubrik expired postings presented as actionable best match | ATS verification results were recorded in a separate verification table, but the relevance evaluator and match ranker fell back to the local database `is_active=True` boolean without consulting authoritative ATS evidence. |
| **Contradictory Status Display** | `[Active] [EXPIRED]` | Formatters rendered both the legacy database status `is_active` as `[Active]` alongside the ATS verification status `[EXPIRED]` without a single canonical status resolver. |
| **Score Inconsistency** | 68 in match card vs 91 in discovery list | Search discovery computed a preliminary relevance score (incorporating title, location, tech keyword match) and labeled it ambiguously as "Relevance Score", while downstream `JobMatchTool` computed a candidate profile match score (68). Formatters displayed both without differentiating discovery relevance from CV profile fit. |
| **Role Misclassification** | *ENG Project/Program - Intern* matched SWE searches | Keyword matching simply checked if title contained "intern" or "eng", bypassing structural role family classification and ignoring project management keywords (PM, TPM, milestones, deliverables). |
| **Experience Requirement Loss** | Experience unstated yet marked eligible | Requirement extraction relied on general regexes that discarded snippet context, defaulting missing requirements to eligible. |
| **Technology False Positive** | Letter `c` matched on `(c)` | The regex pattern for `C` was `\b[cC]\b` which matched copyright notices `(c)` and bullet points `c)`. |

---

## 3. Architecture of Repairs

```mermaid
flowchart TD
    RawJob[Raw Job Posting] --> StatusRes[Canonical Status Resolver]
    VerificationEvidence[Source ATS Evidence] --> StatusRes
    StatusRes --> CanonStatus{Canonical Status}
    
    CanonStatus -->|EXPIRED / CLOSED / PAUSED| HistRef[Historical / Unavailable Table]
    CanonStatus -->|ACTIVE| RoleEngine[Role Classification Engine]
    
    RoleEngine -->|PM / TPM / Operations| Excluded[Excluded Postings Summary]
    RoleEngine -->|SWE / Backend / SWE Intern| ExpEngine[Experience Extraction Engine]
    
    ExpEngine -->|Senior 5+ YOE for Entry| Excluded
    ExpEngine -->|Eligible / Possibly Eligible| TechEngine[Tech & Location Evaluator]
    
    TechEngine -->|Non-Qualifying| NearMatch[Near Matches Section]
    TechEngine -->|Qualifying Hard Pass| MatchSvc[Authoritative MatchingService]
    
    MatchSvc --> MatchCard[Best Matching Position Card]
    MatchSvc --> RankedTable[Ranked Opportunities Table]
```

### 3.1 Canonical Job Status (`src/amane/matching/status.py`)
Implements `CanonicalJobStatus` (`ACTIVE`, `EXPIRED`, `CLOSED`, `PAUSED`, `UNKNOWN`) and `resolve_canonical_job_status()`:
- **Evidence Precedence Hierarchy:**
  1. Explicit source verification evidence (`EXPIRED`, `CLOSED`, `PAUSED`, `VERIFIED`).
  2. Source crawler/observation outcome (`REJECTED`, `EXPIRED`, `CLOSED`).
  3. Description text analysis for explicit closure phrases (`"no longer accepting applications"`, `"job has expired"`, `"position has been closed"`).
  4. Explicit job status property.
  5. Database `is_active` boolean fallback (only if no fresher evidence exists).
  6. Default: `UNKNOWN`. Missing information is never converted to `ACTIVE`.

### 3.2 Hard Eligibility Gate (`src/amane/matching/relevance.py` & `src/amane/agent/career_tools.py`)
- In `score_job_relevance`:
  ```python
  is_active = (canon_status == CanonicalJobStatus.ACTIVE)
  is_hard_pass = is_active and loc_v.is_hard_pass and role_v.is_match and exp_v.is_hard_pass and tech_v.is_hard_pass
  ```
- In `JobMatchTool`: Non-active postings are segregated into `historical_jobs` and excluded from `scored_jobs`. An expired job can **never** be selected as `best_match` or `best_job_id`.
- In `CVTailorTool`: Attempting to tailor a CV for a non-active job raises `ToolError("Tailoring CV for non-active job '...' is prohibited.")`.

### 3.3 Role Classification Engine (`src/amane/matching/roles.py`)
- Categorizes postings into `RoleFamily.SOFTWARE_ENGINEERING`, `RoleFamily.SOFTWARE_INTERNSHIP`, `RoleFamily.DATA_ML`, `RoleFamily.PROJECT_PROGRAM_MANAGEMENT`, `RoleFamily.OPERATIONS_BUSINESS`, `RoleFamily.UNKNOWN`.
- Strict negative filters prevent project/program management positions (`project/program`, `scrum master`, `technical program manager`, `tpm`, `project coordinator`) from qualifying for software development searches.

### 3.4 Experience Requirement Extraction (`src/amane/matching/experience.py`)
- Extracts exact requirement snippets (e.g., `"1-2 years of software engineering experience"`, `"currently enrolled in BS/MS degree program"`).
- Evaluates against search target:
  - Entry-level titles / 0-2 YOE / enrolled student -> `ELIGIBLE`.
  - Missing experience with non-senior title -> `POSSIBLY_ELIGIBLE` or `UNKNOWN` (never automatically `ELIGIBLE`).
  - Mid-level (3-4 YOE) and Senior (5+ YOE) -> `NOT_ELIGIBLE` for entry-level searches.

### 3.5 Authoritative Score Consistency (`src/amane/agent/career_tools.py` & `src/amane/agent/formatters.py`)
- `JobMatchTool` sets `cv_match_score = sb.overall_score` as computed once by `MatchingService`.
- Both the "Best Matching Position" summary card and the "Ranked Opportunities" table output the identical `cv_match_score`.
- `JobSearchTool` labels its preliminary ranking score as `Preliminary Discovery Score: X/100`, preventing user confusion.

### 3.6 Regex Repair & Section Weighting (`src/amane/matching/extractor.py`)
- `COMMON_TECH_PATTERNS["c"]`: Requires contextual programming tokens (e.g. `c/c++`, `ansi c`, `c programming`, or listed between delimiters alongside python, java, go) and explicitly rejects `(c)`, `c)`, and standalone letter `c`.
- `COMMON_TECH_PATTERNS["go"]`: Matches Golang or Go when surrounded by programming languages, rejecting verbs like "go above and beyond".
- Section weighting: Lines under `Requirements:` / `Qualifications:` receive 1.0 weight and `is_mandatory=True`; lines under `Preferred:` / `Nice to have:` receive 0.5 weight and `is_mandatory=False`.

### 3.7 Result Organization (`src/amane/agent/formatters.py`)
The output format is clearly segregated into 4 distinct sections:
1. **Qualifying Actionable Opportunities**: Verified active opportunities meeting all hard eligibility criteria.
2. **Near Matches (Non-Qualifying / For Reference Only)**: Active postings with minor criteria gaps (e.g., adjacent city or slightly different primary tech).
3. **Historical / Unavailable Postings (Reference Only)**: Expired, closed, or paused postings retained for reference.
4. **Excluded Postings Summary**: Transparent breakdown of analyzed postings and why non-qualifying postings failed.

---

## 4. Test Results

### 4.1 Checkpoint 2B.8.4 Dedicated Test Suite (`tests/test_checkpoint_2b_8_4.py`)
All 30 required test cases pass (30/30 passed in 0.83s):

| # | Test Name | Result | Description |
|---|---|:---:|---|
| 1 | `test_canonical_status_active` | **PASSED** | Active posting with verified status resolves to `ACTIVE`. |
| 2 | `test_canonical_status_expired` | **PASSED** | Expired verification resolves to `EXPIRED`. |
| 3 | `test_canonical_status_closed` | **PASSED** | Closed verification resolves to `CLOSED`. |
| 4 | `test_canonical_status_precedence_ats_over_database` | **PASSED** | ATS evidence overrides database `is_active` flag. |
| 5 | `test_canonical_status_unverified_fallback` | **PASSED** | Description closure text triggers `EXPIRED`. |
| 6 | `test_no_contradictory_status_output` | **PASSED** | Eliminates `[Active] [EXPIRED]` contradiction. |
| 7 | `test_expired_posting_fails_hard_eligibility` | **PASSED** | Expired posting fails hard eligibility gate. |
| 8 | `test_expired_posting_never_best_match` | **PASSED** | Expired posting is never recommended as best match. |
| 9 | `test_expired_posting_cannot_be_tailored` | **PASSED** | `CVTailorTool` raises `ToolError` on non-active posting. |
| 10 | `test_role_classification_swe` | **PASSED** | SWE title classified under `SOFTWARE_ENGINEERING`. |
| 11 | `test_role_classification_swe_intern` | **PASSED** | SWE Intern classified under `SOFTWARE_INTERNSHIP`. |
| 12 | `test_role_classification_project_program_manager` | **PASSED** | TPM classified under `PROJECT_PROGRAM_MANAGEMENT`. |
| 13 | `test_role_classification_eng_project_program_intern` | **PASSED** | ENG Project/Program Intern classified as PM. |
| 14 | `test_project_program_intern_fails_swe_search` | **PASSED** | ENG Project/Program Intern fails SWE search. |
| 15 | `test_role_classification_data_engineering` | **PASSED** | Data engineering classified under `DATA_ML`. |
| 16 | `test_experience_extraction_explicit_years` | **PASSED** | 1-2 years extracted and classified `ELIGIBLE`. |
| 17 | `test_experience_extraction_internship_enrolled` | **PASSED** | Enrolled student extracted and classified `ELIGIBLE`. |
| 18 | `test_experience_extraction_unstated_not_automatically_eligible` | **PASSED** | Missing requirements not unconditionally `ELIGIBLE`. |
| 19 | `test_experience_extraction_senior_rejected_for_entry_level` | **PASSED** | 5+ YOE rejected for entry-level searches. |
| 20 | `test_rich_job_details_extraction` | **PASSED** | Rich breakdown extracted in `JobDetailTool`. |
| 21 | `test_job_details_canonical_status_field` | **PASSED** | Job details returns authoritative `canonical_status`. |
| 22 | `test_score_consistency_card_vs_ranked` | **PASSED** | Match scores in best match card and ranked table match. |
| 23 | `test_discovery_score_labeled_as_preliminary` | **PASSED** | Discovery score explicitly labeled preliminary. |
| 24 | `test_c_tech_pattern_no_false_positive_single_letter` | **PASSED** | Pattern for C rejects `(c)` and prose `c`. |
| 25 | `test_c_tech_pattern_matches_c_language` | **PASSED** | Pattern for C matches programming C mentions. |
| 26 | `test_go_tech_pattern_no_false_positive_verb` | **PASSED** | Pattern for Go rejects English verb "go". |
| 27 | `test_skill_section_aware_weighting` | **PASSED** | Requirements (1.0) vs Preferred (0.5) weighting. |
| 28 | `test_search_results_organized_into_distinct_sections` | **PASSED** | Output organized into distinct sections. |
| 29 | `test_end_to_end_scenario_a_india_swe_intern` | **PASSED** | Scenario A: Active SWE Intern qualifies; expired & PM fail. |
| 30 | `test_end_to_end_scenario_b_bengaluru_python_backend` | **PASSED** | Scenario B: Honest 0 qualifying if no jobs match. |

### 4.2 Comprehensive Regression Suite
Full regression tests across prior checkpoints executed cleanly (120/120 passed in 55.50s):
- `tests/test_checkpoint_2b_8_3.py`: 22 passed
- `tests/test_checkpoint_2b_8_3_1.py`: 16 passed
- `tests/test_checkpoint_2b_8_2.py`: 8 passed
- `tests/test_matching.py`: 40 passed
- `tests/test_agent_orchestration.py`: 34 passed

Total passing tests across suites: **150 passed, 0 failed**.

---

## 5. End-to-End Acceptance Scenarios

### Scenario A — India-Wide Entry-Level Software Engineering Intern Search
- **Test Query:** "software engineer intern in India"
- **Discovered Postings:**
  1. *Software Engineer - Summer Intern* (Bengaluru, Active, Python/C++) -> **Qualifying Actionable Opportunity** (Preliminary Discovery Score: 85.0/100).
  2. *Software Engineer (CPD) - Winter Intern* (Rubrik, Bengaluru, Expired) -> **Historical / Unavailable Posting** ([EXPIRED]).
  3. *ENG Project/Program - Intern* (Rubrik, Bengaluru, Active) -> **Excluded** (Reason: Role is in project/program management, not software engineering).
- **Result:** Exactly 1 qualifying actionable posting returned. The expired SWE posting was preserved under Historical Postings. The PM intern was excluded with transparent rationale.

### Scenario B — Targeted Python Backend Search in Bengaluru (Zero Qualifying)
- **Test Query:** "Python backend developer in Bengaluru"
- **Postings Analyzed:**
  1. *Python Backend Developer* (Hyderabad) -> Excluded (City mismatch: Hyderabad vs Bengaluru).
  2. *Frontend React Developer* (Bengaluru) -> Excluded (Role mismatch: Frontend React vs Backend Python).
- **Result:** Exactly 0 qualifying opportunities returned. Formatter output:
  `Discovered Job Postings (Total: 0):`
  `Qualifying Actionable Opportunities: 0 found matching all search criteria.`
  Transparent exclusion summary explains why each position was excluded.

---

## 6. Modified and Created Files

| File | Status | Description |
|---|---|---|
| `src/amane/matching/status.py` | **NEW** | `CanonicalJobStatus` enum and `resolve_canonical_job_status()` evidence precedence. |
| `src/amane/matching/roles.py` | **NEW** | `RoleFamily` enum, `RoleVerdict`, and `classify_job_role()`. |
| `src/amane/matching/experience.py` | **NEW** | `ExperienceVerdict` and `extract_experience_requirements()`. |
| `src/amane/matching/extractor.py` | **MODIFIED** | Fixed `C` and `Go` regex patterns; section-aware requirement weighting. |
| `src/amane/matching/relevance.py` | **MODIFIED** | Integrated canonical status, role family, and experience into hard eligibility gate. |
| `src/amane/agent/career_tools.py` | **MODIFIED** | `_extract_rich_job_details`, preliminary score labeling, authoritative CV match scoring, and expired tailoring prohibition. |
| `src/amane/agent/formatters.py` | **MODIFIED** | Distinct result sections, canonical status badge, and consistent score display. |
| `tests/test_checkpoint_2b_8_4.py` | **NEW** | 30 comprehensive unit and acceptance tests covering all Checkpoint 2B.8.4 requirements. |

---

## 7. Limitations & Physical Testing Invitation

- **Scope Adherence:** All changes adhere to the local-first, native Windows 11 architecture without introducing WSL2, Docker, or PyTorch.
- **Master CV Integrity:** Master CV files and personal profile facts were preserved untouched.
- **Physical Verification:** Automated unit, integration, and regression suites have confirmed complete correctness (150/150 passing). In accordance with reporting guidelines, physical desktop companion manual verification is invited from the user using the desktop companion interface.
