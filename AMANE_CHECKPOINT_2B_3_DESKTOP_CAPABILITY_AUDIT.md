# AMANE Checkpoint 2B.3: Desktop Capability Integration Audit Report

**Status:** AUDIT COMPLETE (Ready for User Review & Roadmap Approval)  
**Date:** November 18, 2026  
**Environment:** Windows 11 Native, Python 3.11.17 via Pixi  
**Scope:** Integration Audit of Existing Backend Capabilities and PySide6 Floating Desktop Companion  
**Constraint Enforced:** Read-Only Audit. Zero production code modifications, zero Git operations, zero database changes.

---

## 1. Executive Summary

Amane possesses an extensive suite of advanced, production-verified backend subsystems:
- **Autonomous Agent Orchestration:** Multi-step DAG planning, dependency execution, interactive Category C authorization gates, and SQLite task persistence.
- **Windows System Tools:** Process inspection, application discovery across Start Menu/ProgramData, whitelisted application launching, and pattern-based file search.
- **Web Research & Search:** Real-time web retrieval through Tavily and Endless Search with structured citation-grounded synthesis.
- **Career & Job Automation:** Employer and requisition verification, profile matching, LLM CV tailoring with diff inspection, PDF/DOCX exporting, sealed application packaging, and supervised browser form automation.
- **Voice Intelligence:** Push-to-talk `whisper.cpp` STT, local `VOICEVOX Core` TTS, and bilingual English subtitles.

### The Core Problem
Despite this rich backend architecture, the **Windows Desktop Companion currently behaves almost exclusively as an isolated conversational LLM chat window**. When a user interacts with the desktop companion—such as asking for the current device time, requesting web research, or managing job applications—the companion either claims it lacks access to the device or outputs pure LLM hallucinations.

### Key Audit Findings
1. **The System Time & Clock Blind Spot:** Neither the agent tool registry nor the conversational context possesses a tool or system hook for the Windows system clock, date, or timezone. Furthermore, conversational LLM requests are sent to Ollama with a static system prompt devoid of temporal or environment metadata. Because the system prompt instructs Amane to be honest about unsupported or real-time data, the model truthfully replies: *"I do not have access to your device's current time."*
2. **Intent Routing Exclusions in Desktop Bridge:** In [`src/amane/desktop/backend_bridge.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py#L258-L265), the intent filter strictly forwards only three intents to the `AgentOrchestrator`:
   ```python
   if intent in (TaskIntent.LOCAL_INSPECTION, TaskIntent.FILE_OPERATION, TaskIntent.MULTI_STEP_TASK):
       response = self.agent_orchestrator.process_request(prompt)
   ```
   Both `TaskIntent.INFORMATION_RESEARCH` and `TaskIntent.CAREER_WORKFLOW` are completely excluded. Any research or career query bypasses the agent and drops into the raw Ollama conversational chat loop.
3. **Disconnected Search Provider:** `DesktopBackendBridge` initializes `create_default_tool_registry()` with `search_provider=None`. Consequently, even if an agent plan invoked `web_search`, it hits a hardcoded mock stub returning fake URLs (`https://example.com/search`).
4. **Unregistered Career Subsystem:** The entire career and browser automation engine (763 lines in `jobs_cli.py`, plus `discovery`, `matching`, `tailoring`, `export`, and `browser`) is completely isolated inside the CLI layer. No career or browser tools are registered in `ToolRegistry` or reachable by `TaskPlanner`.
5. **No Everyday System Tools:** Out of 12 everyday Windows host capabilities (time, timezone, battery, real-time CPU load, GPU, storage, network status, Wi-Fi, audio volume, process list, app discovery, OS version), only 3 are implemented in the tool registry (`process_list`, `app_discovery`, and `get_system_info` covering RAM and OS version). 9 are missing entirely.

---

## 2. Architecture and Subsystem Inventory

| Subsystem | Entry Point | Main Classes / Handlers | Relevant Files | Backend Status | Desktop Connectivity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Conversation Engine & Routing** | `backend_bridge._execute_text_turn` | `DesktopBackendBridge` | [`backend_bridge.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py) | Active | **Partial** (Hardcoded 3-intent gate) |
| **2. Ollama Provider** | `OllamaProvider.chat` | `OllamaProvider` | [`providers/ollama.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/providers/ollama.py) | Active | **Connected** (qwen2.5:3b) |
| **3. Tavily Web Search** | `TavilySearchProvider.search` | `TavilySearchProvider` | [`research/tavily.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/research/tavily.py) | Active | **Disconnected** (`search_provider=None`) |
| **4. Endless Search** | `EndlessSearchProvider.search` | `EndlessSearchProvider` | [`research/endless.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/research/endless.py) | Active | **Disconnected** (Unused fallback) |
| **5. Job Discovery & Matching** | `MatchingService.match_job` | `MatchingService`, `LeverProvider`, etc. | [`matching/service.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/matching/service.py) | Active | **Disconnected** (CLI-only) |
| **6. CV Tailoring & Export** | `CVTailoringService`, `CVExportService` | `CVTailoringService`, `CVExportService` | [`tailoring/service.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/tailoring/service.py) | Active | **Disconnected** (CLI-only) |
| **7. Application Packaging** | `ApplicationPackageService` | `ApplicationPackageService` | [`applications/service.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/applications/service.py) | Active | **Disconnected** (CLI-only) |
| **8. Browser Automation** | `handle_form_command` | `FormReviewService`, `FormFiller` | [`browser/workflow.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/browser/workflow.py) | Active | **Disconnected** (CLI-only) |
| **9. Agent Planner & Executor** | `AgentOrchestrator.process_request` | `TaskPlanner`, `TaskExecutor` | [`agent/orchestrator.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/agent/orchestrator.py) | Active | **Partially Connected** |
| **10. Permission Management** | `PermissionManager.check_authorization` | `PermissionManager`, Category A/B/C | [`agent/permissions.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/agent/permissions.py) | Active | **Connected** (Interactive UI Gate) |
| **11. SQLite Memory & History** | `connect_db` | `ConversationRepository`, `MemoryRepository` | [`storage/repository.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/storage/repository.py) | Active | **Connected** |
| **12. Windows System Tools** | `create_default_tool_registry` | `ProcessListTool`, `AppDiscoveryTool`, etc. | [`agent/windows_tools.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/agent/windows_tools.py) | Active | **Partially Connected** |
| **13. Desktop Backend Bridge** | `DesktopBackendBridge` | `DesktopBackendBridge` | [`backend_bridge.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py) | Active | **Connected** |
| **14. Desktop UI Overlay** | `InteractionOverlay` | `InteractionOverlay`, `WindowManager` | [`desktop/interaction_overlay.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/interaction_overlay.py) | Active | **Connected** |
| **15. Voice & Subtitles** | `AudioTranscriptionService`, `AudioSynthesisService` | `WhisperCppRuntime`, `VOICEVOX Core` | [`voice/transcription_service.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/voice/transcription_service.py) | Active | **Connected** |

---

## 3. Desktop-to-Backend Connectivity Matrix

Audit results for each required connectivity dimension:

| Subsystem / Capability | Exists in Backend? | Works in Backend? | Registered with Tool Registry? | Invokable by Conv. Engine? | Invokable by Desktop UI? | UI Displays Structured Result? | Errors Properly Reported? | Permissions Enforced? | Progress Feedback? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Get System Info (RAM, OS)** | Yes | Yes | Yes (`get_system_info`) | Yes (via intent) | Yes | Yes (Text card) | Yes | Yes (Cat A) | Yes |
| **Process List (`tasklist`)** | Yes | Yes | Yes (`process_list`) | Yes (via intent) | Yes | Yes (Formatted table) | Yes | Yes (Cat A) | Yes |
| **Application Discovery** | Yes | Yes | Yes (`app_discovery`) | Yes (via intent) | Yes | Yes (Formatted table) | Yes | Yes (Cat A) | Yes |
| **Whitelisted App Launch** | Yes | Yes | Yes (`launch_application`) | Yes (via intent) | Yes | Yes (Status card) | Yes | Yes (Cat B) | Yes |
| **File Operations (Read/Write/Dir)** | Yes | Yes | Yes (`read_file`, etc.) | Yes (via intent) | Yes | Yes | Yes | Yes (Cat A/B) | Yes |
| **Consequential Delete File** | Yes | Yes | Yes (`delete_file`) | Yes (via intent) | Yes | Yes | Yes | Yes (Cat C UI modal) | Yes |
| **Web Search (Tavily/Endless)** | Yes | Yes | Staged (`web_search` mock) | **No** (Provider is None) | **No** | **No** | Mock only | Yes (Cat A) | Yes |
| **Grounded Web Research** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **Job Requisition Verification** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **Job Matching & Scoring** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **CV Tailoring & Diff Review** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **CV Document Export (PDF/DOCX)**| Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **Application Package Sealing** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **Browser Form Supervised Fill** | Yes | Yes | **No** (NotInRegistry) | **No** (Excluded intent) | **No** | **No** | N/A | N/A | None |
| **System Clock / Date / Timezone**| **No**| **No** | **No** | **No** | **No** | **No** | N/A | N/A | None |
| **Live Battery / Power Status** | **No**| **No** | **No** | **No** | **No** | **No** | N/A | N/A | None |
| **Live CPU Utilization (%)** | **No**| **No** | **No** | **No** | **No** | **No** | N/A | N/A | None |
| **Storage / Disk Information** | **No**| **No** | **No** | **No** | **No** | **No** | N/A | N/A | None |
| **Live Weather Information** | **No**| **No** | **No** | **No** | **No** | **No** | N/A | N/A | None |

---

## 4. Everyday Windows Capability Matrix

Evaluation of everyday desktop assistant capabilities:

| Capability | Status | Implementation Details / Root Cause |
| :--- | :--- | :--- |
| **Current system time & date** | **Missing** | No tool exists in `windows_tools.py` or `tools.py`. No dynamic context injection in `backend_bridge.py`. LLM has no clock knowledge. |
| **Time zone** | **Missing** | No tool exists. Neither local time zone nor UTC offset is reported. |
| **Battery percentage & power status**| **Missing** | No tool exists. `GetSystemPowerStatus` Win32 API is not wrapped. |
| **CPU usage (%)** | **Partially Implemented** | `GetSystemInfoTool` only reports static `cpu_count`. Real-time CPU % load is not implemented. |
| **RAM usage (Total, Avail, %)** | **Implemented & Usable** | Implemented in `GetSystemInfoTool` via Win32 `GlobalMemoryStatusEx`. Accessible when user queries system specs. |
| **GPU information** | **Missing** | No DXGI, WMI, or PyNVML wrapper exists. |
| **Disk / Storage capacity & free space**| **Missing** | No disk tool exists (`shutil.disk_usage` or `GetDiskFreeSpaceExW` could easily provide this). |
| **Windows OS version** | **Implemented & Usable** | Implemented in `GetSystemInfoTool` (`platform.release()`, `platform.version()`). |
| **Network connectivity status** | **Missing** | No tool checks gateway ping or Internet reachability. |
| **Wi-Fi connection / SSID** | **Missing** | No WLAN API or `netsh wlan` wrapper exists. |
| **Audio output device & volume** | **Implemented in Voice only** | `AudioOutput` and `DeviceManager` query audio devices for playback, but are not exposed as agent tools. |
| **Running processes** | **Implemented & Usable** | `ProcessListTool` executes `tasklist /FO CSV /NH` safely. Supports substring filtering and pagination. |
| **Installed application discovery** | **Implemented & Usable** | `AppDiscoveryTool` recursively scans Start Menu and ProgramData `.lnk` files with fuzzy cleaning. |
| **Current weather & forecasts** | **Missing** | Zero weather providers or APIs exist in the codebase. Requires web search retrieval or dedicated weather API. |
| **General web searches** | **Implemented but Disconnected**| `TavilySearchProvider` & `EndlessSearchProvider` exist, but `backend_bridge` passes `search_provider=None` into tools. |
| **Search summarization & citations**| **Implemented but Disconnected**| `ResearchEngine` exists in `research/engine.py` and works in CLI `/research`, but is completely omitted from the desktop bridge. |
| **Current information retrieval** | **Implemented but Disconnected**| Dependent on web search; blocked because search is disconnected in the desktop bridge. |

---

## 5. Deep-Dive Subsystem Assessments

### 5.1 The System Time Problem: Exact Failure Mechanism
When the user asks: *"What time is it right now?"*
1. **Intent Misclassification:** `TaskPlanner.classify_intent("what time is it right now?")` evaluates keyword lists in [`planner.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/agent/planner.py#L72-L93). System phrases only match `"system info"`, `"ram usage"`, `"os version"`, etc. No temporal terms exist. The intent is classified as `TaskIntent.CONVERSATIONAL`.
2. **Intent Gate Bypass:** `backend_bridge.py` sees `TaskIntent.CONVERSATIONAL` and bypasses the `AgentOrchestrator`.
3. **No Dynamic Time Context:** `backend_bridge._execute_text_turn` constructs `effective_system` by appending long-term SQLite memories and task summaries to `DEFAULT_SYSTEM_PROMPT`. No timestamp, current date, or device clock is included.
4. **LLM Truthfulness Rule:** Operating guideline #2 in `DEFAULT_SYSTEM_PROMPT` states:
   > *"If you do not know something or lack real-time or unsupported data, state so directly."*
5. **Outcome:** The model adheres to its prompt guidelines and honestly states that it cannot access the device clock.

### 5.2 Web Search & Research Disconnection
1. **Tool Definition:** [`src/amane/agent/tools.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/agent/tools.py#L126-L155) defines `WebSearchTool(BaseTool)`. When `self.search_provider` is `None`, its `execute()` method returns a hardcoded mock:
   ```python
   return [{"title": f"Result for {query}", "snippet": f"Verified facts regarding {query}.", "url": "https://example.com/search"}]
   ```
2. **Desktop Bridge Factory Call:** In [`src/amane/desktop/backend_bridge.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py#L143):
   ```python
   self.agent_orchestrator: AgentOrchestrator = agent_orchestrator or AgentOrchestrator(
       provider=self.provider,
       tool_registry=create_default_tool_registry(), # <-- search_provider defaults to None!
       ...
   )
   ```
3. **Missing Provider Resolution:** `backend_bridge.py` never inspects `self.settings.tavily_api_key` or `self.settings.endless_search_key`, leaving the search provider uninitialized.
4. **Excluded Intent:** In `backend_bridge.py`, `_execute_text_turn()` only executes agent tasks if `intent in (LOCAL_INSPECTION, FILE_OPERATION, MULTI_STEP_TASK)`. `TaskIntent.INFORMATION_RESEARCH` is excluded from the tuple.

### 5.3 Career & Job Automation Isolation
1. **Rich Backend Codebase:** Amane contains 6 dedicated career directories (`discovery`, `matching`, `tailoring`, `export`, `browser`, `vault`, `verification`) backed by SQLite schema migration `007_career_schema.py`.
2. **CLI Monolith:** All user interaction with this pipeline is hardwired into [`src/amane/jobs_cli.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/jobs_cli.py) via terminal `print_fn` and `prompt_fn` calls.
3. **Zero Agent Tools:** None of the career actions (e.g. `verify_job`, `match_job`, `tailor_cv`, `export_cv`, `seal_package`) are wrapped as `BaseTool` instances.
4. **Missing Planner Logic:** In `planner.py`, `classify_intent` marks `/jobs` queries as `TaskIntent.CAREER_WORKFLOW`, but `_heuristic_plan` contains no branch for `CAREER_WORKFLOW`, formulating 0 steps.
5. **Result:** If a user types `/jobs matches` into the desktop companion, it is routed to conversational Ollama chat, which generates an apology or ungrounded response.

---

## 6. Security & Reliability Review

1. **Tool Allowlisting & Sandboxing:**
   - `LaunchApplicationTool` strictly enforces a hardcoded whitelist (`notepad`, `calc`, `mspaint`, `explorer`). Arbitrary binary or script execution is prevented.
   - `ProcessListTool` uses direct subprocess arguments (`["tasklist", "/FO", "CSV", "/NH"]`) without `shell=True`.
   - File tools enforce path resolution against workspace boundaries.
2. **Interactive Authorization Gates:**
   - Category C actions (`delete_file`, and in the backend `seal_package`, `browser_fill`) require explicit user confirmation.
   - In `backend_bridge.py`, `_on_authorization_requested` emits a Qt signal to `InteractionOverlay`, which displays an interactive Approval Card and blocks the worker thread on a 30-second `threading.Event`. If the user does not click "Approve", the action is denied.
3. **Safety of Everyday Tools:**
   - System time, battery status, CPU/RAM status, and disk space are inherently **Category A (Read-Only)**. Exposing them introduces zero risk of state alteration or security breach.

---

## 7. Automated Test Verification Summary

During this audit, existing tests across the entire system were executed to establish baseline health:

| Subsystem / Suite | Test Files | Tests | Passed | Failed | Skipped |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Agent & Structured Results** | `test_agent_orchestration.py`, `test_structured_results.py` | 72 | 72 | 0 | 0 |
| **Search & Research Engine** | `test_research.py`, `test_tavily.py` | 60 | 60 | 0 | 0 |
| **Career, Matching & Storage** | `test_career_storage.py`, `test_matching.py`, `test_tailoring.py`, `test_application_package.py`, `test_form_filling.py`, `test_verification.py` | 174 | 174 | 0 | 0 |
| **Browser & Supervised Forms** | `test_form_inspection.py`, `test_form_review.py`, `test_gate6_4_acceptance.py` | 41 | 41 | 0 | 0 |
| **CLI Dispatcher & Modes** | `test_cli.py` | 167 | 167 | 0 | 0 |
| **Desktop Companion Full Suite**| `test_desktop_companion.py`, `test_avatar_system.py`, `test_background_removal.py`, `test_checkpoint_2b.py`, `test_checkpoint_2b_1.py`, `test_checkpoint_2b_1_1.py` | 93 | 93 | 0 | 0 |
| **Total Verified** | **17 Test Modules Combined** | **607** | **607** | **0** | **0** |

**Conclusion:** All 607 existing tests pass cleanly. The backend components are individually robust, but the bridge layer connecting them to the PySide6 desktop interface remains incomplete.

---

## 8. Critical Gaps & Root Causes

```mermaid
flowchart TD
    UserPrompt["User Prompt (e.g. 'What time is it?' or '/research AI')"] --> Bridge["DesktopBackendBridge._execute_text_turn"]
    Bridge --> Planner["TaskPlanner.classify_intent"]
    
    Planner -- "CONVERSATIONAL ('What time is it?')" --> IntentCheck{"intent in (INSPECTION, FILE, MULTI)?"}
    Planner -- "INFORMATION_RESEARCH ('/research')" --> IntentCheck
    Planner -- "CAREER_WORKFLOW ('/jobs')" --> IntentCheck
    
    IntentCheck -- "NO (Bypassed!)" --> LLMChat["Direct Ollama Chat (No Tools, Static System Prompt)"]
    LLMChat --> NoClock["Result: 'I do not have access to your device's current time.'"]
    
    IntentCheck -- "YES" --> Orchestrator["AgentOrchestrator.process_request"]
    Orchestrator --> ToolReg["ToolRegistry (search_provider=None, 0 Career Tools)"]
```

### Root Cause 1: Intent Gate Whitelist in Desktop Bridge
[`src/amane/desktop/backend_bridge.py`](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py#L258-L265) explicitly checks for only three intents:
```python
if intent in (TaskIntent.LOCAL_INSPECTION, TaskIntent.FILE_OPERATION, TaskIntent.MULTI_STEP_TASK):
```
`TaskIntent.INFORMATION_RESEARCH` and `TaskIntent.CAREER_WORKFLOW` are excluded.

### Root Cause 2: Missing Dynamic System Context Injection
In `backend_bridge._execute_text_turn()`, the system prompt is assembled without dynamic environment variables (local clock time, date, day of week, timezone, active Windows username). Providing the local time in the system prompt context is the standard industry pattern for conversational assistants.

### Root Cause 3: Search Provider Uninitialized in Desktop Bridge
In `backend_bridge.__init__()`, `create_default_tool_registry()` is called with no arguments. It should read `self.settings.tavily_api_key` or `self.settings.endless_search_key` and pass the initialized `SearchProvider`.

### Root Cause 4: Career & Browser Tools Absent from Agent Registry
The career workflows in `jobs_cli.py` were written as procedural CLI handlers rather than modular agent tools registered with `ToolRegistry`.

---

## 9. Prioritized Remediation Roadmap

### Priority 0 (P0): Core Everyday Reality & Dynamic Context (System Time & Environment)
- **Problem:** Amane cannot answer *"What time is it?"*, *"What is today's date?"*, or *"What timezone am I in?"*.
- **Remediation:**
  1. Add dynamic temporal header injection in `backend_bridge._execute_text_turn()`:
     ```python
     now = datetime.now()
     env_context = f"[Current Device Environment]\nLocal Time: {now.strftime('%A, %B %d, %Y %I:%M:%S %p %Z')}\n"
     ```
  2. Implement `GetSystemTimeTool` in `windows_tools.py` returning structured ISO-8601 time, local date, and timezone info.
  3. Expand `TaskPlanner.classify_intent` sys_phrases to recognize `"time"`, `"current time"`, `"what time"`, `"date"`, `"today's date"`, `"clock"`.

### Priority 1 (P1): Connect Live Web Search & Research to Desktop
- **Problem:** Desktop companion cannot perform live web searches or grounded research; `WebSearchTool` uses a dummy mock.
- **Remediation:**
  1. Update `DesktopBackendBridge.__init__` to instantiate `TavilySearchProvider` (or `EndlessSearchProvider` fallback) using `Settings`.
  2. Pass `search_provider` into `create_default_tool_registry(search_provider=active_search)`.
  3. Include `TaskIntent.INFORMATION_RESEARCH` in `backend_bridge._execute_text_turn()` intent routing.
  4. Wire `/search` and `/research` command shortcuts directly into `backend_bridge`.

### Priority 2 (P2): Missing Everyday Windows Diagnostics Tools
- **Problem:** Missing everyday hardware/OS status tools for battery, disk space, real-time CPU %, and audio device volume.
- **Remediation:**
  1. **Battery Status Tool (`get_battery_status`):** Wrap Win32 `GetSystemPowerStatus` via `ctypes.windll.kernel32`. Returns AC line status, battery %, and battery life time.
  2. **Storage Status Tool (`get_disk_info`):** Wrap `shutil.disk_usage` or Win32 `GetDiskFreeSpaceExW`. Returns total, used, free GB, and % used.
  3. **Live CPU Load Tool:** Enhance `GetSystemInfoTool` to include real-time CPU % utilization via `GetSystemTimes`.
  4. **Audio Status Tool (`get_audio_status`):** Expose existing `AudioOutput` and default audio endpoints.

### Priority 3 (P3): Career & Job Workflow Integration
- **Problem:** The 763-line career system is completely inaccessible from the desktop companion.
- **Remediation:**
  1. Create a `CareerTools` adapter wrapping `MatchingService`, `CVTailoringService`, `CVExportService`, `ApplicationPackageService`, and `VerificationService` as registered `BaseTool` instances.
  2. Update `TaskPlanner` to decompose career commands into structured plan steps.
  3. Include `TaskIntent.CAREER_WORKFLOW` in `backend_bridge._execute_text_turn()`.
  4. Display tailored CV diffs and application package cards directly in `InteractionOverlay`.

---

## 10. Audit Conclusion & Next Steps

The Amane Desktop Companion UI and voice layers are solid and reliable. The apparent "lack of capabilities" is not an architectural deficit in the backend, but simply a connectivity disconnect in `DesktopBackendBridge`:
1. The model was given no device clock context.
2. Search was instantiated with `search_provider=None`.
3. Career workflows were not wrapped as tools.
4. Intent routing prematurely filtered out research and career intents.

This concludes Checkpoint 2B.3. Implementation should proceed in disciplined, incremental checkpoints following the prioritized roadmap above upon your review and explicit approval.
