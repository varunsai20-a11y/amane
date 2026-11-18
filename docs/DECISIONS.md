# Amane (天音) — Architectural Decision Records (ADR)

## ADR-001: Windows-First Platform Target
- **Status:** Accepted
- **Context:** The developer environment and runtime host is Windows 11 with PowerShell.
- **Decision:** Build and verify all paths, process executions, and storage locations directly for Windows native execution. Avoid requiring WSL2 or Docker for core functionality.
- **Consequences:** Native Windows process semantics and file paths must be respected across all modules.

---

## ADR-002: Python 3.11 Runtime
- **Status:** Accepted
- **Context:** Python 3.11 provides performance improvements and stable ecosystem compatibility with modern ML tooling.
- **Decision:** Pin Python `3.11.*` as the project manifest constraint (currently resolved to 3.11.17 in the local Pixi environment).
- **Consequences:** All code uses Python 3.11 type hinting and features.

---

## ADR-003: Pixi as Single Environment & Dependency Manager
- **Status:** Accepted
- **Context:** Reproducibility across native Windows environments without external virtualenv churn or complex dual-manager setups.
- **Decision:** Use Pixi (`pixi.lock`, `pyproject.toml`) targeting the `conda-forge` channel and `win-64` platform.
- **Consequences:** Dependency updates, environment installation, and test execution are handled exclusively via `pixi`. No standalone `venv` directories are created.

---

## ADR-004: Local Ollama as Initial Model Provider
- **Status:** Accepted (Implemented in Checkpoint 5)
- **Context:** Need a fast, local, lightweight model runner compatible with consumer GPU hardware (RTX 3050 4GB). The local Ollama runtime and `qwen2.5:3b` model have been verified independently on the host machine.
- **Decision:** Select local Ollama running `qwen2.5:3b` as the initial model provider for Amane in Phase 2.
- **Consequences:** Provider communication is HTTP-based over `http://localhost:11434` with `/api/chat` and `/api/generate` fallback implemented in `amane.providers.ollama`.

---

## ADR-005: Model Provider Abstraction
- **Status:** Accepted
- **Context:** The assistant must remain independent of any single model runtime, allowing the future integration of custom models, fine-tuned weights, or alternative providers.
- **Decision:** Core orchestration interacts strictly with an abstract provider interface (`LLMProvider`), decoupling prompt/response handling from Ollama-specific schemas.
- **Consequences:** Swapping the underlying model or API will not require changes to conversation logic, memory, or CLI interfaces.

---

## ADR-006: SQLite Database Storage Outside OneDrive
- **Status:** Accepted
- **Context:** The project source tree is located inside a OneDrive-synced folder (`OneDrive\Documents\personals\amane`). SQLite database files (`*.db`) in synced folders suffer from file-locking conflicts and sync churn during active write transactions.
- **Decision:** Default SQLite storage to `%LOCALAPPDATA%\Amane\amane.db` rather than within the repository tree.
- **Consequences:** Database operations remain stable, fast, and free from cloud sync interference.

---

## ADR-007: Incremental Development and Verification
- **Status:** Accepted
- **Context:** Prevent speculative, unverified code and maintain complete visibility into actual system behavior.
- **Decision:** Work strictly in discrete, small tasks. Each task requires clear acceptance criteria, verified command execution, and human approval before advancing.
- **Consequences:** No speculative infrastructure is built; documentation reflects only verified facts.

---

## ADR-008: Strict Security Boundaries & Human-in-the-Loop
- **Status:** Accepted
- **Context:** AI assistants with tool access present security risks if given autonomous control over shell or filesystem operations.
- **Decision:** Enforce the following architectural requirements for future tool and assistant capabilities (these are design mandates for future implementation, not controls currently active in the minimal package skeleton):
  - Prohibit autonomous execution of LLM-generated shell commands.
  - Require explicit user confirmation for consequential actions.
  - Enforce bounded, read-only file access initially when tools are introduced.
  - Prohibit logging raw user secrets or private prompts.
- **Consequences:** The assistant will be engineered to operate safely as an augmented companion rather than an unsupervised autonomous agent.

---

## ADR-009: Structured Long-Term Memory
- **Status:** Accepted
- **Context:** An AI assistant benefits from remembering key user preferences and project constraints across independent sessions, but autonomous memory extraction risks prompt injection, noise accumulation, privacy leaks, and database bloat.
- **Decision:** Implement explicit-only long-term memory in SQLite:
  - Support exactly two categories: `profile` (user background, preferences) and `project` (repository constraints, rules).
  - Explicit-only writes via CLI commands (`/remember profile <text>`, `/remember project <text>`, `/remember update <id> <text>`, `/forget <id>`); ordinary chat messages never trigger automatic memory creation.
  - Bounded, deterministic retrieval (default: up to 5 most recently updated memories) injected strictly as untrusted reference context alongside the persona system prompt.
  - Retrieved memories are never written to the `messages` table and cannot override system instructions.
- **Consequences:** Memory is predictable, fully user-controlled, inspectable, and secure against uncontrolled drift or injection.

---

## ADR-010: Conversation Lifecycle & Session Management
- **Status:** Accepted (Implemented in Checkpoint 9)
- **Context:** Users require the ability to list past conversations, switch active context during a live REPL session, rename conversation topics for readability, and clear/reset context for fresh work without losing stored history or long-term memories.
- **Decision:** Implement in-session conversation lifecycle commands in the REPL:
  - `/conversations [limit]`: Paginated/bounded listing of recent sessions with message counts and active session indicator.
  - `/switch <id>`: Switch active conversation session by exact UUID or unambiguous prefix (>= 4 characters), restoring prior context up to `max_context_messages`.
  - `/rename <title>`: Atomically update conversation title in SQLite, rejecting empty or whitespace-only titles.
  - `/clear`: Create a fresh conversation session without deleting the old conversation or its messages, keeping long-term memories intact.
- **Consequences:** Users can manage multi-task workflows locally across sessions without restarting the CLI process. Prior conversations and long-term memories remain fully persistent and isolated.

---

## ADR-011: Runtime Reliability, Atomic Turn Persistence & Error Recovery
- **Status:** Accepted (Implemented in Checkpoint 10)
- **Context:** In interactive local assistant sessions, provider failures, network timeouts, user interrupts (Ctrl+C), or SQLite errors must not corrupt persistent history, leave dangling user turns, create duplicate messages upon retry, or crash the REPL with raw Python tracebacks.
- **Decision:**
  - **Atomic Turn Persistence (Option A):** Assemble generation context in memory without persisting the current user prompt to SQLite first. Only after generation completes successfully, persist the user message and assistant reply turn atomically in a single SQLite transaction via `ConversationRepository.add_turn()`. If generation fails or is cancelled, persist neither message. If storage fails, roll back the transaction and display a clear error.
  - **In-Flight Generation Cancellation (Option A):** Catch `KeyboardInterrupt` during model generation, output `[Generation cancelled by user]`, and return cleanly to the `You: ` prompt without exiting the REPL or committing dangling state. Ctrl+C or EOF at the input prompt cleanly prints `Goodbye!` and exits.
  - **Graceful Memory Retrieval Fallback:** If SQLite retrieval of long-term memories fails during a turn, display a warning and proceed with ordinary chat using the base system prompt rather than aborting the user's turn.
  - **Sanitized HTTP Error Detail Extraction:** Parse concise error descriptions from Ollama HTTP 4xx/5xx responses (e.g., missing model notifications), collapsing whitespace and capping length to 200 characters while ignoring raw HTML payloads and preventing credential or prompt leakage.
  - **Startup Storage Protection:** Wrap initial session creation and resumption in storage error handlers that report clean error messages and exit gracefully with code 1.
- **Consequences:** The CLI REPL is resilient against transient provider dropouts, long generation stalls, and database locks, maintaining consistent, pristine conversation history in SQLite across all failure modes.

---

## ADR-012: Bounded Context Query & History Truncation
- **Status:** Accepted (Implemented in Checkpoint 12A)
- **Context:** Slicing conversation history in Python memory after retrieving all historical records from SQLite leads to unbounded memory consumption and unnecessary database I/O as conversations grow. Furthermore, naive slicing by message count can split a conversational turn, causing the prompt context to begin on an orphaned assistant message, which degrades LLM coherence.
- **Decision:**
  - Implement bounded context retrieval in SQL directly via `ConversationRepository.get_recent_messages(conversation_id, limit)`. The query executes `SELECT ... ORDER BY id DESC LIMIT ?` directly on the indexed message table and reverses the results in memory to restore chronological order.
  - In `run_repl()`, apply a deterministic context truncation rule: after taking the last `max_context_messages` (default: 10), if the leading message is an assistant response, trim leading assistant messages so the context window always opens on a user message, preserving turn coherence.
- **Consequences:** Slicing is bounded directly in SQL (`LIMIT ?`) rather than retrieving the entire history into application memory. In-memory message mapping and context payload construction scale with `max_context_messages` rather than total conversation length, and context payloads start consistently on a user prompt.

---

## ADR-013: Context Character-Budget Safety Guard
- **Status:** Accepted (Implemented in Checkpoint 12B)
- **Context:** Passing excessively long prompts or accumulated conversational context to local LLMs on resource-constrained hardware (e.g., 4GB VRAM laptops) causes out-of-memory errors, extreme generation latency, or driver crashes. Token counting across arbitrary models requires vendor-specific tokenizers, introducing heavy external dependencies.
- **Decision:**
  - Introduce a configurable character-budget safety guard: `AMANE_MAX_CONTEXT_CHARACTERS` (default: 16,000 characters).
  - Implement `count_context_characters(effective_system, messages)` using Python's deterministic string length (`len(str)`), summing the effective system prompt (including persona and injected memories) and all message contents in the context payload.
  - Enforce a two-stage preflight check in `run_repl()`:
    1. Early check on the raw user message alone (`len(prompt) > max_context_characters`).
    2. Full check on the total assembled context (`total_context_chars > max_context_characters`).
  - If rejected, display an actionable error message (`[Error] Assembled context exceeds character budget...`) without calling the LLM provider and without persisting a partial turn to SQLite.
- **Consequences:** Provides a lightweight, zero-dependency safety guard that prevents oversized prompts from crashing local models. It is an approximation rather than an exact token measurement, but reliably prevents context bloat.

---

## ADR-014: Opt-In Ollama Model Unloading on Exit
- **Status:** Accepted (Implemented in Checkpoints 12D, 12D-Fix, 12D-Fix 2)
- **Context:** When running local models with Ollama, models remain resident in GPU VRAM until an idle timeout expires (default: 5 minutes). On laptops with limited VRAM (e.g. 4GB), users may want GPU memory freed immediately upon exiting Amane so other GPU-intensive tasks can run. However, unloading shared models by default disrupts other local Ollama clients and incurs cold-start reload latency on subsequent sessions. Furthermore, network requests on CLI teardown must never hang indefinitely or block terminal exit.
- **Decision:**
  - Introduce an opt-in configuration setting: `AMANE_UNLOAD_ON_EXIT` (boolean, default: `false`).
  - Implement `OllamaProvider.unload_model()` sending `POST /api/generate` with `keep_alive: 0` to Ollama.
  - Implement an asynchronous HTTP request using HTTPX (`httpx.AsyncClient`) executed synchronously via `asyncio.run()`, with an asynchronous operation deadline clamped to at most 1.5 seconds (`asyncio.timeout(remaining)`).
  - Unload is attempted ONLY during normal interactive CLI teardown (`/exit`, `/quit`, EOF, Ctrl+C at input prompt) and ONLY when `AMANE_UNLOAD_ON_EXIT=true`.
  - Never trigger unload if generation is interrupted by user Ctrl+C.
  - Unload failures (connection refused, timeout, HTTP error) are caught and suppressed during teardown to guarantee that CLI exit is never blocked and underlying errors are not masked.
- **Consequences:** Users who need immediate VRAM reclamation can opt in while preserving warm-start latency and multi-client friendliness for default users. The unload attempt is best-effort and does not guarantee an unconditional wall-clock bound for the entire teardown path; in-flight socket operations are cancelled if the operation deadline expires and errors are suppressed so that teardown is not blocked by unreachable or unresponsive Ollama endpoints.

---

## ADR-015: Storage WAL Mode, Display Sanitization & Provider Fallback Context
- **Status:** Accepted (Implemented in Checkpoint 13)
- **Context:** The Checkpoint 13 audit identified three operational and defense-in-depth issues:
  1. File-backed SQLite databases defaulted to rollback journal mode despite specifications recommending Write-Ahead Logging (WAL), and `--list` failed with raw tracebacks on storage errors.
  2. Untrusted text (model output, memories, conversation titles, error messages) was output directly to terminal emulators without filtering ANSI control sequences, allowing potential terminal state manipulation or title hijacking.
  3. The fallback path for generate-only LLM providers omitted Amane's persona and memory context, passing only the raw user prompt.
- **Decision:**
  - **Storage:** Configure `PRAGMA journal_mode = WAL;` for file-backed SQLite connections in `connect_db()`, verifying the pragma returns `"wal"` and raising `StorageOperationalError` if WAL configuration fails. Keep `:memory:` databases on in-memory journaling. Handle `StorageError` in `list_conversations_cmd()` with a formatted error and exit code 1.
  - **Terminal Output Sanitization:** Introduce `sanitize_terminal_text()` using a deterministic regex (`ANSI_ESCAPE_RE`) to strip CSI sequences, OSC sequences (terminated by BEL or ST), practical 2-character escape codes (`\x1b[=><~78cDEHM]`), stray escapes, and control characters (`\x07`, `\x08`) at the display boundary. Underlying database strings (messages, memories, titles) remain unstripped and unaltered.
  - **Generate-Only Provider Fallback:** Introduce `format_generate_fallback_prompt()` to encapsulate `effective_system` (persona instructions + retrieved memories) and user prompts within clear, unambiguous markdown/bracket boundaries (`[System Instructions & Persona]`, `[User Message]`). Chat providers continue receiving `effective_system` separately.
- **Consequences:** File-backed SQLite connections operate in WAL mode, allowing readers to proceed concurrently without blocking on active writes, improving local read concurrency. Terminal output is sanitized at the display boundary against common control escapes without altering stored records. Generate-only providers receive persona and memory context in a structured format while database persistence remains pristine.

---

## ADR-016: Prefix-Based Resumption, Automatic Conversation Titling & `/title` Alias
- **Status:** Accepted (Implemented in Checkpoint 14B)
- **Context:** Daily use audits revealed three session ergonomics and consistency issues:
  1. CLI `--resume` required a full 36-character UUID even though short 8-character ID prefixes were displayed in `--list` / `/conversations` and the live REPL `/switch` command supported 4+ character prefixes.
  2. Stored conversations defaulted to `(Untitled)` indefinitely unless the user manually executed `/rename`, cluttering conversation history listings.
  3. Users commonly typed `/title <new_title>` instead of `/rename <new_title>`.
- **Decision:**
  - **Prefix-Based Resumption:** Update `run_repl()` startup to resolve `conversation_id` using `ConversationRepository.resolve_conversation(clean_id)`, supporting full UUIDs and unambiguous prefixes (>= 4 characters) while rejecting nonexistent and ambiguous identifiers with clean errors.
  - **Automatic Conversation Titling:** Derive a default conversation title on the first persisted turn (`add_turn()`) if the conversation is untitled or has an empty title. The helper `derive_default_title()` collapses repeated whitespace, trims leading/trailing whitespace, and truncates to approximately 32 characters while preserving Unicode (including Japanese characters and emoji). The title update executes within the same atomic SQLite transaction as the turn persistence; existing non-empty titles are never overwritten, and failed turn transactions roll back any title changes.
  - **`/title` Alias:** Route `/title <text>` through `handle_rename_command()` with identical validation, persistence, and output formatting.
- **Consequences:** Restoring previous conversations from the command line is ergonomic and consistent with in-session switching. Stored conversations gain meaningful, human-readable titles automatically without extra user effort or separate uncommitted writes.

---

## ADR-017: Visible Generation Feedback & Interruption Safety
- **Status:** Accepted (Implemented in Checkpoint 14C-B)
- **Context:** Synchronous provider calls block the terminal during model generation. On local models (e.g., 7B or 8B parameter models running on consumer hardware), generation can take several seconds to minutes depending on prompt length and hardware load. Without visible feedback, the terminal appeared frozen. When users pressed Ctrl+C to cancel generation, the lack of cancellation clarity or potential race conditions between background terminal updates and foreground output could lead to garbled terminal state or partial history mutations.
- **Decision:**
  - Introduce an `ActivityIndicator` context manager in `src/amane/cli.py` around the synchronous `provider.chat()` invocation in `run_repl()`.
  - Activate the visual indicator only when the output stream is an interactive TTY (`stream.isatty()`). For non-TTY streams (e.g. redirected output, pipes, automated scripts), the indicator acts as a no-op context manager.
  - Apply an approximately 150 ms debounce delay so sub-150ms responses do not trigger unnecessary terminal output or visual flicker.
  - Dynamically select spinner frames based on stream encoding: Unicode Braille spinner characters (`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`) when supported, falling back to ASCII frames (`|`, `/`, `-`, `\`) if the stream encoding cannot encode Braille (e.g., legacy Windows cp1252/cp437 consoles).
  - Ensure strictly deterministic worker thread teardown: on context manager exit (whether via normal return, exception, or `KeyboardInterrupt`), signal the stop event, wait unconditionally for the worker thread to terminate (`self._thread.join()`), and clear the indicator line with `\r\x1b[2K` under an internal write lock before yielding control back to the main thread. This guarantees that the worker has stopped completely and cannot write or race with foreground output.
  - Preserve the invariant that failed or interrupted generations never persist turns to `ConversationRepository`.
  - Print a clean `[Generation cancelled by user]` notification when `KeyboardInterrupt` occurs.
- **Consequences:** Users receive clear, non-intrusive feedback that Amane is processing their prompt without garbling piped output or terminal history. Teardown is deterministically sequenced so background threads never race with main-thread output. Note that client-side cancellation aborts client waiting and prevents database persistence, but does not guarantee that Ollama ceases server-side generation.

---

## ADR-018: Explicit Web Research REPL Integration, Network Disclosure & Safe Synthesis Boundaries
- **Status:** Accepted (Implemented in Checkpoint 15E)
- **Context:** Amane needs up-to-date web research capability while strictly preserving its local-first, privacy-respecting core. Normal chat sessions must never access the internet without explicit user intent. When search is explicitly requested, queries travel across the network to external APIs (Brave Search), and retrieved web content represents untrusted external data that must be framed safely, isolated from persistent storage, and synthesized using the local Ollama model.
- **Decision:**
  - **Explicit Slash Commands Only:** Expose web research exclusively via `/research <question>` and search-only inspection via `/search <query>`. Ordinary chat turns, even those containing words like "search" or "research", remain 100% local and never initiate network connections.
  - **Pre-Request Network Disclosure:** Display an explicit notice (`[Web Research] Query will be sent to external Brave Search API; retrieved web snippets will be passed to the local Ollama model.`) prior to making any external request.
  - **Isolated Lifecycle & Credential Safety:** Use canonical `AMANE_BRAVE_API_KEY` for API authentication. Missing API keys produce actionable guidance without network attempts. The underlying HTTP client is initialized lazily, shared safely with the existing LLM provider, and closed reliably during REPL teardown in a `finally:` block.
  - **Untrusted External Data Framing:** Search snippets are encapsulated in explicit boundaries (`[Web Research Sources (Untrusted Reference Data)]`) and escaped against tag injection before being passed to Ollama.
  - **Deterministic Citations & Display Sanitization:** Grounded answers synthesize bracketed citations (`[1]`, `[2]`), accompanied by a deterministic `Sources:` footer. Terminal output is sanitized with `sanitize_terminal_text()`.
  - **Zero Persistent Storage:** Web research interactions and findings are strictly omitted from SQLite conversation turn history (`add_turn()`) and long-term memory (`create_memory()`).
- **Consequences:** Users can explicitly retrieve live web information and synthesized answers without sacrificing privacy or risking unintended network access in normal chat. Web content cannot poison long-term memory or mutate conversation history. Citations are produced by the local model and are bounded to retrieved snippets without full-page crawling.

---

## ADR-019: Migration to Endless Search API for Privacy-Preserving Web Research
- **Status:** Accepted (Implemented in Checkpoint 17)
- **Context:** Checkpoint 15 introduced web research and search capabilities via Brave Search API. To further align with Amane's privacy-first, local-first core principles and eliminate proprietary profiling, ad-weighted results, and subscription barriers, the search provider backend is transitioned to Endless Search (`https://search.endless.sbs/docs`). Endless Search is an open, privacy-first metasearch engine powered by SearXNG that offers structured JSON results across multiple search engines without query tracking, advertising profiling, or behavioral logging. It also provides a generous free tier of 200 requests per day for developers and AI agents.
- **Decision:**
  - **Provider Architecture:** Replace `BraveSearchProvider` with `EndlessSearchProvider` implementing the existing `SearchProvider` protocol. The provider targets `https://search.endless.sbs/api/v1/search` with query parameters (`q`, `type=web`) and `X-API-Key` header authentication.
  - **Configuration & Environment:** Replace `AMANE_BRAVE_API_KEY` with `AMANE_ENDLESS_SEARCH_KEY` (resolved in `Settings.endless_search_key`, redacted in string/repr outputs). Retain `AMANE_SEARCH_TIMEOUT` and `AMANE_MAX_SEARCH_RESULTS`.
  - **Data Normalization & Resilience:** Parse SearXNG structured responses mapping `content` (with fallbacks to `snippet` / `description`) into `SearchResult.description`, `publishedDate` into `SearchResult.published_date`, and engine metadata into `SearchResult.extra`. Apply URL scheme validation (`http`/`https`), canonical deduplication, and result count bounds.
  - **CLI Disclosure & Teardown:** Update terminal disclosures to reference Endless Search (`[Web Research] Query will be sent to external Endless Search API...` and `[Web Search] Query will be sent to external Endless Search API.`). Maintain strict resource cleanup (`active_search_provider.close()`) on exit and complete omission of research turns from SQLite persistence.
- **Consequences:** Amane retains its complete research and citation synthesis architecture while utilizing a privacy-respecting, metasearch aggregator. Normal chat sessions remain strictly local. The migration requires users to configure `AMANE_ENDLESS_SEARCH_KEY` instead of `AMANE_BRAVE_API_KEY`.

---

## ADR-020: Adoption of Tavily Search API as Primary Provider with Endless Fallback
- **Status:** Accepted (Implemented in Checkpoint 19B)
- **Context:** Following connection unreliability and availability issues with hosted community SearXNG endpoints (Endless Search) on Windows, and having confirmed that containerized SearXNG is unavailable without WSL2/Hyper-V, Amane required a reliable, no-card, native REST web search provider designed specifically for AI agent retrieval. Tavily Search API provides an official REST endpoint (`POST https://api.tavily.com/search`) optimized for LLM answer synthesis, structured search snippets, a generous free tier of 1,000 monthly credits without requiring a payment card, deterministic rate limit codes (`429`, `432`, `433`), and standard Bearer token authentication.
- **Decision:**
  - **Tavily Provider Implementation:** Implement `TavilySearchProvider` in `src/amane/research/tavily.py` conforming to the `SearchProvider` protocol. Use standard `httpx.Client` without adding external SDKs.
  - **Request Contract:** Execute `POST https://api.tavily.com/search` with header `Authorization: Bearer <API_KEY>` and JSON payload specifying `query`, `search_depth="basic"`, `topic="general"`, `max_results=min(count, 20)`, `include_answer=False`, `include_raw_content=False`, and `include_usage=True`.
  - **Provider Hierarchy & Fallback:** Configure `TavilySearchProvider` as the primary search provider when `AMANE_TAVILY_API_KEY` is present. Maintain `EndlessSearchProvider` as a supported secondary fallback when `AMANE_ENDLESS_SEARCH_KEY` is configured and Tavily is absent. If neither key is configured, provide clear actionable terminal guidance pointing to both environment variables.
  - **Disclosure & Error Translation:** Dynamically update network disclosures in `/research` and `/search` to explicitly display the active provider name (`Tavily` or `Endless`). Map HTTP `401`/`403` to `SearchAuthenticationError`, `429`/`432`/`433` to `SearchRateLimitError`, and `5xx` to `SearchError`. Classify connection exceptions into DNS resolution failures, connection refused, or TLS handshake errors.
  - **Persistence & Privacy Invariants:** Research queries and search snippets are strictly excluded from SQLite database persistence and long-term memory. Search snippets remain untrusted reference data within XML delimiter tags. Secret tokens are strictly redacted from `repr`, `str`, and exception messages.
- **Consequences:** Amane gains reliable, production-grade search capabilities for local Ollama research on Windows without requiring Docker, WSL2, or a payment card. Users can configure `AMANE_TAVILY_API_KEY` for 1,000 free monthly queries, or retain `AMANE_ENDLESS_SEARCH_KEY` as a secondary fallback.
