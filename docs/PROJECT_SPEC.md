# Amane (天音) — Project Specification

## 1. Overview & Vision
Amane is a Windows-first, local-first personal AI assistant engineered to run on consumer hardware (specifically targeting local execution on Windows laptops with dedicated GPUs like the NVIDIA RTX 3050 4GB).

The project is built incrementally with strict test-driven verification, separating the assistant's application logic from any specific language model.

---

## 2. Implementation Status

### Currently Implemented & Verified (Checkpoints 1–13)
- **Environment & Package Manager:** Pixi workspace (`win-64`, `conda-forge`, Python `3.11.*` manifest constraint, currently resolved to 3.11.17).
- **Core Package Layout:** `src/amane/` with `__version__ = "0.1.0"`.
- **Configuration & Settings:** Centralized, validated environment variable and CLI option parser (`config.py`).
- **Persona & System Prompt:** Built-in Amane persona system prompt with customizable overrides (`persona.py`).
- **Model Provider Abstraction:** Generic abstract base provider (`providers/base.py`) with complete local Ollama implementation (`providers/ollama.py`) supporting `/api/chat`, `/api/generate` fallback, model listing, health checks, timeouts, sanitized HTTP error extraction, and opt-in model unloading on teardown.
- **Persistence & Storage:** Native SQLite storage (`storage/db.py`, `storage/repository.py`) outside OneDrive (`%LOCALAPPDATA%\Amane\amane.db`) with foreign keys, busy timeout, verified WAL journal mode for file-backed databases (retaining in-memory journal mode for `:memory:` databases), transaction safety, and repository methods for conversations, messages, and memories.
- **Terminal Chat Interface:** Interactive REPL (`cli.py`, `__main__.py`) with history resumption, bounded context window management, and slash commands (`/help`, `/status`, `/conversations`, `/switch`, `/rename`, `/clear`, `/remember`, `/memories`, `/forget`, `/memory-help`, `/exit`, `/quit`).
- **Structured Long-Term Memory:** Explicit-only memory repository and CLI commands (`/remember profile`, `/remember project`, `/remember update`, `/forget`, `/memories`, `/memory-help`) with bounded retrieval, deterministic ordering, and prompt injection delimiter defense.
- **Session & Conversation Lifecycle:** Interactive conversation management within live REPL sessions (`/conversations`, `/switch`, `/rename`, `/clear`) with unambiguous prefix resolution (>= 4 characters) and state preservation.
- **Runtime Reliability & Error Recovery:** In-memory context preparation, atomic turn persistence (`add_turn`), transaction rollback on storage failure, Ctrl+C generation cancellation without REPL termination, memory retrieval fallback, startup storage error protection, and controlled storage error handling for `--list`.
- **Bounded Context Retrieval (Checkpoint 12A):** SQL-bounded history retrieval (`get_recent_messages` using `ORDER BY id DESC LIMIT ?`), chronological reversal, and deterministic context trimming to prevent orphaned assistant turns at the start of context.
- **Context Size Safety (Checkpoint 12B):** Configurable character-budget guard (`AMANE_MAX_CONTEXT_CHARACTERS`, default: 16,000) with two-stage preflight validation (user input alone and total assembled context) rejecting oversized requests before provider invocation without partial persistence.
- **Opt-In Model Unloading on Exit (Checkpoint 12D):** Optional model unloading (`AMANE_UNLOAD_ON_EXIT`, default: `false`) via `POST /api/generate` with `keep_alive: 0`. The unload attempt uses an asynchronous HTTPX request executed via `asyncio.run()`, with an asynchronous operation deadline clamped to at most 1.5 seconds. This is best-effort and does not guarantee an unconditional wall-clock bound for the entire teardown path.
- **Terminal Output Sanitization (Checkpoint 13-Fix 2):** Untrusted terminal text (model responses, memory content, conversation titles, error messages) sanitized at display boundary against ANSI CSI, OSC (BEL/ST), practical 2-character escapes, and control characters (`\x07`, `\x08`), preserving Unicode, Japanese text, emoji, and raw database records.
- **Provider Fallback Context (Checkpoint 13-Fix 2):** Generate-only fallback prompt formatter (`format_generate_fallback_prompt`) preserving Amane's persona and retrieved long-term memories within clear delimiter boundaries (`[System Instructions & Persona]`, `[User Message]`).
- **Model Evaluation Suite:** Automated benchmark harness (`scripts/eval_models.py`) measuring latency, token throughput, formatting compliance, and deterministic behavior across local models.
- **Testing Framework:** Complete `pytest` test suite covering config, database, repository, provider, persona, CLI workflows, error recovery, and security boundaries.
- **Session Usability & Resumption Consistency (Checkpoint 14B):** CLI `--resume` supports unambiguous conversation ID prefixes (>= 4 characters) via `resolve_conversation()`, matching in-session `/switch`. Automatic conversation title derivation from first user prompt (collapsed whitespace, truncated to ~32 chars, Unicode-safe, transaction-atomic with turn persistence). Command alias `/title` for `/rename`.
- **Visible Generation Feedback & Cancellation Clarity (Checkpoint 14C-B):** Interactive TTY generation indicator (`ActivityIndicator`) displaying an indeterminate "Amane is thinking..." spinner during synchronous provider calls. Features ~150 ms debounce window to avoid visual flicker on fast responses, TTY-only activation (silent on pipes/redirects), terminal encoding fallback (Braille frames on UTF-8, ASCII fallback frames on legacy Windows consoles), and deterministic worker thread cleanup (`join()` with internal write lock) ensuring complete worker termination and spinner erase before any response, error, or `[Generation cancelled by user]` notice is output. Interrupted or failed generation strictly avoids calling `repository.add_turn()`.
- **Explicit Web Research Engine & REPL Integration (Checkpoint 15, 17, 19B):** Web research capability using Tavily Search API as the primary provider (`POST https://api.tavily.com/search`, basic search depth, 1,000 monthly free credits) with Endless Search API as a secondary fallback, combined with local Ollama answer synthesis. Integrates `/research <question>` and `/search <query>` commands into the interactive REPL. Features explicit network disclosure prior to external requests, strict boundary isolation keeping ordinary chat 100% local, prompt framing marking search snippets as untrusted reference data with escaped tags, deterministic bracketed source footers (`Sources:`), robust HTTP error and rate-limit handling with credential redaction, and complete omission of research turns from SQLite history and long-term memory.

### Implemented Behavior with Known Limitations
1. **Context Character Budget vs. Exact Tokens:** `AMANE_MAX_CONTEXT_CHARACTERS` provides a character-based safety guard rather than exact token counting. It reduces oversized prompt risks without external tokenizer dependencies, but does not guarantee an exact fit to model context limits.
2. **Generate-Only Provider Multi-Turn History:** The generate-only provider fallback injects persona instructions and memory context into a single structured prompt, but cannot pass multi-turn conversation history without a synthetic transcript mechanism.
3. **Prompt Delimiters vs. Prompt Injection:** Long-term memories and search results are encapsulated in boundary tags and marked as untrusted reference data, but prompt-level framing cannot guarantee complete immunity against prompt injection.
4. **Terminal Sanitization Scope:** Terminal output sanitization mitigates standard ANSI CSI, OSC, 2-character escape codes, and control characters, but is a practical terminal-boundary defense rather than a guarantee against every proprietary emulator quirk.
5. **Model Unload Guarantees:** Model unloading on exit is opt-in and best-effort; the operation deadline is clamped to at most 1.5 seconds and suppresses errors so normal teardown is not blocked by unreachable, slow, or failing Ollama requests. However, this does not guarantee an unconditional wall-clock bound for the entire teardown path. Unloading also affects other local clients sharing the model and incurs cold-start reload latency on subsequent sessions.
6. **Generation Cancellation Scope:** Pressing Ctrl+C during model generation halts the client-side REPL waiting loop, terminates the visual indicator, leaves the conversation database unmutated (no partial turn saved), and displays `[Generation cancelled by user]`. However, because generation requests use standard synchronous HTTP calls without an out-of-band Ollama cancellation signal or socket abort protocol, interrupting client-side execution does not guarantee that Ollama immediately terminates server-side token generation or GPU compute.
7. **Search Snippets and Citation Verification:** Web research relies on search snippets returned by the Tavily Search API (or Endless Search fallback); full web page content is not crawled, scraped, or parsed. Citations (e.g. `[1]`) are produced by the local language model from provided snippets and do not represent independent fact-checking or verified truth. Research findings are not persisted to SQLite conversation history or long-term memories.

### Planned Functionality (Future Work)
- **Phase 3 Extension (RAG & Documents):**
  - Local document ingestion, chunking, and contextual retrieval.
- **Phase 4 (Controlled Tools):**
  - Read-only file inspection and code analysis with strict permissions and human-in-the-loop confirmation.
- **Phase 5 (Productivity & Freelancing):**
  - Workflow helpers for project tracking, drafting, and data tasks.
- **Phase 6 (Voice & Desktop Integration):**
  - Optional STT/TTS and desktop automation.
- **Parallel Track (Model Lab):**
  - Local experimentation and fine-tuning separate from main assistant logic.

*Note: The following capabilities are explicitly NOT implemented in the current release: automatic memory extraction, embedding-based semantic retrieval, vector database storage, autonomous tool execution, and structured multi-turn history for generate-only providers.*

---

## 3. Core Architecture Principles

1. **Provider Independence:**
   The assistant's conversation engine, memory, storage, and tools do not bind directly to any single model vendor or format. Models can be swapped without rewriting conversation logic.
2. **Local-First & Data Sovereignty:**
   Primary execution runs locally on the user's workstation. Data remains on-device by default.
3. **Storage Outside OneDrive:**
   Persistent SQLite storage is designed to reside in `%LOCALAPPDATA%\Amane\amane.db` to prevent database file locks, syncing delays, and race conditions caused by OneDrive.
4. **Minimal Dependencies:**
   Only declare necessary libraries. Avoid bloated microservice frameworks, vector databases, or complex agent orchestrators until explicitly required.

---

## 4. Security Boundaries

- **Shell Execution:** Never execute shell commands generated by an LLM without explicit user review and approval. No arbitrary subshell execution.
- **File System Access:** Strictly bounded to designated, user-approved directories. No uncontrolled filesystem writes or deletions.
- **Privacy & Logging:** Never log private user prompts, full responses, or sensitive secrets in plaintext log files.
- **Human-in-the-Loop:** Consequential operations (system changes, deletions, network calls) require explicit interactive confirmation.
