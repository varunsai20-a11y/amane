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
- **Status:** Accepted
- **Context:** Need a fast, local, lightweight model runner compatible with consumer GPU hardware (RTX 3050 4GB). The local Ollama runtime and `qwen2.5:3b` model have been verified independently on the host machine.
- **Decision:** Select local Ollama running `qwen2.5:3b` as the planned initial model provider for Amane in Phase 2. Provider integration into the Amane application codebase remains planned and is not yet implemented.
- **Consequences:** When implemented, provider communication will be HTTP-based over `http://localhost:11434`.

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
