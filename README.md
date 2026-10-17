# Amane (天音)

A Windows-first, local-first personal AI assistant.

## Foundation Setup (Windows)

Amane uses [Pixi](https://pixi.sh) for reproducible environment and dependency management.

### Prerequisites

- Windows 10/11
- Git
- Pixi (`>= 0.40.0`)
- Local [Ollama](https://ollama.com) runtime (`qwen2.5:3b` configured by default, `llama3.2:3b` supported as alternative)

### Getting Started

Install dependencies and solve environment:
```powershell
pixi install
```

Run test suite:
```powershell
pixi run test
# or
pixi run pytest -v
```

---

## Usage

### 1. Start a New Chat Session
Launch an interactive terminal chat session with the default model (`qwen2.5:3b`):
```powershell
pixi run start
# or directly via python module:
pixi run python -m amane
```

In the chat session, you can use:
- `/help` — Display available in-chat commands.
- `/status` — Inspect Ollama connectivity and model availability.
- `/conversations [limit]` — List recent conversations with message counts.
- `/switch <id>` — Switch active conversation (by full ID or prefix >= 4 chars).
- `/rename <title>` — Rename the active conversation (alias: `/title`).
- `/clear` — Start a fresh conversation (preserves prior history & memories).
- `/remember profile <text>` — Save a user profile memory (preferences, background).
- `/remember project <text>` — Save a project memory (tech stack, rules, constraints).
- `/remember update <id> <text>` — Update an existing memory's content.
- `/memories [category]` — List stored memories (all or filtered by category).
- `/forget <id>` — Delete a memory by ID.
- `/memory-help` — Show detailed memory management help.
- `/exit` or `/quit` — Exit cleanly.

### 2. Check Ollama & Model Status
Verify local Ollama service connectivity and model availability without starting a chat session:
```powershell
pixi run start -- --status
# or short alias:
pixi run start -- -s
```

### 3. List and Resume Conversations
Amane automatically persists conversation sessions and messages locally in SQLite (`%LOCALAPPDATA%\Amane\amane.db`) with Write-Ahead Logging (WAL) mode for local storage.

- **List stored conversations:**
  ```powershell
  pixi run start -- --list
  # or
  pixi run start -- -l
  ```

- **Resume a previous conversation:**
  ```powershell
  pixi run start -- --resume <conversation-id-or-prefix>
  # or
  pixi run start -- -r <conversation-id-or-prefix>
  ```
  *(Note: In PowerShell, provide the full UUID or an unambiguous prefix of at least 4 characters, for example: `pixi run start -- -r 3fe70ca3`)*

### 4. View CLI Help
Inspect all available command-line flags and options:
```powershell
pixi run start -- --help
```

Output:
```text
options:
  -h, --help            show this help message and exit
  --list, -l            List stored conversations and exit.
  --resume CONVERSATION_ID, -r CONVERSATION_ID
                        Resume an existing conversation by ID or prefix (>= 4
                        chars).
  --status, -s          Check Ollama service connectivity and model
                        availability, then exit.
  --model MODEL_NAME, -m MODEL_NAME
                        Override the model name for this session (e.g.,
                        'llama3.2:3b').
  --url URL, -u URL     Override the Ollama service base URL (default:
                        'http://localhost:11434').
  --timeout SECONDS, -t SECONDS
                        Override the request timeout in seconds (default:
                        30.0).
  --max-memories COUNT  Override the maximum memories retrieved per request
                        (default: 5).
```

---

## Configuration

Amane supports configuration via CLI arguments and environment variables.

### Precedence
1. **CLI Flags** (highest priority)
2. **Environment Variables**
3. **Built-in Defaults** (lowest priority)

| Setting | CLI Flag | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Model Name** | `--model` / `-m` | `AMANE_MODEL` | `qwen2.5:3b` | Target language model in Ollama (e.g. `llama3.2:3b`) |
| **Ollama Base URL** | `--url` / `-u` | `AMANE_OLLAMA_URL` | `http://localhost:11434` | Endpoint for the Ollama service |
| **Request Timeout** | `--timeout` / `-t` | `AMANE_TIMEOUT` | `30.0` | HTTP request timeout in seconds (must be positive) |
| **System Prompt** | N/A | `AMANE_SYSTEM_PROMPT` | Built-in Amane persona | Centralized system prompt defining persona and guidelines |
| **Max Context Messages** | N/A | `AMANE_MAX_CONTEXT_MESSAGES` | `10` | Maximum historical conversation messages sent in context (counts messages, not tokens) |
| **Max Memory Retrieval** | `--max-memories` | `AMANE_MAX_MEMORY_RETRIEVAL` | `5` | Maximum long-term memories retrieved per request (must be positive integer) |
| **Max Context Characters** | N/A | `AMANE_MAX_CONTEXT_CHARACTERS` | `16000` | Maximum character length of assembled context (must be positive integer) |
| **Unload on Exit** | N/A | `AMANE_UNLOAD_ON_EXIT` | `false` | Request unloading of configured model on CLI session exit (boolean) |

> **Context Size Safety:** `AMANE_MAX_CONTEXT_CHARACTERS` (default: `16000`) provides a character-based safety guard rather than exact token counting. Because tokenization varies with natural language, code syntax, and formatting, this character budget reduces the risk of oversized prompts but does not guarantee that a request fits Ollama's model context window. Oversized requests that exceed the budget are rejected with an actionable error rather than silently truncated.

> **Model Residency & Unload on Exit:** `AMANE_UNLOAD_ON_EXIT` (default: `false`) is an opt-in setting. When enabled, Amane sends an unload request (`keep_alive: 0`) for its configured model during terminal session teardown. Enabling this setting can disrupt other local applications sharing the same Ollama server and model. Furthermore, unloading can make the next inference slower because the model may need to load again into memory. The feature is best enabled when freeing GPU VRAM immediately after session exit matters more than warm-start latency.

### Examples

- **Switch to an alternative installed model (`llama3.2:3b`):**
  ```powershell
  pixi run start -- --model llama3.2:3b
  ```

- **Override maximum memories retrieved per request:**
  ```powershell
  pixi run start -- --max-memories 10
  ```

- **Set environment variables in PowerShell:**
  ```powershell
  $env:AMANE_MODEL = "llama3.2:3b"
  $env:AMANE_TIMEOUT = "45.0"
  pixi run start
  ```

---

## Troubleshooting Common Issues

### 1. Ollama Service Offline
- **Error:** `[Error] Unable to reach Ollama service at 'http://localhost:11434'.`
- **Resolution:** Start the Ollama application from the Windows Start menu or run `ollama serve` in a separate PowerShell terminal. Verify with `pixi run start -- --status`.

### 2. Model Not Installed
- **Warning:** `[Warning] Configured model '<model>' is not installed in Ollama.`
- **Resolution:** Download the required model using Ollama CLI:
  ```powershell
  ollama pull qwen2.5:3b
  # or
  ollama pull llama3.2:3b
  ```

### 3. Invalid Configuration
- **Error:** `[Configuration Error] Request timeout must be a positive number, got '-5'.`
- **Resolution:** Ensure `--timeout` / `AMANE_TIMEOUT` is a valid positive float and `--url` / `AMANE_OLLAMA_URL` includes a valid `http://` or `https://` host.
