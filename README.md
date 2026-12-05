# Amane (天音) — Local-First Personal AI Assistant

A Windows-first, local-first personal AI assistant combining conversational intelligence, Japanese voice interaction, supervised career workflows, and autonomous task orchestration.

---

## 1. System Architecture

```
+-----------------------------------------------------------------------------------+
|                                  USER INTERFACE                                    |
|   Interactive CLI REPL (Text)  |  Push-to-Talk (/voice)  |  Hands-Free Wake-Word  |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                             AGENT ORCHESTRATOR & PLANNER                          |
|   Intent Classifier  |  Multi-Step DAG Planner  |  Category A/B/C Permissions     |
+-----------------------------------------------------------------------------------+
          |                               |                                |
          v                               v                                v
+-------------------+           +-------------------+           +-------------------+
|   WINDOWS TOOLS   |           |  CAREER WORKFLOW  |           | LOCAL INFERENCE   |
| System Info       |           | CV Vault Service  |           | Ollama (qwen2.5)  |
| Process List      |           | Job Match Engine  |           | Whisper STT (CPU) |
| App Discovery     |           | CV Tailoring      |           | VOICEVOX TTS (CPU)|
| File Search & Ops |           | Application Seal  |           | Sherpa/Reazon KWS |
+-------------------+           +-------------------+           +-------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         LOCAL STORAGE & PERSISTENCE                               |
|   SQLite WAL Mode (%LOCALAPPDATA%\Amane\amane.db)  |  Zero Raw Audio on Disk      |
+-----------------------------------------------------------------------------------+
```

---

## 2. Foundation Setup (Windows 11)

Amane uses [Pixi](https://pixi.sh) for reproducible environment and dependency management.

### Prerequisites

- **OS:** Windows 10/11 64-bit
- **Pixi:** `>= 0.40.0`
- **Git**
- **Ollama:** Running locally with default model `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
- **Audio Device:** Microphone and speakers/headphones for voice modes

### Getting Started

Install dependencies and environment:
```powershell
pixi install
```

Run test suite:
```powershell
pixi run test
# or unified pytest:
pixi run pytest -v
```

---

For Linux Mint Cinnamon, see [Mint setup and validation](docs/LINUX_MINT.md).

## 3. Usage & Interactive Commands

### Start Interactive Chat Session
Launch an interactive terminal session:
```powershell
pixi run start
# or directly via python module:
pixi run python -m amane
```

### In-Chat Commands Reference

| Command | Description |
| :--- | :--- |
| `/help` | Display available in-chat commands. |
| `/status` | Inspect Ollama connectivity and model availability. |
| `/voice` | Enter push-to-talk conversational voice loop (Whisper STT + VOICEVOX TTS). |
| `/listen [on\|off\|status\|engine]` | Manage hands-free background wake-word detection ("天音" / "あまね"). |
| `/voices` | List installed VOICEVOX Japanese speech synthesis speakers. |
| `/tasks [list\|show\|cancel]` | Inspect active/past autonomous agent plans and execution steps. |
| `/jobs <subcommand>` | Supervised career workflows (match, tailor, review, seal). |
| `/research <question>` | Search web (Tavily/Endless) and synthesize grounded answer locally. |
| `/search <query>` | Search web directly and display raw matching sources. |
| `/conversations [limit]` | List recent stored conversations with turn counts. |
| `/switch <id>` | Switch active conversation (by UUID or >=4 char prefix). |
| `/rename <title>` | Rename the active conversation. |
| `/clear` | Start a fresh conversation while preserving long-term memories. |
| `/remember <category> <text>` | Save long-term memory (`profile` or `project`). |
| `/memories [category]` | List stored long-term memories. |
| `/forget <id>` | Delete a memory entry by ID. |
| `/exit` or `/quit` | Cleanly terminate active services and exit. |

---

## 4. Subsystem Details

### A. Autonomous Agent & Windows Platform Tools (M6)
Amane includes a local agent orchestrator capable of multi-step task decomposition and native Windows management.

- **Intent Classification & DAG Planning:** Automatically parses complex instructions (e.g., *"check cpu usage and summarize system specs"*), constructing executable dependency graphs.
- **Fail-Closed Security Model:**
  - **Category A (Read-Only):** System specs, process lists, application discovery, directory listing, web search. Executed safely without prompting.
  - **Category B (Reversible Local):** Writing draft files, creating directories, launching approved applications (e.g. `notepad`, `calc`). Logged in audit trail.
  - **Category C (Consequential):** Destructive actions such as file deletion (`delete_file`). **Strictly requires interactive user confirmation.**
- **Restart Recovery:** If Amane terminates unexpectedly during execution, running tasks are detected upon restart and safely transitioned to `PAUSED` without state loss.

### B. Japanese Voice Interaction & Wake-Word Detection (M1–M5)
Amane provides full voice conversation and hands-free Japanese wake-word detection with zero GPU VRAM consumption (100% CPU-only audio stack):

- **Push-to-Talk (`/voice`):** Records speech with Silero VAD segmentation, transcribes via local Whisper STT, queries Ollama, and responds with VOICEVOX Japanese TTS.
- **Wake-Word Detection (`/listen`):** Gated background keyword verification targeting *"Amane"* (天音, あまね, アマネ) using Silero VAD and Sherpa-ONNX / ReazonSpeech INT8 Zipformer ASR.
- **Stream Handover & Hardware Exclusivity:** Monitoring safely releases Windows PortAudio microphone handles during conversational turns, preventing audio hardware contention and self-triggering during TTS playback.

### C. Supervised Career Workflow (`/jobs`)
Amane assists with job discovery, CV tailoring, form inspection, and package sealing:
- `/jobs vault show` — View structured CV profile and skills.
- `/jobs match <job_id>` — Score alignment between job description and CV.
- `/jobs tailor <job_id>` — Generate tailored, truthful resume bullet points.
- `/jobs seal <app_id>` — Verify and cryptographically seal application package.

---

## 5. Configuration Reference

Configuration can be provided via CLI flags or environment variables:

| Setting | CLI Flag | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Model Name** | `--model` / `-m` | `AMANE_MODEL` | `qwen2.5:3b` | Target language model in Ollama. |
| **Ollama Base URL** | `--url` / `-u` | `AMANE_OLLAMA_URL` | `http://localhost:11434` | Ollama service endpoint. |
| **Request Timeout** | `--timeout` / `-t` | `AMANE_TIMEOUT` | `30.0` | HTTP request timeout in seconds. |
| **Max Context Chars** | N/A | `AMANE_MAX_CONTEXT_CHARACTERS` | `16000` | Assembled context character limit. |
| **Voice STT Enabled** | N/A | `AMANE_VOICE_STT_ENABLED` | `true` | Enable speech-to-text transcription. |
| **Voice TTS Enabled** | N/A | `AMANE_VOICE_TTS_ENABLED` | `true` | Enable speech synthesis. |
| **Wake-Word Enabled** | N/A | `AMANE_VOICE_WAKE_WORD_ENABLED` | `true` | Enable wake-word monitoring. |
| **Japanese KWS** | N/A | `AMANE_VOICE_JAPANESE_WAKE_WORD_ENABLED` | `false` | Enable ReazonSpeech Japanese verifier. |
| **KWS Engine** | N/A | `AMANE_VOICE_WAKE_WORD_ENGINE` | `sherpa` | Wake-word engine (`sherpa` or `reazonspeech`). |
| **Tavily Search Key** | N/A | `AMANE_TAVILY_API_KEY` | `None` | API key for web research (optional). |

---

## 6. Privacy & Security Guarantees

Set `AMANE_AGENT_FILE_ROOTS` to a semicolon-separated list of absolute local
directories you explicitly approve for agent file tools. The list is empty by
default. Drafts require an existing parent directory and a new filename.
The text CLI can ask for one-time read or draft access to an exact file.
Desktop and voice-only requests outside the configured roots are rejected.

1. **Local-First Processing:** All conversations, agent executions, audio processing, and CV vault data remain strictly on your local machine in SQLite (`%LOCALAPPDATA%\Amane\amane.db`).
2. **Audio Privacy:** Audio buffers are processed purely in-memory. Zero raw audio recordings are written to disk.
3. **Fail-Closed Authorization:** Consequential actions (such as file modifications or external commands) are gated behind explicit user confirmation.
4. **VRAM Preservation:** Audio models run exclusively on CPU, leaving the full GPU budget available for local LLM inference.
