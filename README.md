# Amane v2.0

Amane is a local-first personal assistant for a desktop or terminal. It uses local Qwen 2.5 3B through Ollama, supports English and Japanese push-to-talk, and provides supervised career, research, document and system tools. This branch was validated on CachyOS with KDE Plasma Wayland. The Windows release history stays on [`master`](https://github.com/varunsai20-a11y/amane/tree/master).

## Capabilities

| Area | What you can do |
|---|---|
| Chat and voice | Chat with Qwen or use Whisper push-to-talk. Piper speaks English and VOICEVOX speaks Japanese on Linux. English subtitles and avatar lip-sync follow the playback clock. |
| Desktop companion | Open the assistant from the tray or through a configured KDE shortcut. Choose a managed VRM as the startup character. KDE arranges chat and avatar side by side. A supervised 3D renderer falls back to 2D on failure. |
| Career workflows | Search live public employer boards separately from cached listings, compare them against a local CV and prepare supervised application drafts and PDF or DOCX documents. |
| Research and tools | Use Tavily or another configured search provider, or approved MCP tools, read selected documents, inspect Python definitions and view local laptop diagnostics. |
| Characters | Import a compatible licensed VRM or use 2D artwork. The character creator can use verified local Vivi and landmark assets. |

## Installation

Install [Pixi](https://pixi.sh/) and [Ollama](https://ollama.com/) for your operating system. The application expects `qwen2.5:3b` at `http://localhost:11434` by default. Start Ollama and ensure the configured model is present. For example, `ollama pull qwen2.5:3b` acquires it subject to the [model's terms](https://ollama.com/library/qwen2.5:3b). Review asset licenses before provisioning voice or character features. [Asset setup](docs/ASSETS.md)

From the source checkout on Linux x86-64 with glibc 2.39 or newer:

```sh
pixi install --locked
pixi run start
# In a graphical desktop session:
pixi run companion
```

The terminal alone can use `pixi install --locked -e headless` and `pixi run -e headless start`. For desktop entries, KDE shortcuts, voice controls and optional Ollama login startup, follow the [CachyOS guide](docs/CACHYOS.md). Windows launchers and the Windows lock target are retained. Use the historical Windows branch for its original setup. The latest Linux release did not repeat native Windows acceptance.

## Architecture and data

See the [architecture guide](docs/ARCHITECTURE.md) and [accepted release notes](docs/RELEASE_2_0.md).

The CLI and desktop share the conversation and agent layers. Platform adapters handle desktop integration, managed storage and audio. Browser and 3D rendering are isolated from the UI. Search and [MCP](docs/L5_1_MCP.md) are opt-in. Review the destination and content before approving tools that send requests outside the machine. Amane keeps its SQLite data and configuration in the platform's local application directories. Keep credentials, CVs, recordings, model files and database backups in private storage.

File tools start with no approved directories. Set `AMANE_AGENT_FILE_ROOTS` to a semicolon-separated list of absolute paths when directory access is required. The desktop file picker can authorize a single selected file. Consequential operations go through the approval mechanism. This is not a sandbox for untrusted local programs. [Character-store threat model](docs/LINUX_CHARACTER_SECURITY.md)

## Known limitations

- KDE screen OCR and continuous hands-free wake are disabled by default. Screen OCR did not receive a frame in the tested live KDE session. Use the local document tool for English OCR of an existing image.
- KDE shortcut registration is per user and remains subject to compositor behavior. Use the tray when the shortcut is unavailable.
- The PDF exporter needs suitable installed fonts for exact Unicode coverage. It rejects glyphs or complex shaping it cannot render. Japanese output covers the glyphs in an installed compatible TrueType font.
- Optional providers require setup. If Ollama is unavailable, deterministic system and weather tools remain usable. The desktop reports the failure and reconnects on a later request.
- Career sources vary in coverage and can omit graduation, experience or salary. Unconfirmed leads are labeled separately from verified matches.

Third-party components retain their own licenses. [Third-party notices](THIRD_PARTY_NOTICES.md)
