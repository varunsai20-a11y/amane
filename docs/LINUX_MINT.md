# Linux Mint 22.3 Cinnamon bring-up

The branch adds Linux x86-64 packages and platform implementations. Validate the desktop, audio devices, keyring, and browser on a Mint Cinnamon login before declaring parity. Windows continues to open its existing DPAPI-protected data.

## Setup

- Install Pixi and native Ollama. With Ollama running locally, provision the model with `ollama pull qwen2.5:3b`.
- For the terminal without voice and desktop dependencies, run `pixi install --locked -e headless` and `AMANE_VOICE_ENABLED=false pixi run -e headless start`.
- For the companion, run `pixi install --locked`. Use `pixi run start --download-stt-model` to provision Whisper. The Linux lock targets glibc 2.39.
- Extract the [VOICEVOX Linux x64 CPU runtime](https://github.com/VOICEVOX/onnxruntime-builder/releases/tag/voicevox_onnxruntime-1.23.2) into the `onnxruntime` subdirectory of `${XDG_DATA_HOME:-$HOME/.local/share}/amane/voicevox`. Put the Open JTalk dictionary and licensed VVM files in the same VOICEVOX data directory. `AMANE_VOICE_TTS_DIR` overrides that directory.
- Create `${XDG_DATA_HOME:-$HOME/.local/share}/amane/piper`, then run `pixi run python -m piper_tts.download_voices --download-dir "${XDG_DATA_HOME:-$HOME/.local/share}/amane/piper" en_US-lessac-medium`. `AMANE_PIPER_MODEL` selects an alternative model.
- Run `pixi run companion`. Run `pixi run python scripts/install_linux_desktop.py` to install the application menu entry. Add `--autostart` for a login entry. In Cinnamon Keyboard settings, bind a shortcut to `pixi run --manifest-path /absolute/path/to/amane/pyproject.toml companion --activate`.
- For supervised forms, provision Chromium with `pixi run -e headless playwright install --with-deps chromium` and run in a graphical session. The Linux adapter enables Chromium's sandbox and uses a disposable user profile.
- The vault requires an unlocked default Secret Service collection. Mint creates a fresh vault. Windows data transfer is out of scope. A previously initialized vault with a missing key fails closed.

## Harness comparison

The development fixture runner uses synthetic records. In an isolated Python environment install `pydantic-ai-slim[openai]==2.79.0` and `mcp==2.3.0`. In a dedicated npm prefix install `@earendil-works/pi-coding-agent@1.8.0`. Run both against one local Ollama instance:

```sh
python scripts/compare_harnesses.py --pi-cli /path/to/pi-coding-agent/dist/bundle/cli.js --repeat 3
```

The script prints individual outcomes and median and p95 time to first text. Cutover also requires native-platform speech latency, interruption, and sensitive workflow checks. The existing runtime remains active while those gates are pending.

The Windows Qwen pilot used a local Vulkan Ollama session and ran each of the seven scenarios three times. The latency includes Pi process startup on the first turn of each scenario. This run measured text only.

| Candidate | Passed | Median first text | p95 first text |
| --- | ---: | ---: | ---: |
| Pi 1.8.0 | 18/21 | 2.28 s | 2.68 s |
| Pydantic AI 2.79.0 | 19/21 | 0.36 s | 0.51 s |

Pydantic AI is the candidate to validate first on Mint. It passed one of three restart trials, while Pi passed none. Neither is ready for cutover. The results cover synthetic tools and do not establish production action safety or native Mint behavior.
