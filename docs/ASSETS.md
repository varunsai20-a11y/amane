# Optional model and character assets

Install models and artwork separately. Use a dedicated private asset directory and verify the expected checksum before copying. The application has its own checksum checks for managed assets. Keep a model's notices and attribution with it.

| Feature | Upstream source and terms |
|---|---|
| Local chat | [Ollama qwen2.5:3b](https://ollama.com/library/qwen2.5:3b), Qwen Research License |
| Speech recognition | [Whisper multilingual base](https://huggingface.co/ggerganov/whisper.cpp/tree/5359861c739e955e79d9a303bcbc70fb988958b1), MIT |
| Linux English synthesis | [Piper LJ Speech medium](https://huggingface.co/rhasspy/piper-voices/tree/6f75de497640247e030d7607ac2a5fe335b6f8e9/en/en_US/ljspeech/medium), follow the [model card and dataset terms](https://huggingface.co/rhasspy/piper-voices/blob/6f75de497640247e030d7607ac2a5fe335b6f8e9/en/en_US/ljspeech/medium/MODEL_CARD) |
| Japanese synthesis | [VOICEVOX VVM 0.17.0](https://github.com/VOICEVOX/voicevox_vvm/tree/0.17.0), [Meimei Himari voice terms](https://www.meimeihimari.com/terms-of-use) and [versioned CPU runtime](https://github.com/VOICEVOX/onnxruntime-builder/releases/tag/voicevox_onnxruntime-1.23.2). Preserve VOICEVOX:冥鳴ひまり attribution and the Open JTalk dictionary and runtime notices. |
| Seed-san | [VRM specification sample](https://github.com/vrm-c/vrm-specification/tree/94e82dd346fa6cf0337c4421728640e5252dd38e/samples/Seed-san), VRM Public License 1.0 and model terms. [Import and checksum](VRM_RUNTIME.md) |
| Vivi creator | [VRoid Project original model](https://hub.vroid.com/en/characters/945152946522067123/models/1622417912888236740), subject to creator and embedded model terms. |
| Portrait landmarks | [Pinned HRNet weights](https://huggingface.co/hysts/anime-face-detector-hrnetv2/tree/9b3435248b26aeb82e2a8578fe9d86d5d57158af) with the [reference notices](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3). Preserve MIT and Apache-2.0 notices. |

On Linux the data directory defaults to `~/.local/share/amane`. Whisper uses `models/ggml-base.bin`; its SHA-256 is `60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe`. Install the Piper ONNX and matching JSON together under `piper/`. Install the native VOICEVOX runtime under `voicevox/onnxruntime`, its dictionary under `voicevox/open_jtalk_dic_utf_8-1.11`, and the licensed VVM under `voicevox/models`. The pinned source URLs, destination details and expected hashes are in the [asset inventory](L3B_ACQUISITION_REQUEST.json). Install the corresponding native runtime on Windows rather than copying Linux shared objects.

The original Vivi VRM has SHA-256 `aea824cc43a95dd022a57d460ed901534a45fc2ac195f26ffc4d0d5beb0d7911`. The existing geometry compaction and migration scripts prepare candidate files in a fresh workspace. The verified shared base has SHA-256 `2f19e543c7f74cf79b1e82e84d16b50189e3b24cf438ee9fc461fd5a8960c6e6`. The exact Linux HRNet ONNX has SHA-256 `e0b0b23d8c56c09185852ed1a80f73b873bef0597bcdd9b9325e906d40baf3aa` at 38,757,295 bytes. Use the existing platform-specific gate in `src/amane/avatar/anime_landmarks.py`. A Linux-generated artifact does not substitute for the historical Windows fingerprint.
