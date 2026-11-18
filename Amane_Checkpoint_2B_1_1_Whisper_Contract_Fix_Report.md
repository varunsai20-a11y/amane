# Amane — Checkpoint 2B.1.1: Fix Whisper Runtime API Contract Mismatch Report

**Status:** COMPLETE (Ready for Physical Windows Verification)  
**Date:** November 17, 2026  
**Environment:** Windows 11 Native, Python 3.11.17 (Pixi)  
**Target:** Local Whisper Speech-to-Text (`whisper.cpp` / `whisper-cli.exe`) API Contract & Desktop Bridge Integration

---

## 1. Executive Summary & Defect Remediation

During physical Windows testing of the Amane Desktop Companion push-to-talk voice pipeline, transcription failed to start with the following fatal traceback:

```text
File "src/amane/desktop/backend_bridge.py", line 505
    stt_result = self.transcription_service.transcribe_audio(...)
File "src/amane/voice/transcription_service.py", line 215
    raw_result = self.runtime.transcribe(...)
TypeError: WhisperCppRuntime.transcribe() got an unexpected keyword argument 'threads'
```

### Root Cause Analysis
1. In `src/amane/voice/stt_runtime.py`, the `WhisperCppRuntime.transcribe()` method had defined the parameter as `cpu_threads: int = 6`.
2. In `src/amane/voice/transcription_service.py`, `AudioTranscriptionService.transcribe_audio()` invoked `self.runtime.transcribe(...)` using `threads=self.cpu_threads`.
3. Standard mock objects with simple `spec=WhisperCppRuntime` in earlier tests did not strictly validate keyword argument names, allowing the discrepancy between `cpu_threads` and `threads` to go unnoticed until physical runtime execution.
4. When `whisper-cli.exe` is invoked, the underlying command-line flag for thread count is `-t <N>`.

### Remediation Implemented
1. **`WhisperCppRuntime.transcribe()` Method Contract ([stt_runtime.py](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/voice/stt_runtime.py#L120-L190)):**
   - Updated signature to accept both `cpu_threads: int = 6` and `threads: int | None = None`.
   - Thread count resolution logic:
     ```python
     effective_threads = threads if threads is not None else cpu_threads
     thread_count = max(1, int(effective_threads))
     ```
   - Forwards `-t <thread_count>` to the `whisper-cli` command line.
   - Handled non-string/MagicMock inputs gracefully in `_clean_transcript_text()`.

2. **`AudioTranscriptionService` Contract ([transcription_service.py](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/voice/transcription_service.py#L60-L85)):**
   - Updated constructor to accept both `cpu_threads: int = 6` and `threads: int | None = None`.
   - Added property alias `@property def threads(self) -> int: return self.cpu_threads`.
   - In `transcribe_audio()`, passes `cpu_threads=self.cpu_threads, threads=self.cpu_threads` across initial transcription and disambiguation retry passes, ensuring compatibility with any runtime implementation.
   - Re-introduced model validation checks before attempting resolution to provide clear diagnostic error messages on missing models.

3. **`DesktopBackendBridge` Wiring ([backend_bridge.py](file:///C:/Users/varun/OneDrive/Documents/personals/amane/src/amane/desktop/backend_bridge.py#L150-L165)):**
   - Explicitly configured `AudioTranscriptionService` with `cpu_threads=getattr(self.settings, "voice_stt_cpu_threads", 6) or 6` and `timeout_seconds=getattr(self.settings, "voice_stt_timeout_seconds", 45.0) or 45.0`.

4. **Rigorous Regression Test Suite ([test_checkpoint_2b_1_1.py](file:///C:/Users/varun/OneDrive/Documents/personals/amane/tests/test_checkpoint_2b_1_1.py)):**
   - Built 6 dedicated regression tests utilizing `unittest.mock.create_autospec(WhisperCppRuntime)` to strictly enforce keyword parameter contracts at test time.

---

## 2. Test Verification Summary

### Dedicated Contract Suite (`test_checkpoint_2b_1_1.py`)
| Test Case | Description | Result |
| :--- | :--- | :--- |
| `test_whisper_runtime_transcribe_accepts_threads_param` | Validates `threads=4` is accepted and passed as `["-t", "4"]` to `whisper-cli` | **PASSED** |
| `test_whisper_runtime_transcribe_accepts_cpu_threads_param` | Validates legacy `cpu_threads=8` is accepted and passed as `["-t", "8"]` | **PASSED** |
| `test_whisper_runtime_language_forwarding_ja_and_en` | Validates language codes `'ja'` and `'en'` reach CLI as `["-l", "ja"]` and `["-l", "en"]` | **PASSED** |
| `test_transcription_service_invokes_runtime_with_autospec` | Strictly validates method signatures and argument names using `create_autospec` | **PASSED** |
| `test_transcription_service_handles_runtime_failure_cleanly` | Verifies runtime errors are returned in `TranscriptionResult.error_message` | **PASSED** |
| `test_desktop_bridge_recovers_after_transcription_failure` | Verifies desktop bridge reports errors cleanly and recovers on subsequent recording | **PASSED** |

### Complete Regression Runs
- **Checkpoint 2B.1.1 Suite:** 6 passed in 7.18s
- **Speech-to-Text Suite (`test_voice_stt.py`):** 36 passed in 2.12s
- **Checkpoint 2B.1 Reliability Suite (`test_checkpoint_2b_1.py`):** 19 passed in 2.52s
- **Checkpoint 2B Integration Suite (`test_checkpoint_2b.py`):** 17 passed in 2.38s
- **Full Desktop Companion Suite (All 6 test files):** **93 passed in 11.02s** (0 failed, 0 skipped)

---

## 3. Physical Windows Verification Protocol

To verify the repair on physical Windows hardware:

1. **Launch Amane Desktop Companion:**
   ```powershell
   pixi run python -m amane.desktop.main
   ```
2. **Push-to-Talk Verification (Japanese):**
   - Click the microphone icon or press <kbd>Space</kbd> while the input overlay is open.
   - Speak in Japanese:
     > 「こんにちは、今日の天気はどうですか？」 (*Konnichiwa, kyou no tenki wa dou desu ka?*)
   - Release the push-to-talk button.
   - **Verification points:**
     - Character enters `THINKING` state (swirling blue aura).
     - No `TypeError` in the console/log.
     - Transcription appears in Japanese without non-Japanese script hallucinations (e.g. Tamil).
     - Amane synthesizes a Japanese voice response via VOICEVOX with synchronized English subtitles.
3. **Push-to-Talk Verification (English):**
   - Switch language mode to English (click the `JA` button to toggle to `EN`).
   - Speak in English:
     > "What time is it right now?"
   - Release the button.
   - **Verification points:**
     - Transcription correctly captures English input.
     - Amane responds in English with synchronized subtitles.
4. **Error Recovery Verification:**
   - Tap the microphone button briefly without speaking (< 0.25s).
   - Verify prompt: `[Recording was too short. Please speak again.]` or `[No clear speech detected. Please speak in Japanese or English.]`.
   - Immediately press push-to-talk again and speak normally.
   - Verify subsequent recording executes smoothly without stuck states.
