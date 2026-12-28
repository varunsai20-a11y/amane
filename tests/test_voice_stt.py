"""Comprehensive test suite for whisper.cpp local speech-to-text (M2/M2.1).

Covers:
1. STT configuration validation and environment variable overrides (ggml-base default, 45s timeout).
2. STTModelManager model catalog, path resolution, SHA-256 validation, and atomic downloads.
3. WhisperCppRuntime binary resolution, CPU-only subprocess execution, timeout guards, and JSON parsing.
4. AudioTranscriptionService float32 preprocessing, WAV generation, silence bypass, and cleanup.
5. Modal /voice CLI integration, banner display, transcription display, and /models inspection.
6. CLI main flags (--download-stt-model).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from amane.config import ConfigurationError, Settings
from amane.voice.audio_input import AudioInput
from amane.voice.cli_mode import run_voice_mode
from amane.voice.session_manager import VoiceSessionManager
from amane.voice.stt_model_manager import (
    DEFAULT_MODEL_NAME,
    KNOWN_MODELS,
    ModelCorruptError,
    ModelDownloadError,
    ModelNotFoundError,
    STTModelError,
    STTModelManager,
    get_default_models_dir,
)
from amane.voice.stt_runtime import (
    RuntimeExecutionError,
    RuntimeNotFoundError,
    RuntimeTimeoutError,
    STTRuntimeError,
    WhisperCppRuntime,
)
from amane.voice.transcription_service import (
    AudioTranscriptionService,
    TranscriptionResult,
)


# ===========================================================================
# Test Doubles
# ===========================================================================


class MockStream:
    def __init__(self, active: bool = True) -> None:
        self.active = active

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False


class MockInputStream(MockStream):
    def __init__(self, callback: Any = None, **kwargs: Any) -> None:
        super().__init__(active=False)
        self.callback = callback

    def start(self) -> None:
        super().start()
        if self.callback:
            chunk = np.full((1600, 1), 0.05, dtype=np.float32)
            self.callback(chunk, 1600, None, None)


class MockSoundDevice:
    def __init__(self) -> None:
        self.devices = [
            {
                "name": "Microphone",
                "hostapi": 0,
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 16000.0,
            },
            {
                "name": "Speakers",
                "hostapi": 0,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 16000.0,
            },
        ]

        class _Default:
            device = [0, 1]

        self.default = _Default()
        self.play_called = False
        self.stop_called = False

    def query_devices(self) -> list[dict[str, Any]]:
        return self.devices

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "WASAPI"}]

    def InputStream(self, **kwargs: Any) -> MockInputStream:
        return MockInputStream(**kwargs)

    def play(self, *args: Any, **kwargs: Any) -> None:
        self.play_called = True

    def stop(self) -> None:
        self.stop_called = True


# ===========================================================================
# 1. Configuration Validation Tests
# ===========================================================================


class TestSTTConfiguration:
    def test_default_stt_settings(self) -> None:
        settings = Settings()
        assert settings.voice_stt_enabled is True
        assert settings.voice_stt_model == "ggml-base"
        assert settings.voice_stt_model_dir is None
        assert settings.voice_stt_language == "auto"
        from amane.config import DEFAULT_VOICE_STT_CPU_THREADS

        assert settings.voice_stt_cpu_threads == DEFAULT_VOICE_STT_CPU_THREADS
        assert settings.voice_stt_timeout_seconds == 45.0

    def test_from_env_stt_settings(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        custom_dir = str(tmp_path / "custom_models")
        monkeypatch.setenv("AMANE_VOICE_STT_ENABLED", "false")
        monkeypatch.setenv("AMANE_VOICE_STT_MODEL", "ggml-large-v3-turbo-q5_0")
        monkeypatch.setenv("AMANE_VOICE_STT_MODEL_DIR", custom_dir)
        monkeypatch.setenv("AMANE_VOICE_STT_LANGUAGE", "ja")
        monkeypatch.setenv("AMANE_VOICE_STT_CPU_THREADS", "8")
        monkeypatch.setenv("AMANE_VOICE_STT_TIMEOUT_SECONDS", "60.0")

        settings = Settings.from_env()
        assert settings.voice_stt_enabled is False
        assert settings.voice_stt_model == "ggml-large-v3-turbo-q5_0"
        assert settings.voice_stt_model_dir == custom_dir
        assert settings.voice_stt_language == "ja"
        assert settings.voice_stt_cpu_threads == 8
        assert settings.voice_stt_timeout_seconds == 60.0

    def test_selectable_models_and_fallbacks(self) -> None:
        # Base (default)
        s_base = Settings(voice_stt_model="ggml-base")
        assert s_base.voice_stt_model == "ggml-base"

        # Tiny (lightweight fallback)
        s_tiny = Settings(voice_stt_model="ggml-tiny")
        assert s_tiny.voice_stt_model == "ggml-tiny"

        # Large Turbo (optional high-capacity)
        s_large = Settings(voice_stt_model="ggml-large-v3-turbo-q5_0")
        assert s_large.voice_stt_model == "ggml-large-v3-turbo-q5_0"

    def test_invalid_stt_settings_raise_error(self) -> None:
        with pytest.raises(ConfigurationError, match="Voice STT enabled must be a boolean"):
            Settings(voice_stt_enabled="yes")  # type: ignore

        with pytest.raises(ConfigurationError, match="Voice STT model must be a non-empty string"):
            Settings(voice_stt_model="   ")

        with pytest.raises(ConfigurationError, match="Voice STT language must be a non-empty string"):
            Settings(voice_stt_language="")

        with pytest.raises(ConfigurationError, match="Voice STT CPU threads must be a positive integer"):
            Settings(voice_stt_cpu_threads=0)

        with pytest.raises(ConfigurationError, match="Voice STT CPU threads must be a positive integer"):
            Settings(voice_stt_cpu_threads=-2)

        with pytest.raises(ConfigurationError, match="Voice STT timeout seconds must be a positive number"):
            Settings(voice_stt_timeout_seconds=-5.0)


# ===========================================================================
# 2. Model Manager Tests
# ===========================================================================


class TestSTTModelManager:
    def test_models_dir_resolution(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # 1. Custom constructor arg
        mgr1 = STTModelManager(models_dir=tmp_path / "dir1")
        assert mgr1.models_dir == (tmp_path / "dir1")

        # 2. Environment variable
        monkeypatch.setenv("AMANE_VOICE_STT_MODEL_DIR", str(tmp_path / "env_models"))
        mgr2 = STTModelManager()
        assert mgr2.models_dir == (tmp_path / "env_models")

        # 3. LOCALAPPDATA fallback
        monkeypatch.delenv("AMANE_VOICE_STT_MODEL_DIR", raising=False)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
        if sys.platform == "linux":
            monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
            assert get_default_models_dir() == tmp_path / "xdg" / "amane" / "models"
        else:
            assert get_default_models_dir() == tmp_path / "localappdata" / "Amane" / "models"

    def test_known_models_catalog_integrity(self) -> None:
        assert DEFAULT_MODEL_NAME == "ggml-base"
        assert "ggml-base" in KNOWN_MODELS
        assert "ggml-tiny" in KNOWN_MODELS
        assert "ggml-large-v3-turbo-q5_0" in KNOWN_MODELS

        # Verify exact catalog checksums
        assert KNOWN_MODELS["ggml-base"]["sha256"] == "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"
        assert KNOWN_MODELS["ggml-tiny"]["sha256"] == "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21"
        assert KNOWN_MODELS["ggml-large-v3-turbo-q5_0"]["sha256"] == "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"

    def test_resolve_model_path_known_and_direct(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)

        # Known base model
        resolved_base = mgr.resolve_model_path("ggml-base")
        assert resolved_base == (tmp_path / "ggml-base.bin")

        # Known turbo model
        resolved_turbo = mgr.resolve_model_path("ggml-large-v3-turbo-q5_0")
        assert resolved_turbo == (tmp_path / "ggml-large-v3-turbo-q5_0.bin")

        # Key without .bin
        resolved_custom = mgr.resolve_model_path("custom-model")
        assert resolved_custom == (tmp_path / "custom-model.bin")

        # Direct existing file
        direct_file = tmp_path / "my_whisper.bin"
        direct_file.write_bytes(b"dummy_content")
        assert mgr.resolve_model_path(direct_file) == direct_file.resolve()

    def test_is_model_available(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        assert not mgr.is_model_available("ggml-base")

        model_file = tmp_path / "ggml-base.bin"
        model_file.write_bytes(b"valid_model_data")
        assert mgr.is_model_available("ggml-base")

        # 0-byte file is considered unavailable
        empty_file = tmp_path / "ggml-tiny.bin"
        empty_file.write_bytes(b"")
        assert not mgr.is_model_available("ggml-tiny")

    def test_validate_model_errors(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)

        # Missing model
        with pytest.raises(ModelNotFoundError, match="STT model 'nonexistent' not found"):
            mgr.validate_model("nonexistent")

        # Empty model
        empty_file = tmp_path / "ggml-base.bin"
        empty_file.write_bytes(b"")
        with pytest.raises(ModelCorruptError, match="is empty"):
            mgr.validate_model("ggml-base")

    def test_validate_model_checksum_verification(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        model_file = tmp_path / "ggml-base.bin"

        # Write data that does not match expected sha256
        model_file.write_bytes(b"corrupted_or_different_data")
        with pytest.raises(ModelCorruptError, match="Checksum mismatch"):
            mgr.validate_model("ggml-base", verify_checksum=True)

    def test_download_model_unknown_rejected(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        with pytest.raises(STTModelError, match="Unknown model 'unrecognized-model'"):
            mgr.download_model("unrecognized-model")

    def test_download_model_atomic_success(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        model_name = "ggml-base"

        fake_content = b"whisper_mock_base_model_payload_12345"
        import hashlib

        actual_sha = hashlib.sha256(fake_content).hexdigest()

        # Mock KNOWN_MODELS sha256 for this test
        with patch.dict(KNOWN_MODELS[model_name], {"sha256": actual_sha, "size_bytes": len(fake_content)}):
            class MockResponse:
                status_code = 200
                headers = {"content-length": str(len(fake_content))}

                def __enter__(self) -> "MockResponse":
                    return self

                def __exit__(self, *args: Any) -> None:
                    pass

                def iter_bytes(self, chunk_size: int = 1024) -> Any:
                    yield fake_content

            class MockClient:
                def __enter__(self) -> "MockClient":
                    return self

                def __exit__(self, *args: Any) -> None:
                    pass

                def stream(self, method: str, url: str) -> MockResponse:
                    return MockResponse()

            mgr._http_client = MockClient()  # type: ignore

            progress_calls: list[tuple[int, int]] = []
            target = mgr.download_model(
                model_name=model_name,
                progress_fn=lambda curr, total: progress_calls.append((curr, total)),
            )

            assert target.is_file()
            assert target.stat().st_size == len(fake_content)
            # Ensure .part temporary file was atomically renamed and does not exist
            assert not (tmp_path / "ggml-base.part").exists()
            assert len(progress_calls) > 0

    def test_download_model_does_not_overwrite_valid_existing(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        model_name = "ggml-base"

        target_file = tmp_path / "ggml-base.bin"
        fake_content = b"existing_valid_data"
        target_file.write_bytes(fake_content)

        import hashlib
        actual_sha = hashlib.sha256(fake_content).hexdigest()

        with patch.dict(KNOWN_MODELS[model_name], {"sha256": actual_sha}):
            # Should return existing file without calling http_client
            res = mgr.download_model(model_name=model_name, force=False)
            assert res == target_file

    def test_download_model_interrupted_cleans_up_part(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)

        class FailingClient:
            def __enter__(self) -> "FailingClient":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def stream(self, method: str, url: str) -> Any:
                raise ConnectionResetError("Connection lost during model download")

        mgr._http_client = FailingClient()  # type: ignore

        with pytest.raises(ModelDownloadError, match="Connection lost during model download"):
            mgr.download_model("ggml-base")

        # Verify .part file is removed on error
        assert not (tmp_path / "ggml-base.part").exists()

    def test_list_known_models(self, tmp_path: Path) -> None:
        mgr = STTModelManager(models_dir=tmp_path)
        (tmp_path / "ggml-base.bin").write_bytes(b"content")

        catalog = mgr.list_known_models()
        assert len(catalog) >= 3
        base_entry = next(m for m in catalog if m["name"] == "ggml-base")
        assert base_entry["installed"] is True
        assert base_entry["path"] is not None

        turbo_entry = next(m for m in catalog if m["name"] == "ggml-large-v3-turbo-q5_0")
        assert turbo_entry["installed"] is False
        assert turbo_entry["path"] is None


# ===========================================================================
# 3. STT Runtime Tests
# ===========================================================================


class TestWhisperCppRuntime:
    def test_runtime_discovery_explicit(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"fake_binary")
        runtime = WhisperCppRuntime(executable_path=fake_exe)
        assert runtime.get_executable_path() == fake_exe.resolve()
        assert runtime.is_available() is True

    def test_runtime_missing_raises_error(self, tmp_path: Path) -> None:
        runtime = WhisperCppRuntime(executable_path=tmp_path / "nonexistent.exe")
        with pytest.raises(RuntimeNotFoundError):
            runtime.get_executable_path()
        assert runtime.is_available() is False

    def test_transcribe_arguments_explicit_en(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFFdummywav")
        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"ggml_dummy")

        mock_json_payload = {
            "result": {"language": "en"},
            "transcription": [
                {
                    "timestamps": {"from": "00:00:00.000", "to": "00:00:01.500"},
                    "text": "Hello world",
                }
            ],
        }

        def _mock_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert "--no-gpu" in cmd
            assert "-oj" in cmd
            assert "-t" in cmd
            assert cmd[cmd.index("-t") + 1] == "6"
            # Explicit language argument: -l en
            assert "-l" in cmd
            assert cmd[cmd.index("-l") + 1] == "en"

            stem_idx = cmd.index("-of") + 1
            out_stem = Path(cmd[stem_idx])
            with open(out_stem.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(mock_json_payload, f)

            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        with patch("subprocess.run", side_effect=_mock_run):
            result = runtime.transcribe(
                audio_path=audio_file,
                model_path=model_file,
                language="en",
                cpu_threads=6,
                timeout_seconds=45.0,
            )

        assert result["text"] == "Hello world"
        assert result["language"] == "en"

    def test_transcribe_arguments_explicit_ja(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFFdummywav")
        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"ggml_dummy")

        mock_json_payload = {
            "result": {"language": "ja"},
            "transcription": [
                {
                    "timestamps": {"from": "00:00:00.000", "to": "00:00:01.500"},
                    "text": "こんにちは世界",
                }
            ],
        }

        def _mock_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert "--no-gpu" in cmd
            # Explicit language argument: -l ja
            assert "-l" in cmd
            assert cmd[cmd.index("-l") + 1] == "ja"

            stem_idx = cmd.index("-of") + 1
            out_stem = Path(cmd[stem_idx])
            with open(out_stem.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(mock_json_payload, f)

            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        with patch("subprocess.run", side_effect=_mock_run):
            result = runtime.transcribe(
                audio_path=audio_file,
                model_path=model_file,
                language="ja",
                cpu_threads=6,
            )

        assert result["text"] == "こんにちは世界"
        assert result["language"] == "ja"

    def test_transcribe_timeout_triggers_runtime_timeout_error(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFFdummywav")
        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"ggml_dummy")

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["whisper-cli"], timeout=45.0)):
            with pytest.raises(RuntimeTimeoutError, match="timed out after 45.0s"):
                runtime.transcribe(
                    audio_path=audio_file,
                    model_path=model_file,
                    timeout_seconds=45.0,
                )

    def test_transcribe_nonzero_exit_raises_execution_error(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFFdummywav")
        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"ggml_dummy")

        failed_proc = subprocess.CompletedProcess(
            args=["whisper-cli"],
            returncode=1,
            stdout="",
            stderr="Failed to load model file",
        )
        with patch("subprocess.run", return_value=failed_proc):
            with pytest.raises(RuntimeExecutionError, match="whisper-cli failed with exit code 1"):
                runtime.transcribe(
                    audio_path=audio_file,
                    model_path=model_file,
                )


# ===========================================================================
# 4. Audio Transcription Service Tests
# ===========================================================================


class TestAudioTranscriptionService:
    def test_silence_detection_bypasses_inference(self) -> None:
        mock_runtime = MagicMock(spec=WhisperCppRuntime)
        mock_runtime.is_available.return_value = True

        mock_mgr = MagicMock(spec=STTModelManager)
        mock_mgr.is_model_available.return_value = True

        service = AudioTranscriptionService(
            runtime=mock_runtime,
            model_manager=mock_mgr,
            model_name="ggml-base",
        )

        # Buffer of pure silence
        silent_audio = np.zeros(16000, dtype=np.float32)
        result = service.transcribe_audio(silent_audio)

        assert result.success is True
        assert result.text == ""
        assert result.has_speech is False
        # Runtime transcribe should NOT have been called
        mock_runtime.transcribe.assert_not_called()

    def test_runtime_unavailable_returns_error(self) -> None:
        mock_runtime = MagicMock(spec=WhisperCppRuntime)
        mock_runtime.is_available.return_value = False

        mock_mgr = MagicMock(spec=STTModelManager)
        mock_mgr.is_model_available.return_value = True

        service = AudioTranscriptionService(
            runtime=mock_runtime,
            model_manager=mock_mgr,
        )

        tone = np.full(16000, 0.2, dtype=np.float32)
        res = service.transcribe_audio(tone)

        assert res.success is False
        assert "not available or not installed" in (res.error_message or "")

    def test_missing_model_returns_clear_error(self, tmp_path: Path) -> None:
        mock_runtime = MagicMock(spec=WhisperCppRuntime)
        mock_runtime.is_available.return_value = True

        mock_mgr = MagicMock(spec=STTModelManager)
        mock_mgr.validate_model.side_effect = ModelNotFoundError("Model 'ggml-base' not found.")

        service = AudioTranscriptionService(
            runtime=mock_runtime,
            model_manager=mock_mgr,
            model_name="ggml-base",
        )
        tone = np.full(16000, 0.2, dtype=np.float32)
        res = service.transcribe_audio(tone)

        assert res.success is False
        assert "not found" in (res.error_message or "")

    def test_successful_transcription_from_in_memory_wav(self, tmp_path: Path) -> None:
        mock_runtime = MagicMock(spec=WhisperCppRuntime)
        mock_runtime.is_available.return_value = True

        mock_model_file = tmp_path / "ggml-base.bin"
        mock_model_file.write_bytes(b"ggml")
        mock_mgr = MagicMock(spec=STTModelManager)
        mock_mgr.validate_model.return_value = mock_model_file

        transcript_dirs: list[Path] = []

        def _mock_transcribe(audio_path: bytes, output_stem: Path, **kwargs: Any) -> dict[str, Any]:
            transcript_dirs.append(output_stem.parent)
            assert audio_path.startswith(b"RIFF")
            assert not list(output_stem.parent.iterdir())
            return {
                "text": "Hello, this is Amane.",
                "language": "en",
                "segments": [{"from": "00:00:00.000", "to": "00:00:01.000", "text": "Hello, this is Amane."}],
            }

        mock_runtime.transcribe.side_effect = _mock_transcribe

        service = AudioTranscriptionService(
            runtime=mock_runtime,
            model_manager=mock_mgr,
            model_name="ggml-base",
            timeout_seconds=45.0,
        )

        tone = np.full(16000, 0.1, dtype=np.float32)
        res = service.transcribe_audio(tone)

        assert res.success is True
        assert res.text == "Hello, this is Amane."
        assert res.language == "en"
        assert res.has_speech is True
        assert len(res.segments) == 1

        # Verify the transcript directory was removed after inference.
        assert len(transcript_dirs) == 1
        assert not transcript_dirs[0].exists()

    def test_temp_file_cleanup_on_exception(self, tmp_path: Path) -> None:
        mock_runtime = MagicMock(spec=WhisperCppRuntime)
        mock_runtime.is_available.return_value = True

        mock_model_file = tmp_path / "model.bin"
        mock_model_file.write_bytes(b"ggml")
        mock_mgr = MagicMock(spec=STTModelManager)
        mock_mgr.validate_model.return_value = mock_model_file

        transcript_dirs: list[Path] = []

        def _failing_transcribe(audio_path: bytes, output_stem: Path, **kwargs: Any) -> dict[str, Any]:
            transcript_dirs.append(output_stem.parent)
            assert audio_path.startswith(b"RIFF")
            raise RuntimeExecutionError("Subprocess crashed")

        mock_runtime.transcribe.side_effect = _failing_transcribe

        service = AudioTranscriptionService(
            runtime=mock_runtime,
            model_manager=mock_mgr,
        )

        tone = np.full(16000, 0.2, dtype=np.float32)
        res = service.transcribe_audio(tone)

        assert res.success is False
        assert "Subprocess crashed" in (res.error_message or "")
        # Verify the transcript directory was removed after failure.
        assert len(transcript_dirs) == 1
        assert not transcript_dirs[0].exists()


# ===========================================================================
# 5. CLI Modal /voice Integration Tests
# ===========================================================================


class TestVoiceCLIWithSTT:
    def test_voice_mode_stt_readiness_display(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))

        mock_stt = MagicMock()
        mock_stt.get_readiness_status.return_value = {
            "ready": True,
            "runtime_available": True,
            "model_name": "ggml-base",
            "model_available": True,
            "language": "auto",
            "cpu_threads": 6,
        }

        inputs = iter(["/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=session,
            transcription_service=mock_stt,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[STT Ready: whisper.cpp (model: ggml-base, threads: 6, lang: auto)]" in text

    def test_voice_mode_transcription_turn_english_and_japanese(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(
            audio_input=AudioInput(sd_module=mock_sd),
            min_recording_seconds=0.01,
        )

        mock_stt = MagicMock()
        mock_stt.get_readiness_status.return_value = {
            "ready": True,
            "runtime_available": True,
            "model_available": True,
            "model_name": "ggml-base",
            "cpu_threads": 6,
            "language": "auto",
        }
        mock_stt.runtime.is_available.return_value = True
        mock_stt.model_manager.is_model_available.return_value = True

        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="こんにちは、天音です。",
            language="ja",
            segments=[{"text": "こんにちは、天音です。"}],
            processing_duration_seconds=0.45,
            model_name="ggml-base",
            success=True,
        )

        call_count = 0

        def _input(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return ""  # Start
            elif call_count == 2:
                import time
                time.sleep(0.03)
                return ""  # Stop
            return "/exit"

        outputs: list[str] = []
        run_voice_mode(
            session_manager=session,
            transcription_service=mock_stt,
            print_fn=outputs.append,
            input_fn=_input,
        )

        text = "\n".join(outputs)
        assert "[Transcribing...]" in text
        assert "[Recognized (ja)]: こんにちは、天音です。" in text

    def test_voice_mode_no_speech_detected(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(
            audio_input=AudioInput(sd_module=mock_sd),
            min_recording_seconds=0.01,
        )

        mock_stt = MagicMock()
        mock_stt.get_readiness_status.return_value = {
            "ready": True,
            "runtime_available": True,
            "model_available": True,
            "model_name": "ggml-base",
            "cpu_threads": 6,
            "language": "auto",
        }
        mock_stt.runtime.is_available.return_value = True
        mock_stt.model_manager.is_model_available.return_value = True

        # Silence / no speech result
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="",
            language="unknown",
            processing_duration_seconds=0.1,
            success=True,
        )

        call_count = 0

        def _input(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return ""
            elif call_count == 2:
                import time
                time.sleep(0.03)
                return ""
            return "/exit"

        outputs: list[str] = []
        run_voice_mode(
            session_manager=session,
            transcription_service=mock_stt,
            print_fn=outputs.append,
            input_fn=_input,
        )

        text = "\n".join(outputs)
        assert "[No speech detected]" in text

    def test_voice_mode_missing_model_warning(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))

        mock_stt = MagicMock()
        mock_stt.get_readiness_status.return_value = {
            "ready": False,
            "runtime_available": True,
            "model_name": "ggml-base",
            "model_available": False,
            "language": "auto",
            "cpu_threads": 6,
        }

        inputs = iter(["/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=session,
            transcription_service=mock_stt,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[STT Warning: Model 'ggml-base' not installed. Run 'amane --download-stt-model' or /models for options.]" in text

    def test_voice_mode_models_command(self, tmp_path: Path) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))

        mgr = STTModelManager(models_dir=tmp_path)
        service = AudioTranscriptionService(model_manager=mgr)

        inputs = iter(["/models", "/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=session,
            transcription_service=service,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "whisper.cpp Models Catalog:" in text
        assert "ggml-base" in text
        assert "ggml-tiny" in text
        assert "ggml-large-v3-turbo-q5_0" in text


# ===========================================================================
# 6. CLI Main Flag Tests
# ===========================================================================


class TestCLIMainSTTFlags:
    def test_cli_download_stt_model_flag(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from amane.cli import main

        fake_model_path = tmp_path / "ggml-base.bin"
        fake_model_path.write_bytes(b"content")

        with patch("amane.voice.stt_model_manager.STTModelManager.download_model", return_value=fake_model_path):
            exit_code = main(["--download-stt-model", "ggml-base"])
            assert exit_code == 0


# ===========================================================================
# 7. Voice Pipeline Reliability Regressions (Correction A & C)
# ===========================================================================


class TestSTTSubprocessUTF8Handling:
    def test_subprocess_run_uses_explicit_utf8_and_replace(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFFdummywav")
        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"ggml_dummy")

        captured_kwargs: dict[str, Any] = {}

        def _mock_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            nonlocal captured_kwargs
            captured_kwargs = kwargs
            stem_idx = cmd.index("-of") + 1
            out_stem = Path(cmd[stem_idx])
            with open(out_stem.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump({"result": {"language": "ja"}, "transcription": [{"text": "?????"}]}, f)
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="??????? [00:00.000 --> 00:02.000]", stderr="")

        with patch("subprocess.run", side_effect=_mock_run):
            res = runtime.transcribe(audio_path=audio_file, model_path=model_file)

        assert captured_kwargs.get("encoding") == "utf-8"
        assert captured_kwargs.get("errors") == "replace"
        assert res["text"] == "?????"
        assert res["language"] == "ja"

    def test_get_version_uses_explicit_utf8(self, tmp_path: Path) -> None:
        fake_exe = tmp_path / "whisper-cli.exe"
        fake_exe.write_bytes(b"")
        runtime = WhisperCppRuntime(executable_path=fake_exe)

        captured_kwargs: dict[str, Any] = {}

        def _mock_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            nonlocal captured_kwargs
            captured_kwargs = kwargs
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="whisper-cli 1.7.4 (commit abc)", stderr="")

        with patch("subprocess.run", side_effect=_mock_run):
            ver = runtime.get_version()

        assert captured_kwargs.get("encoding") == "utf-8"
        assert captured_kwargs.get("errors") == "replace"
        assert "1.7.4" in ver


class TestSTTLanguageSelection:
    def test_set_language_valid_codes(self) -> None:
        service = AudioTranscriptionService(language="auto")
        assert service.language == "auto"

        assert service.set_language("ja") == "ja"
        assert service.language == "ja"

        assert service.set_language("EN") == "en"
        assert service.language == "en"

        assert service.set_language("  auto  ") == "auto"
        assert service.language == "auto"

    def test_set_language_invalid_code_raises_value_error(self) -> None:
        service = AudioTranscriptionService(language="auto")
        with pytest.raises(ValueError, match="Unsupported STT language 'xyz'"):
            service.set_language("xyz")
        assert service.language == "auto"



def test_speech_gate_blocks_non_speech_before_whisper(monkeypatch):
    import numpy as np
    from unittest.mock import Mock
    from amane.voice.transcription_service import AudioTranscriptionService
    from amane.voice.vad_service import SileroVADService

    monkeypatch.setattr(SileroVADService, "has_speech", lambda *args, **kwargs: False)
    runtime = Mock()
    service = AudioTranscriptionService(runtime=runtime, voice_activity_gate=True)
    result = service.transcribe_audio(np.full(16000, 0.2, dtype=np.float32))
    assert result.success and not result.has_speech
    runtime.is_available.assert_not_called()
    runtime.transcribe.assert_not_called()
