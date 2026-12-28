"""Offline unit and integration tests for VOICEVOX Core Text-to-Speech (TTS) subsystem in Amane.

Covers:
- Text preprocessing (Japanese punctuation, whitespace, markdown cleaning, URLs, empty input)
- Speaker manager (enumeration, style validation, attribution formatting, strict rejection of invalid styles)
- Model manager (directory resolution, asset validation, error handling)
- Runtime lifecycle (discovery, initialization, CPU execution mode, synthesis, mock fallback, cleanup)
- Audio synthesis service (synthesis result structure, latency calculation, audio decoding, playback integration, cancellation)
- Configuration validation (Settings defaults, environment overrides, bounds checks)
- CLI commands (/speak, /voices, voice mode integration, disabled state handling)
"""

from __future__ import annotations

import io
import math
import re
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.config import ConfigurationError, Settings
from amane.voice.audio_output import AudioOutput
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.text_preprocessor import preprocess_japanese_text
from amane.voice.tts_model_manager import (
    TTSModelCorruptError,
    TTSModelError,
    TTSModelManager,
    TTSModelNotFoundError,
    get_default_voicevox_dir,
)
from amane.voice.tts_runtime import (
    TTSInitializationError,
    TTSRuntimeError,
    TTSSynthesisError,
    VoicevoxRuntime,
)
from amane.voice.tts_speaker_manager import (
    FALLBACK_SPEAKER_ID,
    PRIMARY_SPEAKER_ID,
    SpeakerCharacter,
    SpeakerStyle,
    VoicevoxSpeakerManager,
)


def make_mock_wav_bytes(
    duration_seconds: float = 1.0,
    sample_rate: int = 24000,
    frequency: float = 440.0,
) -> bytes:
    """Generate in-memory 16-bit PCM mono RIFF WAV bytes."""
    num_samples = int(duration_seconds * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        t = np.linspace(0, duration_seconds, num_samples, endpoint=False)
        waveform = (np.sin(2 * np.pi * frequency * t) * 16384).astype(np.int16)
        w.writeframes(waveform.tobytes())
    return buf.getvalue()


# ==============================================================================
# 1. Text Preprocessing Tests
# ==============================================================================


class TestTextPreprocessor:
    """Verify Japanese text preprocessing, cleaning, and normalization."""

    def test_clean_japanese_sentence(self) -> None:
        raw = "こんにちは、天音です。よろしくお願いします。"
        cleaned = preprocess_japanese_text(raw)
        assert cleaned == "こんにちは、天音です。よろしくお願いします。"

    def test_strip_markdown_bold_and_italic(self) -> None:
        raw = "**重要**なお知らせ：*本日*のミーティングです。"
        cleaned = preprocess_japanese_text(raw)
        assert cleaned == "重要なお知らせ：本日のミーティングです。"
        assert "**" not in cleaned
        assert "*" not in cleaned

    def test_strip_inline_code_and_blocks(self) -> None:
        raw = "コマンド `pixi run start` を実行してください。\n```bash\nrm -rf /tmp\n```"
        cleaned = preprocess_japanese_text(raw)
        assert "pixi run start" in cleaned
        assert "rm -rf" not in cleaned
        assert "`" not in cleaned

    def test_strip_markdown_links_and_urls(self) -> None:
        raw = "詳細は [ドキュメント](https://example.com/docs) または https://amane.ai をご覧ください。"
        cleaned = preprocess_japanese_text(raw)
        assert "詳細は ドキュメント または をご覧ください。" == cleaned
        assert "http" not in cleaned
        assert "[" not in cleaned

    def test_normalize_ellipsis_and_repeated_punctuation(self) -> None:
        raw = "ええと.....それはですね????本当ですか!!!!"
        cleaned = preprocess_japanese_text(raw)
        assert "…" in cleaned
        assert "....." not in cleaned
        assert "？" in cleaned
        assert "！" in cleaned

    def test_empty_and_whitespace_only_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Input text cannot be empty"):
            preprocess_japanese_text("")

        with pytest.raises(ValueError, match="Input text cannot be empty"):
            preprocess_japanese_text("   \n\t  ")

    def test_non_string_input_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Input text must be a string"):
            preprocess_japanese_text(12345)  # type: ignore

    def test_multiline_text_joined_with_natural_pauses(self) -> None:
        raw = "おはようございます\n今日も一日頑張りましょう"
        cleaned = preprocess_japanese_text(raw)
        assert "おはようございます、今日も一日頑張りましょう" == cleaned


# ==============================================================================
# 2. Speaker Manager Tests
# ==============================================================================


class TestVoicevoxSpeakerManager:
    """Verify speaker resolution, metadata formatting, and style validation."""

    def test_primary_and_fallback_speaker_resolution(self) -> None:
        mgr = VoicevoxSpeakerManager()
        primary_char, primary_style = mgr.get_primary_speaker()
        assert primary_char.name == "冥鳴ひまり"
        assert primary_style.id == PRIMARY_SPEAKER_ID
        assert primary_style.id == 14
        assert primary_char.attribution == "VOICEVOX:冥鳴ひまり"

        fallback_char, fallback_style = mgr.get_fallback_speaker()
        assert fallback_char.name == "四国めたん"
        assert fallback_style.id == FALLBACK_SPEAKER_ID
        assert fallback_style.id == 2
        assert fallback_char.attribution == "VOICEVOX:四国めたん"

    def test_validate_style_id(self) -> None:
        mgr = VoicevoxSpeakerManager()
        assert mgr.validate_style_id(14) is True
        assert mgr.validate_style_id(2) is True
        assert mgr.validate_style_id(3) is True  # ずんだもん
        assert mgr.validate_style_id(99999) is False
        assert mgr.validate_style_id(-1) is False

    def test_strict_rejection_of_invalid_style_id(self) -> None:
        mgr = VoicevoxSpeakerManager()
        assert mgr.get_speaker(999999) is None
        assert mgr.get_attribution(999999) == "VOICEVOX"

    def test_format_speakers_table(self) -> None:
        mgr = VoicevoxSpeakerManager()
        table = mgr.format_speakers_table()
        assert "Available VOICEVOX Voices & Attribution:" in table
        assert "冥鳴ひまり" in table
        assert "四国めたん" in table
        assert "VOICEVOX:冥鳴ひまり" in table
        assert "14" in table
        assert "2" in table

    def test_register_from_runtime_metas(self) -> None:
        mgr = VoicevoxSpeakerManager()

        class DummyStyle:
            def __init__(self, s_id: int, s_name: str) -> None:
                self.id = s_id
                self.name = s_name
                self.type = "talk"

        class DummyMeta:
            def __init__(self, name: str, uuid_str: str, styles: list[DummyStyle]) -> None:
                self.name = name
                self.speaker_uuid = uuid_str
                self.styles = styles

        runtime_metas = [
            DummyMeta("テストキャラ", "test-uuid-1", [DummyStyle(101, "ノーマル")]),
        ]
        mgr.register_from_runtime_metas(runtime_metas)
        assert mgr.validate_style_id(101) is True
        match = mgr.get_speaker(101)
        assert match is not None
        assert match[0].name == "テストキャラ"
        assert match[1].id == 101


# ==============================================================================
# 3. Model Manager Tests
# ==============================================================================


class TestTTSModelManager:
    """Verify filesystem resolution and discovery of VOICEVOX assets."""

    def test_default_voicevox_dir_resolution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AMANE_VOICE_TTS_DIR", r"C:\Custom\Voicevox")
        resolved = get_default_voicevox_dir()
        assert str(resolved) == r"C:\Custom\Voicevox"

    def test_get_onnxruntime_path_success(self, tmp_path: Path) -> None:
        ort_dir = tmp_path / "onnxruntime" / "lib"
        ort_dir.mkdir(parents=True)
        name = "libvoicevox_onnxruntime.so.1.23.2" if sys.platform == "linux" else "voicevox_onnxruntime.dll"
        dll = ort_dir / name
        dll.write_bytes(b"MZ" + b"\x00" * 100)

        mgr = TTSModelManager(base_dir=tmp_path)
        found = mgr.get_onnxruntime_path()
        assert found == dll

    def test_get_onnxruntime_path_missing(self, tmp_path: Path) -> None:
        mgr = TTSModelManager(base_dir=tmp_path)
        name = "libvoicevox_onnxruntime.so*" if sys.platform == "linux" else "voicevox_onnxruntime.dll"
        with pytest.raises(TTSModelNotFoundError, match=re.escape(f"VOICEVOX ONNX Runtime ({name}) not found")):
            mgr.get_onnxruntime_path()

    def test_get_open_jtalk_dict_path_success(self, tmp_path: Path) -> None:
        dict_dir = tmp_path / "open_jtalk_dic_utf_8-1.11"
        dict_dir.mkdir(parents=True)
        (dict_dir / "sys.dic").write_bytes(b"DICT" + b"\x00" * 50)

        mgr = TTSModelManager(base_dir=tmp_path)
        found = mgr.get_open_jtalk_dict_path()
        assert found == dict_dir

    def test_get_model_path_success_and_corrupt(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        m1 = models_dir / "1.vvm"
        m1.write_bytes(b"VVM1" + b"\x00" * 100)

        mgr = TTSModelManager(base_dir=tmp_path)
        assert mgr.get_model_path("1.vvm") == m1

        # Corrupt / 0-byte file
        m0 = models_dir / "0.vvm"
        m0.write_bytes(b"")
        with pytest.raises(TTSModelCorruptError, match="is 0 bytes"):
            mgr.get_model_path("0.vvm")

    def test_list_available_models(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        (models_dir / "1.vvm").write_bytes(b"VVM1")
        (models_dir / "0.vvm").write_bytes(b"VVM0")
        (models_dir / "other.txt").write_bytes(b"TXT")

        mgr = TTSModelManager(base_dir=tmp_path)
        assert mgr.list_available_models() == ["0.vvm", "1.vvm"]


# ==============================================================================
# 4. Runtime Lifecycle & Inference Tests
# ==============================================================================


class TestVoicevoxRuntime:
    """Verify runtime initialization, CPU synthesis, and lifecycle cleanup."""

    def test_runtime_uninitialized_synthesis_raises(self) -> None:
        runtime = VoicevoxRuntime()
        with pytest.raises(TTSInitializationError, match="not initialized"):
            runtime.synthesize("テスト", 14)

    def test_runtime_initialize_with_mocked_voicevox_core(self, tmp_path: Path) -> None:
        mock_mgr = MagicMock(spec=TTSModelManager)
        mock_mgr.get_onnxruntime_path.return_value = tmp_path / "fake_ort.dll"
        mock_mgr.get_open_jtalk_dict_path.return_value = tmp_path / "fake_dict"
        mock_mgr.get_model_path.return_value = tmp_path / "fake.vvm"
        mock_mgr.base_dir = tmp_path

        mock_synth_instance = MagicMock()
        mock_synth_instance.tts.return_value = make_mock_wav_bytes(duration_seconds=0.5)
        mock_synth_instance.metas.return_value = []

        with patch("voicevox_core.blocking.Onnxruntime.load_once", return_value=MagicMock()):
            with patch("voicevox_core.blocking.OpenJtalk", return_value=MagicMock()):
                with patch("voicevox_core.blocking.Synthesizer", return_value=mock_synth_instance):
                    with patch("voicevox_core.blocking.VoiceModelFile.open") as mock_vmf:
                        mock_vmf.return_value.__enter__.return_value = MagicMock()

                        runtime = VoicevoxRuntime(model_manager=mock_mgr, acceleration_mode="CPU")
                        runtime.initialize()
                        assert runtime.is_initialized is True

                        # Synthesize
                        wav = runtime.synthesize("テスト", 14)
                        assert len(wav) > 44  # Valid WAV header size
                        mock_synth_instance.tts.assert_called_once_with(text="テスト", style_id=14)

                        # Cleanup
                        runtime.close()
                        assert runtime.is_initialized is False

    def test_runtime_custom_speed_and_volume(self, tmp_path: Path) -> None:
        mock_mgr = MagicMock(spec=TTSModelManager)
        mock_mgr.get_onnxruntime_path.return_value = tmp_path / "fake_ort.dll"
        mock_mgr.get_open_jtalk_dict_path.return_value = tmp_path / "fake_dict"
        mock_mgr.get_model_path.return_value = tmp_path / "fake.vvm"
        mock_mgr.base_dir = tmp_path

        mock_synth = MagicMock()
        mock_query = MagicMock()
        mock_synth.audio_query.return_value = mock_query
        mock_synth.synthesis.return_value = make_mock_wav_bytes(duration_seconds=0.5)

        with patch("voicevox_core.blocking.Onnxruntime.load_once", return_value=MagicMock()):
            with patch("voicevox_core.blocking.OpenJtalk", return_value=MagicMock()):
                with patch("voicevox_core.blocking.Synthesizer", return_value=mock_synth):
                    with patch("voicevox_core.blocking.VoiceModelFile.open") as mock_vmf:
                        mock_vmf.return_value.__enter__.return_value = MagicMock()

                        runtime = VoicevoxRuntime(model_manager=mock_mgr)
                        runtime.initialize()

                        # Call with speed 1.25 and volume 1.1
                        wav = runtime.synthesize("テスト", 14, speed=1.25, volume=1.1)
                        assert len(wav) > 0
                        mock_synth.audio_query.assert_called_once_with(text="テスト", style_id=14)
                        assert mock_query.speed_scale == 1.25
                        assert mock_query.volume_scale == 1.1
                        mock_synth.synthesis.assert_called_once_with(query=mock_query, style_id=14)


# ==============================================================================
# 5. Audio Synthesis Service Tests
# ==============================================================================


class TestAudioSynthesisService:
    """Verify high-level synthesis coordination, structured results, and playback."""

    def test_successful_synthesis_and_metrics(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        mock_runtime.is_initialized = True
        mock_runtime.is_available.return_value = True
        mock_wav = make_mock_wav_bytes(duration_seconds=1.5, sample_rate=24000)
        mock_runtime.synthesize.return_value = mock_wav

        service = AudioSynthesisService(runtime=mock_runtime)
        result = service.synthesize("こんにちは、天音です。")

        assert result.success is True
        assert result.speaker_id == PRIMARY_SPEAKER_ID
        assert result.speaker_name == "冥鳴ひまり"
        assert result.style_name == "ノーマル"
        assert result.attribution == "VOICEVOX:冥鳴ひまり"
        assert result.sample_rate == 24000
        assert math.isclose(result.duration_seconds, 1.5, abs_tol=0.05)
        assert result.audio_data.dtype == np.float32
        assert len(result.audio_data) == int(1.5 * 24000)
        assert result.latency_seconds >= 0.0

    def test_strict_rejection_of_invalid_speaker_style(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        service = AudioSynthesisService(runtime=mock_runtime)

        result = service.synthesize("こんにちは", speaker_id=999999)
        assert result.success is False
        assert "Invalid speaker style ID 999999" in (result.error_message or "")
        mock_runtime.synthesize.assert_not_called()

    def test_empty_text_rejection(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        service = AudioSynthesisService(runtime=mock_runtime)

        result = service.synthesize("   ")
        assert result.success is False
        assert "Text preprocessing failed" in (result.error_message or "")
        mock_runtime.synthesize.assert_not_called()

    def test_synthesize_and_play_with_audio_output(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        mock_runtime.is_initialized = True
        mock_runtime.synthesize.return_value = make_mock_wav_bytes(duration_seconds=0.8)

        mock_audio_out = MagicMock(spec=AudioOutput)

        service = AudioSynthesisService(runtime=mock_runtime, audio_output=mock_audio_out)
        result = service.synthesize_and_play("テストです。")

        assert result.success is True
        mock_audio_out.play.assert_called_once()
        args, kwargs = mock_audio_out.play.call_args
        assert kwargs.get("sample_rate") == 24000
        assert kwargs.get("blocking") is True

    def test_playback_stop_cancellation(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        mock_audio_out = MagicMock(spec=AudioOutput)
        service = AudioSynthesisService(runtime=mock_runtime, audio_output=mock_audio_out)

        service.stop_playback()
        mock_audio_out.stop.assert_called_once()


# ==============================================================================
# 6. Configuration Tests
# ==============================================================================


class TestTTSConfiguration:
    """Verify Settings defaults, environment overrides, and post_init validation."""

    def test_default_tts_settings(self) -> None:
        s = Settings()
        assert s.voice_tts_enabled is True
        assert s.voice_tts_engine == "voicevox"
        assert s.voice_tts_speaker_id == 14
        assert s.voice_tts_dir is None
        assert s.voice_tts_speed == 1.0
        assert s.voice_tts_volume == 1.0

    def test_from_env_tts_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AMANE_VOICE_TTS_ENABLED", "false")
        monkeypatch.setenv("AMANE_VOICE_TTS_ENGINE", "custom_engine")
        monkeypatch.setenv("AMANE_VOICE_TTS_SPEAKER_ID", "2")
        monkeypatch.setenv("AMANE_VOICE_TTS_DIR", r"C:\Custom\TTS")
        monkeypatch.setenv("AMANE_VOICE_TTS_SPEED", "1.2")
        monkeypatch.setenv("AMANE_VOICE_TTS_VOLUME", "0.9")

        s = Settings.from_env()
        assert s.voice_tts_enabled is False
        assert s.voice_tts_engine == "custom_engine"
        assert s.voice_tts_speaker_id == 2
        assert s.voice_tts_dir == r"C:\Custom\TTS"
        assert math.isclose(s.voice_tts_speed, 1.2)
        assert math.isclose(s.voice_tts_volume, 0.9)

    def test_tts_validation_errors(self) -> None:
        # Invalid speed (< 0.5 or > 2.0)
        with pytest.raises(ConfigurationError, match="Voice TTS speed must be a number between 0.5 and 2.0"):
            Settings(voice_tts_speed=0.2)

        with pytest.raises(ConfigurationError, match="Voice TTS speed must be a number between 0.5 and 2.0"):
            Settings(voice_tts_speed=3.0)

        # Invalid volume (< 0.1 or > 2.0)
        with pytest.raises(ConfigurationError, match="Voice TTS volume must be a number between 0.1 and 2.0"):
            Settings(voice_tts_volume=0.0)

        # Invalid speaker ID (< 0)
        with pytest.raises(ConfigurationError, match="Voice TTS speaker ID must be a non-negative integer"):
            Settings(voice_tts_speaker_id=-5)

        # Invalid engine name (empty)
        with pytest.raises(ConfigurationError, match="Voice TTS engine must be a non-empty string"):
            Settings(voice_tts_engine="   ")


# ==============================================================================
# 7. CLI Integration Tests
# ==============================================================================


class TestTTSCLICommands:
    """Verify /speak, /voices, and voice mode TTS command handling in CLI."""

    def test_voice_mode_voices_and_speak_dispatch(self) -> None:
        from amane.voice.cli_mode import run_voice_mode

        printed: list[str] = []
        inputs = iter(["/voices", "/speak こんにちは", "/exit"])

        mock_session = MagicMock()
        mock_synthesis_service = MagicMock()
        mock_synthesis_service.get_readiness_status.return_value = {
            "ready": True,
            "primary_speaker": "冥鳴ひまり",
            "primary_style": "ノーマル",
            "attribution": "VOICEVOX:冥鳴ひまり",
        }
        mock_synthesis_service.speaker_manager.format_speakers_table.return_value = "Mock Speakers Table"
        mock_synthesis_service.synthesize_and_play.return_value = SynthesisResult(
            audio_data=np.zeros(24000, dtype=np.float32),
            duration_seconds=1.0,
            latency_seconds=0.45,
            attribution="VOICEVOX:冥鳴ひまり",
            success=True,
        )

        run_voice_mode(
            session_manager=mock_session,
            synthesis_service=mock_synthesis_service,
            print_fn=printed.append,
            input_fn=lambda _: next(inputs),
        )

        output = "\n".join(printed)
        assert "[Voice Mode Active]" in output
        assert "[TTS Ready: VOICEVOX Core" in output
        assert "Mock Speakers Table" in output
        assert "[VOICEVOX:冥鳴ひまり]" in output
        assert "[Exited Voice Mode]" in output
