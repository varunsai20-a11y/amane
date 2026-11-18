"""Physical acceptance testing suite for Amane voice pipeline (Tests A - F).

Validates end-to-end voice operations against real installed models and hardware abstractions:
- Test A: English voice turn processing and VOICEVOX TTS bypass.
- Test B: Native Japanese audio synthesis and whisper.cpp transcription (no CP1252 decoding error).
- Test C: Runtime STT language selection (/lang commands).
- Test D: Japanese conversational TTS synthesis and attribution.
- Test E: Two consecutive recordings duration reporting (>0.0s, distinct).
- Test F: Standalone CLI (amane --voice) initialization and service wiring.
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from amane.config import Settings
from amane.voice.audio_input import AudioInput
from amane.voice.audio_output import AudioOutput
from amane.voice.cli_mode import run_voice_mode
from amane.voice.conversation_controller import VoiceConversationController
from amane.voice.language_detector import is_synthesizable_by_voicevox
from amane.voice.session_manager import VoiceSessionManager
from amane.voice.stt_model_manager import STTModelManager
from amane.voice.stt_runtime import WhisperCppRuntime
from amane.voice.synthesis_service import AudioSynthesisService
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult
from amane.voice.tts_model_manager import TTSModelManager
from amane.voice.tts_runtime import VoicevoxRuntime
from amane.voice.tts_speaker_manager import VoicevoxSpeakerManager


class TestPhysicalVoiceAcceptance:
    @pytest.fixture
    def settings(self) -> Settings:
        return Settings.from_env()

    @pytest.fixture
    def stt_service(self, settings: Settings) -> AudioTranscriptionService:
        runtime = WhisperCppRuntime()
        model_mgr = STTModelManager(models_dir=settings.voice_stt_model_dir)
        return AudioTranscriptionService(
            runtime=runtime,
            model_manager=model_mgr,
            model_name=settings.voice_stt_model,
            language="auto",
            cpu_threads=settings.voice_stt_cpu_threads,
            timeout_seconds=settings.voice_stt_timeout_seconds,
        )

    @pytest.fixture
    def synthesis_service(self, settings: Settings) -> AudioSynthesisService:
        tts_model_mgr = TTSModelManager(base_dir=settings.voice_tts_dir)
        tts_runtime = VoicevoxRuntime(model_manager=tts_model_mgr)
        tts_speaker_mgr = VoicevoxSpeakerManager()
        mock_output = MagicMock(spec=AudioOutput)
        mock_output.is_playing = False
        return AudioSynthesisService(
            runtime=tts_runtime,
            speaker_manager=tts_speaker_mgr,
            audio_output=mock_output,
            default_speaker_id=settings.voice_tts_speaker_id,
            default_speed=settings.voice_tts_speed,
            default_volume=settings.voice_tts_volume,
        )

    def test_acceptance_test_b_japanese_audio_transcription(
        self,
        stt_service: AudioTranscriptionService,
        synthesis_service: AudioSynthesisService,
    ) -> None:
        """Test B: Native Japanese audio via VOICEVOX transcribed by whisper.cpp without CP1252 error."""
        assert stt_service.is_ready(), "STT service must be ready"
        assert synthesis_service.get_readiness_status()["ready"] is True, "TTS service must be ready"

        # 1. Synthesize Japanese phrase using VOICEVOX Core
        synth_res = synthesis_service.synthesize("こんにちは。天音です。")
        assert synth_res.success is True
        assert synth_res.audio_data is not None and len(synth_res.audio_data) > 0

        # 2. Transcribe with auto language detection
        stt_service.set_language("auto")
        t0 = time.perf_counter()
        res_auto = stt_service.transcribe_audio(
            synth_res.audio_data, sample_rate=synth_res.sample_rate
        )
        dur_auto = time.perf_counter() - t0

        assert res_auto.success is True, f"Auto STT failed: {res_auto.error_message}"
        assert res_auto.has_speech is True
        assert len(res_auto.text.strip()) > 0

        # 3. Transcribe with forced 'ja'
        stt_service.set_language("ja")
        t0 = time.perf_counter()
        res_ja = stt_service.transcribe_audio(
            synth_res.audio_data, sample_rate=synth_res.sample_rate
        )
        dur_ja = time.perf_counter() - t0

        assert res_ja.success is True, f"Forced ja STT failed: {res_ja.error_message}"
        assert res_ja.language == "ja"
        assert len(res_ja.text.strip()) > 0

    def test_acceptance_test_c_runtime_language_selection(
        self,
        stt_service: AudioTranscriptionService,
    ) -> None:
        """Test C: Runtime /lang selection in voice mode."""
        mock_session = MagicMock()
        mock_session.last_recording = None
        mock_session.last_duration_seconds = 0.0

        inputs = iter([
            "/lang",
            "/lang ja",
            "/lang",
            "/lang auto",
            "/lang en",
            "/lang xyz",
            "/exit",
        ])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=mock_session,
            transcription_service=stt_service,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[Current STT language: ja" in text or "[Current STT language: auto" in text
        assert "[STT language set to: ja (Japanese)]" in text
        assert "[STT language set to: auto (Auto-detect)]" in text
        assert "[STT language set to: en (English)]" in text
        assert "[Invalid language 'xyz'. Supported: auto, ja, en]" in text

    def test_acceptance_test_e_two_consecutive_recordings_duration(self) -> None:
        """Test E: Two consecutive recordings report actual durations (>0.0s, distinct)."""
        mock_session = MagicMock()
        durations = [2.7, 1.4]
        mock_session.last_duration_seconds = 0.0
        mock_session.sample_rate = 16000

        def _mock_stop() -> np.ndarray:
            dur = durations.pop(0)
            mock_session.last_duration_seconds = dur
            return np.zeros(int(16000 * dur), dtype=np.float32)

        mock_session.stop_recording.side_effect = _mock_stop

        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.get_readiness_status.return_value = {
            "ready": True, "model_name": "ggml-base", "cpu_threads": 6, "language": "auto"
        }
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="Testing duration reporting", language="en", success=True
        )

        ctrl = VoiceConversationController(
            session_manager=mock_session,
            transcription_service=mock_stt,
            conversation_engine=lambda prompt: "Hello!",
            auto_speak=False,
        )

        inputs = iter(["", "", "", "", "/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=mock_session,
            controller=ctrl,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[Audio captured: 2.7 seconds]" in text
        assert "[Audio captured: 1.4 seconds]" in text
        assert "[Audio captured: 0.0 seconds]" not in text

    def test_acceptance_test_a_english_voice_turn_tts_skip(
        self,
        synthesis_service: AudioSynthesisService,
    ) -> None:
        """Test A: English voice turn responds with persona and bypasses VOICEVOX TTS."""
        mock_session = MagicMock()
        mock_session.sample_rate = 16000
        mock_session.last_duration_seconds = 1.0

        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="What is the weather today?", language="en", success=True
        )

        ctrl = VoiceConversationController(
            session_manager=mock_session,
            transcription_service=mock_stt,
            synthesis_service=synthesis_service,
            conversation_engine=lambda prompt: "The weather today in Tokyo is cloudy and 18 degrees Celsius.",
            auto_speak=True,
        )

        ctrl.start_listening()
        turn = ctrl.process_turn(audio_data=np.zeros(16000, dtype=np.float32))

        assert turn.success is True
        assert turn.detected_language == "en"
        assert "cloudy" in turn.response_text
        assert turn.spoken is False  # English responses must NOT be forced into VOICEVOX
        assert ctrl.state.value == "IDLE"

    def test_acceptance_test_d_japanese_conversational_tts(
        self,
        synthesis_service: AudioSynthesisService,
    ) -> None:
        """Test D: Japanese conversational response synthesizes with VOICEVOX and outputs audio."""
        ja_text = "こんにちは。天音です。本日もお手伝いさせていただきます。"
        assert is_synthesizable_by_voicevox(ja_text) is True

        synth_res = synthesis_service.synthesize(ja_text)
        assert synth_res.success is True
        assert synth_res.duration_seconds > 0.5
        assert synth_res.attribution == "VOICEVOX:冥鳴ひまり"

    def test_acceptance_test_f_standalone_voice_cli_wiring(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """Test F: Standalone CLI (amane --voice) wires STT, TTS, and conversation engine."""
        from amane.cli import main
        from amane.storage.db import connect_db

        settings = Settings(
            voice_enabled=True,
            voice_stt_enabled=True,
            voice_tts_enabled=True,
            voice_conversation_enabled=True,
        )
        monkeypatch.setattr("amane.cli.Settings.from_env", lambda: settings)
        test_db = tmp_path / "acceptance_test.db"
        monkeypatch.setattr("amane.cli.connect_db", lambda: connect_db(test_db))

        captured_kwargs: dict[str, Any] = {}

        def _mock_run_voice(**kwargs: Any) -> None:
            nonlocal captured_kwargs
            captured_kwargs = kwargs

        monkeypatch.setattr("amane.cli.run_voice_mode", _mock_run_voice)

        exit_code = main(["--voice"])
        assert exit_code == 0
        assert captured_kwargs.get("transcription_service") is not None
        assert captured_kwargs.get("synthesis_service") is not None
        assert captured_kwargs.get("conversation_engine") is not None
        assert callable(captured_kwargs.get("conversation_engine"))
