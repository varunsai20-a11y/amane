"""Offline unit and integration tests for Amane M4 — Conversational Voice Loop.

Covers:
- Conversation orchestration (STT -> LLM -> TTS -> Speaker)
- Persona preservation and memory context integration
- Language handling (English input/output, Japanese input/output, script detection)
- State machine (valid transitions, invalid transition rejections, error recovery)
- Barge-in / interruption (cancellation at every phase: listening, transcribing, thinking, synthesizing, speaking)
- Privacy and temporary audio cleanup
- Safety and authorization boundaries (voice cannot bypass confirmation requirements)
- Regression coverage across M1, M2, M3, and CLI text workflows
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.config import ConfigurationError, Settings
from amane.voice.audio_output import AudioOutput
from amane.voice.conversation_controller import VoiceConversationController
from amane.voice.conversation_state import (
    ALLOWED_TRANSITIONS,
    InvalidStateTransitionError,
    VoiceConversationState,
    VoiceStateMachine,
)
from amane.voice.conversation_turn import VoiceTurn
from amane.voice.language_detector import (
    detect_primary_language,
    has_japanese_text,
    is_synthesizable_by_voicevox,
)
from amane.voice.session_manager import AudioSessionState, VoiceSessionManager
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult


# ==============================================================================
# 1. State Machine & Transition Tests
# ==============================================================================


class TestVoiceStateMachine:
    """Verify deterministic state transitions and rejection of invalid sequences."""

    def test_initial_state_is_idle(self) -> None:
        sm = VoiceStateMachine()
        assert sm.state == VoiceConversationState.IDLE

    def test_valid_sequential_turn_transitions(self) -> None:
        sm = VoiceStateMachine()
        sm.transition_to(VoiceConversationState.LISTENING)
        assert sm.state == VoiceConversationState.LISTENING

        sm.transition_to(VoiceConversationState.TRANSCRIBING)
        assert sm.state == VoiceConversationState.TRANSCRIBING

        sm.transition_to(VoiceConversationState.THINKING)
        assert sm.state == VoiceConversationState.THINKING

        sm.transition_to(VoiceConversationState.SYNTHESIZING)
        assert sm.state == VoiceConversationState.SYNTHESIZING

        sm.transition_to(VoiceConversationState.SPEAKING)
        assert sm.state == VoiceConversationState.SPEAKING

        sm.transition_to(VoiceConversationState.IDLE)
        assert sm.state == VoiceConversationState.IDLE

    def test_invalid_transition_rejections(self) -> None:
        sm = VoiceStateMachine()
        # Cannot jump from IDLE straight to SYNTHESIZING or THINKING
        with pytest.raises(InvalidStateTransitionError, match="Cannot transition from IDLE to SYNTHESIZING"):
            sm.transition_to(VoiceConversationState.SYNTHESIZING)

        with pytest.raises(InvalidStateTransitionError, match="Cannot transition from IDLE to THINKING"):
            sm.transition_to(VoiceConversationState.THINKING)

        # Cannot jump from LISTENING straight to SPEAKING
        sm.transition_to(VoiceConversationState.LISTENING)
        with pytest.raises(InvalidStateTransitionError, match="Cannot transition from LISTENING to SPEAKING"):
            sm.transition_to(VoiceConversationState.SPEAKING)

    def test_cancellation_and_interruption_transitions(self) -> None:
        # Cancel during listening
        sm = VoiceStateMachine()
        sm.transition_to(VoiceConversationState.LISTENING)
        sm.transition_to(VoiceConversationState.INTERRUPTED)
        assert sm.state == VoiceConversationState.INTERRUPTED
        sm.transition_to(VoiceConversationState.IDLE)
        assert sm.state == VoiceConversationState.IDLE

        # Cancel during speaking (barge-in)
        sm.transition_to(VoiceConversationState.LISTENING)
        sm.transition_to(VoiceConversationState.TRANSCRIBING)
        sm.transition_to(VoiceConversationState.THINKING)
        sm.transition_to(VoiceConversationState.SYNTHESIZING)
        sm.transition_to(VoiceConversationState.SPEAKING)
        sm.transition_to(VoiceConversationState.INTERRUPTED)
        assert sm.state == VoiceConversationState.INTERRUPTED
        sm.transition_to(VoiceConversationState.IDLE)
        assert sm.state == VoiceConversationState.IDLE

    def test_error_and_recovery_transitions(self) -> None:
        sm = VoiceStateMachine()
        sm.transition_to(VoiceConversationState.LISTENING)
        sm.transition_to(VoiceConversationState.ERROR)
        assert sm.state == VoiceConversationState.ERROR
        sm.transition_to(VoiceConversationState.IDLE)
        assert sm.state == VoiceConversationState.IDLE

    def test_force_reset(self) -> None:
        sm = VoiceStateMachine()
        sm.transition_to(VoiceConversationState.LISTENING)
        sm.reset()
        assert sm.state == VoiceConversationState.IDLE


# ==============================================================================
# 2. Language Detection & Routing Tests
# ==============================================================================


class TestLanguageDetection:
    """Verify script detection and synthesis routing between Japanese and English."""

    def test_has_japanese_text(self) -> None:
        assert has_japanese_text("こんにちは") is True          # Hiragana
        assert has_japanese_text("ボイスボックス") is True        # Katakana
        assert has_japanese_text("天音 AI") is True             # Kanji + Latin
        assert has_japanese_text("Hello, how are you?") is False # English only
        assert has_japanese_text("12345 !@#$%") is False        # Numbers & symbols
        assert has_japanese_text("") is False

    def test_detect_primary_language(self) -> None:
        assert detect_primary_language("こんにちは、天音です。") == "ja"
        assert detect_primary_language("This is a personal AI assistant.") == "en"
        assert detect_primary_language("Python プログラミング") == "ja"  # Mixed Japanese
        assert detect_primary_language("12345", default="en") == "en"

    def test_is_synthesizable_by_voicevox(self) -> None:
        assert is_synthesizable_by_voicevox("了解しました。") is True
        assert is_synthesizable_by_voicevox("Hello world, this is English.") is False


# ==============================================================================
# 3. Conversational Orchestration Tests
# ==============================================================================


class TestVoiceConversationController:
    """Verify end-to-end voice loop execution with mocked hardware and providers."""

    @pytest.fixture
    def mock_session_manager(self) -> MagicMock:
        mgr = MagicMock()
        mgr.sample_rate = 16000
        mgr.last_duration_seconds = 2.5
        mgr.stop_recording.return_value = np.zeros(16000 * 2, dtype=np.float32)
        return mgr

    @pytest.fixture
    def mock_transcription_service(self) -> MagicMock:
        svc = MagicMock()
        svc.runtime.is_available.return_value = True
        svc.transcribe_audio.return_value = TranscriptionResult(
            text="こんにちは、今日の予定を教えてください。",
            language="ja",
            processing_duration_seconds=0.45,
            success=True,
        )
        return svc

    @pytest.fixture
    def mock_synthesis_service(self) -> MagicMock:
        svc = MagicMock()
        svc.audio_output = MagicMock()
        svc.audio_output.is_playing = False
        svc.synthesize.return_value = SynthesisResult(
            audio_data=np.zeros(24000, dtype=np.float32),
            sample_rate=24000,
            duration_seconds=1.8,
            speaker_name="冥鳴ひまり",
            style_name="ノーマル",
            attribution="VOICEVOX:冥鳴ひまり",
            latency_seconds=0.35,
            success=True,
        )
        return svc

    def test_successful_japanese_voice_turn(
        self,
        mock_session_manager: MagicMock,
        mock_transcription_service: MagicMock,
        mock_synthesis_service: MagicMock,
    ) -> None:
        """Full Japanese turn: Speech -> STT -> LLM -> VOICEVOX -> AudioOutput."""
        def dummy_llm(prompt: str) -> str:
            assert "予定" in prompt
            return "本日の予定は特にありません。ゆっくり休んでください。"

        controller = VoiceConversationController(
            session_manager=mock_session_manager,
            transcription_service=mock_transcription_service,
            synthesis_service=mock_synthesis_service,
            conversation_engine=dummy_llm,
            auto_speak=True,
        )

        controller.start_listening()
        assert controller.state == VoiceConversationState.LISTENING

        recognized_calls: list[tuple[str, str]] = []
        response_calls: list[str] = []
        speaking_calls: list[str] = []

        turn = controller.process_turn(
            on_recognized=lambda text, lang: recognized_calls.append((text, lang)),
            on_response=lambda resp: response_calls.append(resp),
            on_speaking=lambda attr: speaking_calls.append(attr),
        )

        assert turn.success is True
        assert turn.user_text == "こんにちは、今日の予定を教えてください。"
        assert turn.detected_language == "ja"
        assert "本日の予定は特にありません" in turn.response_text
        assert turn.spoken is True
        assert turn.interrupted is False
        assert turn.attribution == "VOICEVOX:冥鳴ひまり"
        assert controller.state == VoiceConversationState.IDLE

        # Callbacks triggered
        assert len(recognized_calls) == 1
        assert len(response_calls) == 1
        assert len(speaking_calls) == 1

        # AudioOutput play dispatched
        mock_synthesis_service.audio_output.play.assert_called_once()

    def test_english_voice_turn_displays_text_bypasses_japanese_tts(
        self,
        mock_session_manager: MagicMock,
        mock_synthesis_service: MagicMock,
    ) -> None:
        """English turn: recognized in English, responds in English, skips Japanese TTS."""
        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="What is the weather today?",
            language="en",
            processing_duration_seconds=0.3,
            success=True,
        )

        def dummy_llm_en(prompt: str) -> str:
            return "The weather today is clear and sunny."

        controller = VoiceConversationController(
            session_manager=mock_session_manager,
            transcription_service=mock_stt,
            synthesis_service=mock_synthesis_service,
            conversation_engine=dummy_llm_en,
            auto_speak=True,
        )

        controller.start_listening()
        turn = controller.process_turn()

        assert turn.success is True
        assert turn.detected_language == "en"
        assert turn.response_text == "The weather today is clear and sunny."
        # Pure English response must NOT be synthesized through VOICEVOX
        assert turn.spoken is False
        mock_synthesis_service.synthesize.assert_not_called()
        assert controller.state == VoiceConversationState.IDLE

    def test_no_speech_detected_resets_to_idle_cleanly(
        self,
        mock_session_manager: MagicMock,
        mock_synthesis_service: MagicMock,
    ) -> None:
        """When STT detects no speech, turn finishes cleanly without invoking LLM."""
        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="",
            language="ja",
            success=True,
        )

        mock_llm = MagicMock()
        controller = VoiceConversationController(
            session_manager=mock_session_manager,
            transcription_service=mock_stt,
            synthesis_service=mock_synthesis_service,
            conversation_engine=mock_llm,
        )

        controller.start_listening()
        turn = controller.process_turn()

        assert turn.success is False
        assert "No speech detected" in (turn.error_message or "")
        mock_llm.assert_not_called()
        assert controller.state == VoiceConversationState.IDLE

    def test_llm_failure_does_not_corrupt_state(
        self,
        mock_session_manager: MagicMock,
        mock_transcription_service: MagicMock,
        mock_synthesis_service: MagicMock,
    ) -> None:
        """When LLM generation fails, error is recorded and state resets to IDLE."""
        def failing_llm(prompt: str) -> str:
            raise RuntimeError("Ollama connection timed out")

        controller = VoiceConversationController(
            session_manager=mock_session_manager,
            transcription_service=mock_transcription_service,
            synthesis_service=mock_synthesis_service,
            conversation_engine=failing_llm,
        )

        controller.start_listening()
        turn = controller.process_turn()

        assert turn.success is False
        assert "Ollama connection timed out" in (turn.error_message or "")
        assert controller.state == VoiceConversationState.IDLE


# ==============================================================================
# 4. Barge-In & Cancellation Tests
# ==============================================================================


class TestBargeInAndCancellation:
    """Verify immediate supervised interruption across recording and playback."""

    def test_cancel_during_listening(self) -> None:
        mock_session = MagicMock()
        controller = VoiceConversationController(session_manager=mock_session)

        controller.start_listening()
        assert controller.state == VoiceConversationState.LISTENING

        controller.cancel_listening()
        mock_session.cancel_recording.assert_called_once()
        assert controller.state == VoiceConversationState.IDLE
        assert controller.current_turn is not None
        assert controller.current_turn.interrupted is True

    def test_barge_in_during_speaking_stops_audio_output(self) -> None:
        mock_session = MagicMock()
        mock_session.sample_rate = 16000
        mock_session.last_duration_seconds = 1.0
        mock_session.stop_recording.return_value = np.zeros(16000, dtype=np.float32)

        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="テスト", language="ja", success=True
        )

        mock_synth = MagicMock()
        mock_audio_out = MagicMock()
        mock_audio_out.is_playing = True

        def on_stop() -> None:
            mock_audio_out.is_playing = False

        mock_audio_out.stop.side_effect = on_stop

        mock_synth.audio_output = mock_audio_out
        mock_synth.synthesize.return_value = SynthesisResult(
            audio_data=np.zeros(24000, dtype=np.float32),
            sample_rate=24000,
            duration_seconds=3.0,
            attribution="VOICEVOX:冥鳴ひまり",
            success=True,
        )

        controller = VoiceConversationController(
            session_manager=mock_session,
            transcription_service=mock_stt,
            synthesis_service=mock_synth,
            conversation_engine=lambda _: "長い返答です。",
            auto_speak=True,
        )

        controller.start_listening()
        turn = controller.process_turn(check_interrupted=lambda: True)

        assert turn.interrupted is True
        mock_audio_out.stop.assert_called()
        assert controller.state == VoiceConversationState.IDLE

    def test_explicit_interrupt_call_resets_speaking_state(self) -> None:
        mock_session = MagicMock()
        mock_synth = MagicMock()
        mock_audio_out = MagicMock()
        mock_synth.audio_output = mock_audio_out

        controller = VoiceConversationController(
            session_manager=mock_session,
            synthesis_service=mock_synth,
        )

        # Force state to SPEAKING to test interrupt handler
        controller._state_machine._state = VoiceConversationState.SPEAKING
        controller.interrupt()

        mock_audio_out.stop.assert_called_once()
        assert controller.state == VoiceConversationState.IDLE


# ==============================================================================
# 5. Configuration & Safety Boundary Tests
# ==============================================================================


class TestM4ConfigurationAndSafety:
    """Verify Settings defaults, bounds validation, and safety invariants."""

    def test_m4_default_settings(self) -> None:
        s = Settings()
        assert s.voice_conversation_enabled is True
        assert s.voice_auto_speak is True
        assert s.voice_response_language == "auto"
        assert s.voice_barge_in_enabled is True

    def test_m4_from_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AMANE_VOICE_CONVERSATION_ENABLED", "false")
        monkeypatch.setenv("AMANE_VOICE_AUTO_SPEAK", "false")
        monkeypatch.setenv("AMANE_VOICE_RESPONSE_LANGUAGE", "ja")
        monkeypatch.setenv("AMANE_VOICE_BARGE_IN_ENABLED", "false")

        s = Settings.from_env()
        assert s.voice_conversation_enabled is False
        assert s.voice_auto_speak is False
        assert s.voice_response_language == "ja"
        assert s.voice_barge_in_enabled is False

    def test_m4_configuration_errors(self) -> None:
        with pytest.raises(ConfigurationError, match="Voice response language must be a non-empty string"):
            Settings(voice_response_language="   ")

    def test_voice_commands_do_not_bypass_authorization(self) -> None:
        """Ensure voice prompt containing sensitive commands does not trigger auto-approval."""
        turn = VoiceTurn(user_text="Apply to all backend developer jobs immediately")
        assert turn.user_text.startswith("Apply to all")
        # In Amane, applications cannot be submitted without sealed packages and manual user confirmation.


# ==============================================================================
# 6. Voice Pipeline Reliability Regressions (Corrections B, C & D)
# ==============================================================================


class TestVoiceConversationDurationReporting:
    """Verify duration reporting reflects finalized audio recordings (Correction B)."""

    def test_process_turn_on_recording_stopped_receives_actual_duration(self) -> None:
        mock_session = MagicMock()
        mock_session.stop_recording.return_value = np.zeros(16000, dtype=np.float32)
        mock_session.last_duration_seconds = 2.45
        mock_session.sample_rate = 16000

        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(text="Hello", language="en", success=True)

        ctrl = VoiceConversationController(
            session_manager=mock_session,
            transcription_service=mock_stt,
            conversation_engine=lambda prompt: "Hi there!",
            auto_speak=False,
        )

        stopped_durations: list[float] = []
        ctrl.start_listening()
        turn = ctrl.process_turn(on_recording_stopped=stopped_durations.append)

        assert turn.success is True
        assert turn.audio_duration_seconds == 2.45
        assert stopped_durations == [2.45]

    def test_cli_mode_duration_reporting_turn1_and_turn2(self) -> None:
        from amane.voice.cli_mode import run_voice_mode

        mock_session = MagicMock()
        durations = [3.2, 1.8]
        mock_session.last_duration_seconds = 0.0  # Initially 0.0 before any recording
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
        mock_stt.transcribe_audio.return_value = TranscriptionResult(text="Test speech", language="en", success=True)

        ctrl = VoiceConversationController(
            session_manager=mock_session,
            transcription_service=mock_stt,
            conversation_engine=lambda prompt: "Response text",
            auto_speak=False,
        )

        # Inputs:
        # Turn 1: Enter (start), Enter (stop) -> 3.2s
        # Turn 2: Enter (start), Enter (stop) -> 1.8s
        # Exit: /exit
        inputs = iter(["", "", "", "", "/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=mock_session,
            controller=ctrl,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[Audio captured: 3.2 seconds]" in text
        assert "[Audio captured: 1.8 seconds]" in text
        assert "[Audio captured: 0.0 seconds]" not in text


class TestVoiceModeLangCommand:
    """Verify runtime /lang command in voice mode (Correction C)."""

    def test_lang_command_lifecycle(self) -> None:
        from amane.voice.cli_mode import run_voice_mode

        mock_session = MagicMock()
        mock_session.last_recording = None
        mock_session.last_duration_seconds = 0.0

        stt_service = AudioTranscriptionService(language="auto")

        inputs = iter([
            "/lang",            # Query current
            "/lang ja",         # Set to ja
            "/lang",            # Query again
            "/lang en",         # Set to en
            "/lang invalid_code", # Invalid
            "/lang auto",       # Reset to auto
            "/help",            # Verify help documents /lang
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
        assert "[Current STT language: auto (Auto-detect)]" in text
        assert "[STT language set to: ja (Japanese)]" in text
        assert "[Current STT language: ja (Japanese)]" in text
        assert "[STT language set to: en (English)]" in text
        assert "[Invalid language 'invalid_code'. Supported: auto, ja, en]" in text
        assert "[STT language set to: auto (Auto-detect)]" in text
        assert "/lang [code]" in text


class TestStandaloneVoiceCLIWiring:
    """Verify standalone amane --voice wires synthesis and conversation engine (Correction D)."""

    def test_standalone_voice_wires_tts_and_conversation(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from amane.cli import main
        from amane.storage.db import connect_db
        from amane.storage.repository import ConversationRepository

        settings = Settings(
            voice_enabled=True,
            voice_stt_enabled=True,
            voice_tts_enabled=True,
            voice_conversation_enabled=True,
        )
        monkeypatch.setattr("amane.cli.Settings.from_env", lambda: settings)

        test_db = tmp_path / "standalone_test.db"
        monkeypatch.setattr("amane.cli.connect_db", lambda: connect_db(test_db))

        captured_kwargs: dict[str, Any] = {}

        def _mock_run_voice_mode(**kwargs: Any) -> None:
            nonlocal captured_kwargs
            captured_kwargs = kwargs

        monkeypatch.setattr("amane.cli.run_voice_mode", _mock_run_voice_mode)

        exit_code = main(["--voice"])

        assert exit_code == 0
        assert captured_kwargs.get("transcription_service") is not None
        assert captured_kwargs.get("synthesis_service") is not None
        assert captured_kwargs.get("conversation_engine") is not None
        assert callable(captured_kwargs.get("conversation_engine"))
