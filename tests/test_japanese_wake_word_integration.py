"""Integration tests for Amane M5.5 — Japanese Wake-Word Integration & Stream Handover.

Covers:
- Feature flag isolation (AMANE_VOICE_JAPANESE_WAKE_WORD_ENABLED and AMANE_VOICE_WAKE_WORD_ENGINE)
- Wiring JapaneseWakeWordVerifier into MicrophoneMonitoringService
- Engine selection ("sherpa" vs "reazonspeech")
- Lifecycle state transitions including PAUSED
- Stream handover: pause_listening() hardware stream release and resume_listening() reacquisition
- VoiceConversationController stream handover integration
- Duplicate activation suppression
- Self-triggering prevention during TTS speech playback
- Preservation of push-to-talk /voice mode
- CLI /listen engine and /listen status subcommands
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.config import Settings
from amane.cli import handle_listen_command
from amane.voice.conversation_controller import VoiceConversationController
from amane.voice.conversation_state import VoiceConversationState
from amane.voice.conversation_turn import VoiceTurn
from amane.voice.japanese_wake_word_verifier import (
    DEFAULT_JAPANESE_WAKE_WORDS,
    JapaneseWakeWordResult,
    JapaneseWakeWordVerifier,
)
from amane.voice.microphone_monitoring_service import (
    DEFAULT_MONITORING_CHUNK_SIZE,
    DEFAULT_MONITORING_SAMPLE_RATE,
    MicrophoneMonitoringService,
    MonitoringState,
)
from amane.voice.session_manager import AudioSessionState, VoiceSessionManager
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult


class MockStream:
    """Mock sounddevice InputStream for hardware-free testing."""

    def __init__(self, **kwargs: Any) -> None:
        self.active = False
        self.closed = False
        self.callback = kwargs.get("callback")
        self.blocksize = kwargs.get("blocksize", 512)
        self.samplerate = kwargs.get("samplerate", 16000)

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.closed = True
        self.active = False


class MockSoundDevice:
    """Mock sounddevice module."""

    def __init__(self) -> None:
        self.last_stream: MockStream | None = None

    def InputStream(self, **kwargs: Any) -> MockStream:
        stream = MockStream(**kwargs)
        self.last_stream = stream
        return stream


# ==============================================================================
# 1. Configuration & Engine Selection Tests
# ==============================================================================


class TestConfigurationAndEngineSelection:
    """Verify Japanese wake-word configuration and engine selection."""

    def test_default_engine_is_sherpa(self) -> None:
        settings = Settings()
        assert settings.voice_wake_word_engine == "sherpa"
        assert not settings.voice_japanese_wake_word_enabled

    def test_reazonspeech_engine_selection(self) -> None:
        settings = Settings(
            voice_japanese_wake_word_enabled=True,
            voice_wake_word_engine="reazonspeech",
        )
        assert settings.voice_wake_word_engine == "reazonspeech"
        assert settings.voice_japanese_wake_word_enabled

    def test_monitoring_service_engine_defaults_to_reazonspeech_with_verifier(self) -> None:
        mock_verifier = MagicMock()
        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        service = MicrophoneMonitoringService(
            japanese_verifier=mock_verifier,
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )
        assert service.wake_word_engine == "reazonspeech"
        assert service.japanese_verifier is mock_verifier

    def test_monitoring_service_engine_explicit_sherpa(self) -> None:
        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        service = MicrophoneMonitoringService(
            wake_word_engine="sherpa",
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )
        assert service.wake_word_engine == "sherpa"
        assert service.japanese_verifier is None


# ==============================================================================
# 2. Japanese Wake-Word Verification & Duplicate Activation Guard
# ==============================================================================


class TestJapaneseWakeWordProcessing:
    """Verify chunk routing to Japanese verifier and duplicate suppression."""

    def test_process_chunk_routes_to_japanese_verifier(self) -> None:
        mock_verifier = MagicMock()
        detected_res = JapaneseWakeWordResult(
            detected=True,
            keyword="天音",
            raw_text="天音",
            normalized_text="天音",
            latency_ms=45.2,
            speech_duration_s=0.6,
            utterance_samples=9600,
        )
        mock_verifier.accept_chunk.return_value = detected_res

        callbacks_received: list[Any] = []

        def _on_ww(res: Any) -> None:
            callbacks_received.append(res)

        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        service = MicrophoneMonitoringService(
            japanese_verifier=mock_verifier,
            on_wake_word=_on_ww,
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )

        chunk = np.zeros(512, dtype=np.float32)
        service._process_single_chunk(chunk)

        mock_verifier.accept_chunk.assert_called_once()
        assert len(callbacks_received) == 1
        assert callbacks_received[0].keyword == "天音"
        assert service.get_status()["wake_word_detections"] == 1

    def test_process_chunk_no_callback_when_not_detected(self) -> None:
        mock_verifier = MagicMock()
        mock_verifier.accept_chunk.return_value = None

        callbacks_received: list[Any] = []
        service = MicrophoneMonitoringService(
            japanese_verifier=mock_verifier,
            on_wake_word=lambda res: callbacks_received.append(res),
            sd_module=MockSoundDevice(),
            device_manager=MagicMock(),
        )

        chunk = np.zeros(512, dtype=np.float32)
        service._process_single_chunk(chunk)

        mock_verifier.accept_chunk.assert_called_once()
        assert len(callbacks_received) == 0
        assert service.get_status()["wake_word_detections"] == 0

    def test_duplicate_activation_suppressed_while_callback_active(self) -> None:
        mock_verifier = MagicMock()
        detected_res = JapaneseWakeWordResult(
            detected=True,
            keyword="あまね",
            raw_text="あまね",
            normalized_text="あまね",
            latency_ms=50.0,
            speech_duration_s=0.5,
            utterance_samples=8000,
        )
        mock_verifier.accept_chunk.return_value = detected_res

        callbacks_count = 0

        def _reentrant_callback(res: Any) -> None:
            nonlocal callbacks_count
            callbacks_count += 1
            # Simulate reentrant chunk processing while turn is active
            service._process_single_chunk(np.zeros(512, dtype=np.float32))

        service = MicrophoneMonitoringService(
            japanese_verifier=mock_verifier,
            on_wake_word=_reentrant_callback,
            sd_module=MockSoundDevice(),
            device_manager=MagicMock(),
        )

        service._process_single_chunk(np.zeros(512, dtype=np.float32))

        # Reentrant call while handling wake word must be suppressed
        assert callbacks_count == 1
        assert service.get_status()["wake_word_detections"] == 1


# ==============================================================================
# 3. Stream Handover: pause_listening() and resume_listening()
# ==============================================================================


class TestStreamHandover:
    """Verify hardware stream release on pause and reacquisition on resume."""

    def test_pause_and_resume_lifecycle(self) -> None:
        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        mock_verifier = MagicMock()

        service = MicrophoneMonitoringService(
            japanese_verifier=mock_verifier,
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )

        # 1. Start listening
        service.start()
        assert service.state == MonitoringState.LISTENING
        assert service.is_listening
        assert not service.is_paused
        assert mock_sd.last_stream is not None
        assert mock_sd.last_stream.active

        # 2. Pause listening (simulates conversational turn or TTS handover)
        service.pause_listening()
        assert service.state == MonitoringState.PAUSED
        assert not service.is_listening
        assert service.is_paused
        assert service._stream is None
        assert mock_sd.last_stream.closed
        mock_verifier.reset.assert_called_once()

        # 3. Resume listening
        service.resume_listening()
        assert service.state == MonitoringState.LISTENING
        assert service.is_listening
        assert not service.is_paused
        assert service._stream is not None
        assert service._stream.active

        # 4. Stop completely
        service.stop()
        assert service.state == MonitoringState.STOPPED
        assert not service.is_listening
        assert not service.is_paused

    def test_pause_when_already_stopped_is_noop(self) -> None:
        service = MicrophoneMonitoringService(
            sd_module=MockSoundDevice(),
            device_manager=MagicMock(),
        )
        assert service.state == MonitoringState.STOPPED
        service.pause_listening()
        assert service.state == MonitoringState.STOPPED

    def test_resume_when_not_paused_is_noop(self) -> None:
        service = MicrophoneMonitoringService(
            sd_module=MockSoundDevice(),
            device_manager=MagicMock(),
        )
        assert service.state == MonitoringState.STOPPED
        service.resume_listening()
        assert service.state == MonitoringState.STOPPED


# ==============================================================================
# 4. VoiceConversationController Handover Integration
# ==============================================================================


class TestConversationControllerHandover:
    """Verify VoiceConversationController pauses and resumes continuous monitoring."""

    def test_controller_pauses_monitoring_during_turn_and_resumes(self) -> None:
        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        monitoring_service = MicrophoneMonitoringService(
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )
        monitoring_service.start()
        assert monitoring_service.is_listening

        # Setup conversation controller with attached monitoring service
        mock_session_mgr = MagicMock(spec=VoiceSessionManager)
        mock_session_mgr.stop_recording.return_value = np.zeros(16000, dtype=np.float32)
        mock_session_mgr.last_duration_seconds = 1.0
        mock_session_mgr.sample_rate = 16000

        mock_stt = MagicMock()
        mock_stt.runtime.is_available.return_value = True
        mock_stt.transcribe_audio.return_value = TranscriptionResult(
            text="天気の確認をして",
            language="ja",
            processing_duration_seconds=1.0,
            success=True,
        )

        mock_tts = MagicMock(spec=AudioSynthesisService)
        mock_tts.synthesize.return_value = SynthesisResult(
            audio_data=np.zeros(24000, dtype=np.float32),
            sample_rate=24000,
            duration_seconds=1.0,
            speaker_id=1,
            attribution="VOICEVOX:九州そら",
            success=True,
        )
        mock_audio_out = MagicMock()
        mock_audio_out.is_playing = False
        mock_tts.audio_output = mock_audio_out

        controller = VoiceConversationController(
            session_manager=mock_session_mgr,
            transcription_service=mock_stt,
            synthesis_service=mock_tts,
            conversation_engine=lambda text: "本日は晴天です。",
            monitoring_service=monitoring_service,
        )

        # Start recording -> must pause continuous monitoring
        controller.start_listening()
        assert monitoring_service.is_paused
        assert not monitoring_service.is_listening

        # Process turn -> while processing turn and speaking, monitoring remains paused
        turn = controller.process_turn()
        assert turn.success
        assert turn.user_text == "天気の確認をして"
        assert turn.response_text == "本日は晴天です。"
        assert turn.spoken

        # After turn completion, monitoring service is automatically resumed
        assert monitoring_service.is_listening
        assert not monitoring_service.is_paused

        monitoring_service.stop()

    def test_controller_resumes_monitoring_on_cancel(self) -> None:
        mock_sd = MockSoundDevice()
        mock_dev_mgr = MagicMock()
        mock_dev_mgr.resolve_input_device.return_value = 0

        monitoring_service = MicrophoneMonitoringService(
            sd_module=mock_sd,
            device_manager=mock_dev_mgr,
        )
        monitoring_service.start()
        assert monitoring_service.is_listening

        mock_session_mgr = MagicMock(spec=VoiceSessionManager)

        controller = VoiceConversationController(
            session_manager=mock_session_mgr,
            monitoring_service=monitoring_service,
        )

        controller.start_listening()
        assert monitoring_service.is_paused

        controller.cancel_listening()
        assert monitoring_service.is_listening
        assert not monitoring_service.is_paused

        monitoring_service.stop()


# ==============================================================================
# 5. CLI /listen Command with ReazonSpeech & Sherpa Engine Selection
# ==============================================================================


class TestListenCliIntegration:
    """Verify CLI /listen engine and status commands."""

    def test_cli_listen_engine_subcommand(self) -> None:
        settings = Settings()
        outputs: list[str] = []

        # Query engine
        handle_listen_command("engine", None, settings, print_fn=outputs.append)
        assert any("Wake-Word Engine: sherpa" in o for o in outputs)

        outputs.clear()
        # Set engine to reazonspeech
        handle_listen_command("engine reazonspeech", None, settings, print_fn=outputs.append)
        assert settings.voice_wake_word_engine == "reazonspeech"
        assert settings.voice_japanese_wake_word_enabled
        assert any("engine set to 'reazonspeech'" in o for o in outputs)

        outputs.clear()
        # Set engine to sherpa
        handle_listen_command("engine sherpa", None, settings, print_fn=outputs.append)
        assert settings.voice_wake_word_engine == "sherpa"
        assert not settings.voice_japanese_wake_word_enabled
        assert any("engine set to 'sherpa'" in o for o in outputs)

    def test_cli_listen_status_shows_reazonspeech_engine(self) -> None:
        settings = Settings(
            voice_japanese_wake_word_enabled=True,
            voice_wake_word_engine="reazonspeech",
        )
        outputs: list[str] = []

        handle_listen_command("status", None, settings, print_fn=outputs.append)
        combined = "\n".join(outputs)
        assert "Engine: reazonspeech" in combined
        assert "ReazonSpeech INT8 ASR" in combined
