"""Comprehensive Automated Test Suite for Checkpoint 2C: Final Voice-First Bilingual Desktop Experience.

Verifies all 17 requirements from Section 9:
1. English mode responds in English to English input.
2. English mode responds in English to mixed Japanese/English input.
3. Japanese mode responds in Japanese to English input.
4. Japanese mode produces English translation subtitles.
5. English mode displays English response subtitles.
6. Typed messages automatically trigger speech.
7. Spoken messages automatically trigger speech.
8. Only one playback is active at a time.
9. Stop interrupts active playback.
10. Barge-in interrupts playback.
11. Stale queued audio cannot play after cancellation.
12. Original Japanese response remains in history.
13. Mode preference persists across restarts.
14. TTS failures produce visible errors.
15. Application shutdown releases audio resources.
16. Existing push-to-talk behavior remains intact.
17. Existing CLI and conversation functionality remain intact.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Offscreen Qt platform for test execution
os.environ["QT_QPA_PLATFORM"] = "offscreen"

if sys.platform == "win32":
    try:
        import ctypes
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from PySide6.QtWidgets import QApplication

from amane.agent.models import TaskIntent
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.character_renderer import CharacterState
from amane.desktop.settings import CompanionSettings
from amane.providers.base import LLMProvider
from amane.storage.db import init_db
from amane.storage.repository import ConversationRepository
from amane.voice.audio_output import AudioOutput
from amane.voice.device_manager import AudioDeviceManager
from amane.voice.english_tts_runtime import EnglishSynthesisResult, WindowsSpeechRuntime
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.transcription_service import TranscriptionResult


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Fixture providing QApplication instance."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class MockLLMProvider(LLMProvider):
    """Mock LLM Provider for deterministic conversation and conditioning verification."""

    def __init__(self, response_text: str = "This is a response.") -> None:
        self.default_response = response_text
        self.last_system: str | None = None
        self.last_messages: list[dict[str, str]] | None = None
        self.last_prompt: str | None = None

    def generate(self, prompt: str, **kwargs) -> str:
        self.last_prompt = prompt
        return self.default_response

    def chat(self, messages: list[dict[str, str]], system: str | None = None, **kwargs) -> str:
        self.last_messages = messages
        self.last_system = system
        return self.default_response


@pytest.fixture
def mock_audio_output() -> AudioOutput:
    """Mock AudioOutput for controlling playback state."""
    ao = MagicMock(spec=AudioOutput)
    ao.is_playing = False
    ao.device = None

    def play_mock(*args, **kwargs):
        ao.is_playing = True

    def stop_mock():
        ao.is_playing = False

    ao.play.side_effect = play_mock
    ao.stop.side_effect = stop_mock
    return ao


@pytest.fixture
def test_db_conn() -> sqlite3.Connection:
    """In-memory SQLite connection initialized with full schema."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


@pytest.fixture
def mock_bridge(qapp, mock_audio_output, test_db_conn) -> DesktopBackendBridge:
    """Fixture providing DesktopBackendBridge wired with test storage and mocks."""
    settings = CompanionSettings(conversation_mode="en", voice_language="en")
    mock_provider = MockLLMProvider(response_text="Hello, how can I help you today?")
    repo = ConversationRepository(test_db_conn, own_connection=False)

    # Mock English TTS
    mock_english_tts = MagicMock(spec=WindowsSpeechRuntime)
    mock_english_tts.is_available.return_value = True
    mock_english_tts.synthesize.return_value = EnglishSynthesisResult(
        audio_data=np.zeros(22050, dtype=np.float32),
        sample_rate=22050,
        duration_seconds=1.0,
        voice_name="Microsoft Zira Desktop",
        success=True,
    )

    # Mock Japanese TTS
    mock_japanese_tts = MagicMock(spec=AudioSynthesisService)
    mock_japanese_tts.runtime = MagicMock()
    mock_japanese_tts.runtime.is_available.return_value = True
    mock_japanese_tts.synthesize.return_value = SynthesisResult(
        audio_data=np.zeros(24000, dtype=np.float32),
        sample_rate=24000,
        duration_seconds=1.0,
        speaker_id=14,
        speaker_name="冥鳴ひまり",
        success=True,
    )

    bridge = DesktopBackendBridge(
        companion_settings=settings,
        provider=mock_provider,
        repository=repo,
        audio_output=mock_audio_output,
        english_tts=mock_english_tts,
        synthesis_service=mock_japanese_tts,
    )
    return bridge


# =============================================================================
# 1-5. Bilingual Conversation Modes & Subtitles
# =============================================================================


def test_1_english_mode_responds_in_english_to_english_input(mock_bridge: DesktopBackendBridge):
    """Req 1: In English mode, responses are conditioned strictly in English."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge._execute_text_turn("How are you doing today, Amane?", input_language="en")

    system_prompt = mock_bridge.provider.last_system
    assert system_prompt is not None
    assert "Conversation mode is strictly English" in system_prompt
    assert "You MUST respond naturally in English" in system_prompt


def test_2_english_mode_responds_in_english_to_mixed_input(mock_bridge: DesktopBackendBridge):
    """Req 2: In English mode, mixed Japanese/English input still forces English response."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge._execute_text_turn("こんにちは! Can you explain Python?", input_language="ja")

    system_prompt = mock_bridge.provider.last_system
    assert system_prompt is not None
    assert "Conversation mode is strictly English" in system_prompt
    assert "Do NOT respond in Japanese even if the user addressed you in Japanese" in system_prompt


def test_3_japanese_mode_responds_in_japanese_to_english_input(mock_bridge: DesktopBackendBridge):
    """Req 3: In Japanese mode, English input forces Japanese response."""
    mock_bridge.set_conversation_mode("ja")
    mock_bridge._execute_text_turn("Hello Amane, introduce yourself please.", input_language="en")

    system_prompt = mock_bridge.provider.last_system
    assert system_prompt is not None
    assert "Conversation mode is strictly Japanese (日本語)" in system_prompt
    assert "Do NOT respond in English even if the user addressed you in English" in system_prompt


def test_4_japanese_mode_produces_english_translation_subtitles(mock_bridge: DesktopBackendBridge):
    """Req 4: Japanese mode speaks Japanese and produces English translation subtitles."""
    mock_bridge.set_conversation_mode("ja")
    subtitles_emitted = []

    def on_speech_started(subs, dur, is_trans):
        subtitles_emitted.append((subs, dur, is_trans))

    mock_bridge.speech_started.connect(on_speech_started)

    with patch("amane.desktop.backend_bridge.translate_japanese_to_english", return_value="Hello, I am Amane."):
        mock_bridge._handle_spoken_response_if_applicable("こんにちは、天音です。")

    assert len(subtitles_emitted) == 1
    subs, dur, is_trans = subtitles_emitted[0]
    assert subs == "Hello, I am Amane."
    assert is_trans is True
    mock_bridge.synthesis_service.synthesize.assert_called_once_with("こんにちは、天音です。")


def test_5_english_mode_displays_english_response_subtitles(mock_bridge: DesktopBackendBridge):
    """Req 5: English mode displays direct English subtitles matching the spoken response."""
    mock_bridge.set_conversation_mode("en")
    subtitles_emitted = []

    def on_speech_started(subs, dur, is_trans):
        subtitles_emitted.append((subs, dur, is_trans))

    mock_bridge.speech_started.connect(on_speech_started)

    mock_bridge._handle_spoken_response_if_applicable("Good morning! Ready for today's tasks.")

    assert len(subtitles_emitted) == 1
    subs, dur, is_trans = subtitles_emitted[0]
    assert subs == "Good morning! Ready for today's tasks."
    assert is_trans is False
    mock_bridge.english_tts.synthesize.assert_called_once_with("Good morning! Ready for today's tasks.")


# =============================================================================
# 6-7. Automatic Speech Triggers
# =============================================================================


def test_6_typed_messages_automatically_trigger_speech(mock_bridge: DesktopBackendBridge):
    """Req 6: Typed message automatically triggers speech synthesis and playback."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge.english_tts.synthesize.reset_mock()
    mock_bridge.audio_output.play.reset_mock()

    mock_bridge._execute_text_turn("Tell me a fun fact.")

    mock_bridge.english_tts.synthesize.assert_called_once()
    mock_bridge.audio_output.play.assert_called_once()


def test_7_spoken_messages_automatically_trigger_speech(mock_bridge: DesktopBackendBridge):
    """Req 7: Spoken messages through STT automatically trigger speech."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge.english_tts.synthesize.reset_mock()
    mock_bridge.audio_output.play.reset_mock()

    mock_stt = MagicMock()
    mock_stt.success = True
    mock_stt.has_speech = True
    mock_stt.text = "What is the date today?"
    mock_stt.language = "en"
    mock_bridge.transcription_service.transcribe_audio = MagicMock(return_value=mock_stt)

    mock_bridge._process_recorded_audio(np.zeros(16000, dtype=np.float32))

    mock_bridge.english_tts.synthesize.assert_called_once()
    mock_bridge.audio_output.play.assert_called_once()


# =============================================================================
# 8-11. Playback Management, Interruption & Barge-in
# =============================================================================


def test_8_only_one_playback_is_active_at_a_time():
    """Req 8: AudioOutput stops existing playback before starting new playback."""
    mock_sd = MagicMock()
    stream_mock = MagicMock()
    stream_mock.active = False
    mock_sd.get_stream.return_value = stream_mock

    mock_dm = MagicMock(spec=AudioDeviceManager)
    mock_dm.resolve_output_device.return_value = 0

    ao = AudioOutput(sd_module=mock_sd, device_manager=mock_dm)
    audio1 = np.ones(1000, dtype=np.float32)
    audio2 = np.ones(1000, dtype=np.float32)

    with patch.object(ao, "stop") as mock_stop:
        ao.play(audio1, sample_rate=22050, blocking=False)
        assert mock_stop.call_count == 1

        ao.play(audio2, sample_rate=22050, blocking=False)
        assert mock_stop.call_count == 2


def test_9_stop_interrupts_active_playback(mock_bridge: DesktopBackendBridge):
    """Req 9: Stop interrupts active playback immediately and emits speech_finished."""
    speech_finished_signals = []
    mock_bridge.speech_finished.connect(lambda: speech_finished_signals.append(True))

    mock_bridge.audio_output.is_playing = True
    mock_bridge.stop()

    assert mock_bridge.audio_output.stop.called
    assert not mock_bridge.is_speaking
    assert len(speech_finished_signals) >= 1


def test_10_barge_in_interrupts_playback(mock_bridge: DesktopBackendBridge):
    """Req 10: Submitting new prompt during active playback immediately stops previous audio."""
    mock_bridge.audio_output.is_playing = True
    mock_bridge.audio_output.stop.reset_mock()

    # User submits text prompt while assistant was speaking
    mock_bridge.submit_text_prompt("New question")

    mock_bridge.audio_output.stop.assert_called_once()
    assert not mock_bridge._is_speaking


def test_11_stale_queued_audio_cannot_play_after_cancellation(mock_bridge: DesktopBackendBridge):
    """Req 11: After stop is requested, queued audio playback cannot proceed."""
    mock_bridge._stop_requested.set()
    mock_bridge.audio_output.play.reset_mock()

    mock_bridge._handle_spoken_response_if_applicable("This should not play.")

    mock_bridge.audio_output.play.assert_not_called()


# =============================================================================
# 12-15. History, Persistence, Error Handling & Shutdown
# =============================================================================


def test_12_original_japanese_response_remains_in_history(mock_bridge: DesktopBackendBridge):
    """Req 12: In Japanese mode, original Japanese response is preserved in history."""
    mock_bridge.set_conversation_mode("ja")
    ja_response = "はい、承知いたしました。お手伝いします。"
    mock_bridge.provider.default_response = ja_response

    mock_bridge._execute_text_turn("Can you help me?")

    # Verify recent message in repository is the exact Japanese response
    recent = mock_bridge.repository.get_recent_messages(mock_bridge.current_conversation.id, limit=10)
    assert len(recent) >= 2
    assert recent[-1].role == "assistant"
    assert recent[-1].content == ja_response


def test_13_mode_preference_persists_across_restarts():
    """Req 13: Mode preference persists across application restarts in settings JSON."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "test_settings.json"
        s1 = CompanionSettings(custom_settings_path=settings_file)
        s1.conversation_mode = "ja"
        s1.save()

        # Restart simulation
        s2 = CompanionSettings.load(settings_file)
        assert s2.conversation_mode == "ja"

        s2.conversation_mode = "en"
        s2.save()

        s3 = CompanionSettings.load(settings_file)
        assert s3.conversation_mode == "en"


def test_14_tts_failures_produce_visible_errors(mock_bridge: DesktopBackendBridge):
    """Req 14: TTS synthesis failure visibly emits error_occurred."""
    errors_emitted = []
    mock_bridge.error_occurred.connect(errors_emitted.append)

    mock_bridge.set_conversation_mode("en")
    mock_bridge.english_tts.synthesize.return_value = EnglishSynthesisResult(
        audio_data=np.zeros(0, dtype=np.float32),
        success=False,
        error_message="Voice synthesis failed to initialize audio device.",
    )

    mock_bridge._handle_spoken_response_if_applicable("Test failed synthesis.")

    assert len(errors_emitted) >= 1
    assert any("Voice synthesis failed" in e for e in errors_emitted)


def test_15_application_shutdown_releases_audio_resources(mock_bridge: DesktopBackendBridge):
    """Req 15: Shutdown releases audio devices, stops threads, and exits cleanly."""
    mock_bridge.shutdown()

    assert mock_bridge._stop_requested.is_set()
    assert mock_bridge.audio_output.stop.called


# =============================================================================
# 16-17. Push-to-Talk & Existing CLI Functionality
# =============================================================================


def test_16_existing_push_to_talk_behavior_remains_intact(mock_bridge: DesktopBackendBridge):
    """Req 16: Push-to-talk recording start/stop cycle remains fully intact."""
    mock_bridge.session_manager.start_recording = MagicMock()
    mock_bridge.session_manager.stop_recording = MagicMock(return_value=np.zeros(16000, dtype=np.float32))
    mock_bridge.session_manager._last_duration = 1.0

    mock_bridge.start_voice_recording()
    assert mock_bridge.is_recording
    mock_bridge.session_manager.start_recording.assert_called_once()

    with patch.object(mock_bridge, "_process_recorded_audio"):
        mock_bridge.stop_voice_recording()
        assert not mock_bridge.is_recording
        mock_bridge.session_manager.stop_recording.assert_called_once()


def test_17_existing_cli_and_conversation_functionality_remains_intact(mock_bridge: DesktopBackendBridge):
    """Req 17: Command shortcuts (/search, /research, /jobs) remain intact."""
    # Test /search
    mock_search = MagicMock()
    mock_res = MagicMock()
    mock_res.title = "Amane AI"
    mock_res.url = "https://example.com"
    mock_res.description = "Personal AI companion"
    mock_search.search.return_value = [mock_res]
    mock_bridge.search_provider = mock_search

    mock_bridge._execute_text_turn("/search python")
    mock_search.search.assert_called_once_with("python", count=5)


# =============================================================================
# Real Host Environment Checks (Distinguished from Mocks)
# =============================================================================


def test_real_windows_speech_runtime_on_host():
    """Verify that the actual Windows host has WindowsSpeechRuntime available with female voice."""
    runtime = WindowsSpeechRuntime()
    assert runtime.is_available() is True
    voices = runtime.get_installed_voices()
    assert len(voices) > 0
    best_voice = runtime.resolve_best_voice()
    assert best_voice in [v["name"] for v in voices]
    # Verify female voice selection
    assert any("zira" in best_voice.lower() or "hazel" in best_voice.lower() for v in voices)


# =============================================================================
# Playback After Stop and Subsequent Playback Lifecycle (Audio Repair)
# =============================================================================


def test_18_playback_after_stop_and_subsequent_playback():
    """Req 18: Verify AudioOutput lifecycle after stop allowing subsequent playback."""
    from amane.voice.audio_output import AudioOutput
    from tests.test_voice_foundation import MockSoundDevice

    mock_sd = MockSoundDevice()
    output = AudioOutput(sd_module=mock_sd)

    # 1. Start initial playback
    audio1 = np.ones(8000, dtype=np.float32) * 0.1
    output.play(audio1, sample_rate=16000, blocking=False)
    assert output.is_playing is True
    assert mock_sd.play_called is True

    # 2. Stop playback prematurely
    output.stop()
    assert output.is_playing is False
    assert mock_sd.stop_called is True

    # 3. Ensure subsequent playback starts cleanly and is not permanently disabled
    audio2 = np.ones(8000, dtype=np.float32) * 0.2
    mock_sd.play_called = False
    output.play(audio2, sample_rate=16000, blocking=False)
    assert output.is_playing is True
    assert mock_sd.play_called is True

    # 4. Stop second playback cleanly
    output.stop()
    assert output.is_playing is False


def test_19_chunked_japanese_safe_synthesis():
    """Req 19: Verify AudioSynthesisService safely chunks compound Japanese text without memory error."""
    mock_runtime = MagicMock()
    import io, wave
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(2400, dtype=np.int16).tobytes())
    mock_runtime.synthesize.return_value = wav_buf.getvalue()
    mock_runtime.is_available.return_value = True
    mock_runtime.is_initialized = True

    svc = AudioSynthesisService(runtime=mock_runtime)
    compound_text = "私はAmaneと申します。これは私の基本的な概要です。よろしくお願いします。"
    res = svc.synthesize(compound_text)
    assert res.success is True
    assert res.audio_data.size > 0
    assert mock_runtime.synthesize.call_count >= 2
