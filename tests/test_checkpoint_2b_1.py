"""Acceptance & Regression Tests for Checkpoint 2B.1: Japanese Voice Pipeline Reliability & Language Detection.

Covers all 18 mandatory test scenarios:
1. Japanese speech recognition using explicit Japanese configuration (`ja`).
2. English speech recognition using explicit English configuration (`en`).
3. Automatic language detection behavior (`auto`).
4. Incorrect language detection handling (Tamil misclassification recovery and rejection).
5. Empty or invalid transcription handling (silence, [BLANK_AUDIO], low energy).
6. Japanese transcript reaching conversation engine unchanged.
7. Japanese response generation conditioning.
8. English response generation conditioning.
9. Japanese-to-English subtitle translation.
10. English subtitle preservation without redundant translation.
11. VOICEVOX synthesis success.
12. VOICEVOX synthesis failure handling.
13. Audio playback failure handling.
14. Stop during playback (barge-in).
15. Recovery after failed voice session.
16. Prevention of stale asynchronous responses.
17. Correct character state transitions.
18. Consecutive Japanese and English voice interactions.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock, patch

# Windows ICU preload safeguard
import amane.avatar  # noqa: F401
import amane.desktop  # noqa: F401

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.character_renderer import CharacterState
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.settings import CompanionSettings
from amane.desktop.tray import CompanionTrayManager
from amane.desktop.window_manager import WindowManager
from amane.providers.base import LLMProvider
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository
from amane.voice.language_detector import has_japanese_text, is_synthesizable_by_voicevox
from amane.voice.stt_runtime import WhisperCppRuntime
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    """Ensure a singleton QApplication instance exists."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def wait_until(condition: Callable[[], bool], timeout: float = 3.0, interval: float = 0.02) -> bool:
    """Wait for condition to become true while pumping the Qt event loop."""
    deadline = time.time() + timeout
    app = QApplication.instance()
    while time.time() < deadline:
        if app:
            app.processEvents()
        if condition():
            return True
        time.sleep(interval)
    if app:
        app.processEvents()
    return condition()


class MockLLMProvider(LLMProvider):
    """Controllable mock LLM provider recording system prompts and queries."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or ["Mock response"])
        self.chat_calls: list[dict[str, Any]] = []
        self.generate_calls: list[str] = []

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        self.chat_calls.append({"messages": messages, "system": system})
        return self.responses.pop(0) if self.responses else "Default answer"

    def generate(self, prompt: str) -> str:
        self.generate_calls.append(prompt)
        return self.responses.pop(0) if self.responses else "Default translation"

    def close(self) -> None:
        pass


@pytest.fixture
def mock_bridge(qapp: QApplication, tmp_path: Path):
    """Fixture providing a DesktopBackendBridge with mockable audio components."""
    conn = connect_db(":memory:", check_same_thread=False)
    repo = ConversationRepository(conn, own_connection=False)
    provider = MockLLMProvider(["天音です。よろしくお願いします。"])

    mock_ao = MagicMock()
    mock_ao.is_playing = False
    mock_ao.stop = MagicMock(side_effect=lambda: setattr(mock_ao, "is_playing", False))

    mock_sm = MagicMock()
    mock_sm.sample_rate = 16000
    mock_sm.last_duration_seconds = 2.0
    mock_sm.start_recording = MagicMock()
    mock_sm.stop_recording = MagicMock(return_value=np.ones(16000, dtype=np.float32) * 0.1)
    mock_sm.cancel_recording = MagicMock()

    mock_stt = MagicMock()
    mock_stt.runtime.is_available.return_value = True
    mock_stt.transcribe_audio.return_value = TranscriptionResult(
        text="こんにちは", language="ja", success=True
    )

    mock_tts = MagicMock()
    mock_tts.runtime.is_available.return_value = True
    mock_tts.synthesize.return_value = SynthesisResult(
        audio_data=np.ones(24000, dtype=np.float32) * 0.1,
        sample_rate=24000,
        duration_seconds=1.0,
        success=True,
    )

    settings = CompanionSettings(custom_settings_path=tmp_path / "companion.json")
    settings.voice_language = "auto"
    settings.conversation_mode = "ja"
    mock_english = MagicMock()
    mock_english.is_available.return_value = True
    mock_english.synthesize.return_value = mock_tts.synthesize.return_value

    bridge = DesktopBackendBridge(
        provider=provider,
        repository=repo,
        session_manager=mock_sm,
        transcription_service=mock_stt,
        synthesis_service=mock_tts,
        audio_output=mock_ao,
        english_tts=mock_english,
        companion_settings=settings,
    )
    return bridge


# =============================================================================
# Test Cases 1 - 5: Transcription Service & Language Selection
# =============================================================================

def test_01_japanese_speech_recognition_explicit_ja():
    """1. Explicit Japanese STT configuration (`ja`) biases whisper.cpp to Japanese."""
    mock_runtime = MagicMock(spec=WhisperCppRuntime)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.return_value = {"text": "天音、今何時？", "language": "ja"}

    service = AudioTranscriptionService(runtime=mock_runtime, language="ja")
    assert service.language == "ja"

    service.set_language("ja")
    assert service.language == "ja"

    # Sufficient audio energy and duration (1 second of audible signal)
    audio = np.ones(16000, dtype=np.float32) * 0.1
    res = service.transcribe_audio(audio, sample_rate=16000)

    assert res.success
    assert res.language == "ja"
    assert res.text == "天音、今何時？"
    # Ensure transcribe was called with language="ja" and initial prompt
    mock_runtime.transcribe.assert_called_once()
    _, kwargs = mock_runtime.transcribe.call_args
    assert kwargs.get("language") == "ja"
    assert "天音" in (kwargs.get("prompt") or "")


def test_02_english_speech_recognition_explicit_en():
    """2. Explicit English STT configuration (`en`) restricts decoding to English."""
    mock_runtime = MagicMock(spec=WhisperCppRuntime)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.return_value = {"text": "Hello Amane, what time is it?", "language": "en"}

    service = AudioTranscriptionService(runtime=mock_runtime, language="en")
    assert service.language == "en"

    audio = np.ones(16000, dtype=np.float32) * 0.1
    res = service.transcribe_audio(audio, sample_rate=16000)

    assert res.success
    assert res.language == "en"
    assert res.text == "Hello Amane, what time is it?"
    _, kwargs = mock_runtime.transcribe.call_args
    assert kwargs.get("language") == "en"


def test_03_automatic_language_detection_behavior():
    """3. Auto-detect mode correctly routes detection between Japanese and English."""
    mock_runtime = MagicMock(spec=WhisperCppRuntime)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.return_value = {"text": "こんにちは", "language": "ja"}

    service = AudioTranscriptionService(runtime=mock_runtime, language="auto")
    assert service.language == "auto"

    audio = np.ones(16000, dtype=np.float32) * 0.1
    res = service.transcribe_audio(audio, sample_rate=16000)

    assert res.success
    assert res.language == "ja"
    assert res.text == "こんにちは"
    _, kwargs = mock_runtime.transcribe.call_args
    assert kwargs.get("language") == "auto"


def test_04_tamil_misclassification_recovery_and_rejection():
    """4. Tamil misclassification is safely recovered or rejected, never emitted to user."""
    mock_runtime = MagicMock(spec=WhisperCppRuntime)
    mock_runtime.is_available.return_value = True

    # Scenario A: Auto-detect erroneously returned Tamil, but Japanese retry recovers genuine Japanese speech
    mock_runtime.transcribe.side_effect = [
        {"text": "வணக்கம்", "language": "ta"},  # Initial auto-detect misclassification
        {"text": "こんにちは天音", "language": "ja"},  # Disambiguation pass with language='ja'
    ]
    service = AudioTranscriptionService(runtime=mock_runtime, language="auto")

    audio = np.ones(16000, dtype=np.float32) * 0.1
    res_recovered = service.transcribe_audio(audio, sample_rate=16000)

    assert res_recovered.success
    assert res_recovered.language == "ja"
    assert res_recovered.text == "こんにちは天音"

    # Scenario B: Auto-detect returned Tamil, and retries also fail to produce ja or en -> REJECT SAFELY
    mock_runtime.transcribe.side_effect = [
        {"text": "வணக்கம்", "language": "ta"},
        {"text": "", "language": "ja"},
        {"text": "வணக்கம்", "language": "ta"},
    ]
    service_rej = AudioTranscriptionService(runtime=mock_runtime, language="auto")
    res_rejected = service_rej.transcribe_audio(audio, sample_rate=16000)
    assert not res_rejected.success or not res_rejected.has_speech
    assert "வணக்கம்" not in res_rejected.text


def test_05_empty_or_invalid_transcription_handling():
    """5. Silence, low energy, and whisper artifact tokens are rejected before LLM."""
    service = AudioTranscriptionService()

    # Low energy audio (silence / pure ambient hiss)
    silent_audio = np.zeros(16000, dtype=np.float32)
    res_silent = service.transcribe_audio(silent_audio, sample_rate=16000)
    assert not res_silent.has_speech
    assert "Audio is silent" in (res_silent.error_message or "")

    # Artifact tokens like [BLANK_AUDIO] or (music) stripped to empty
    mock_runtime = MagicMock(spec=WhisperCppRuntime)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.return_value = {"text": "[BLANK_AUDIO] (music)", "language": "en"}
    service_art = AudioTranscriptionService(runtime=mock_runtime)

    audio = np.ones(16000, dtype=np.float32) * 0.05
    res_artifact = service_art.transcribe_audio(audio, sample_rate=16000)
    assert not res_artifact.has_speech
    assert res_artifact.text == ""


# =============================================================================
# Test Cases 6 - 10: Conversation Engine, Prompts & Subtitles
# =============================================================================

def test_06_japanese_transcript_reaches_engine_unchanged(mock_bridge: DesktopBackendBridge):
    """6. Japanese transcript reaches the conversation engine unchanged without corruption."""
    user_messages = []
    mock_bridge.message_received.connect(lambda role, content: user_messages.append((role, content)))

    # Simulate Japanese recognition
    mock_bridge.transcription_service.transcribe_audio.return_value = TranscriptionResult(
        text="天音、元気ですか？", language="ja", success=True
    )

    mock_bridge.start_voice_recording()
    mock_bridge.stop_voice_recording()

    assert wait_until(lambda: ("user", "天音、元気ですか？") in user_messages)


def test_07_japanese_response_generation_conditioning(mock_bridge: DesktopBackendBridge):
    """7. Japanese prompt conditions LLM system prompt to enforce Japanese response."""
    mock_bridge.provider.responses = ["はい、とても元気です！"]

    mock_bridge.submit_text_prompt("こんにちは天音")

    assert wait_until(lambda: len(mock_bridge.provider.chat_calls) >= 1)
    last_call = mock_bridge.provider.chat_calls[-1]
    system_prompt = last_call["system"]

    assert "Conversation mode is strictly Japanese" in system_prompt
    assert "MUST respond naturally in Japanese" in system_prompt


def test_08_english_response_generation_conditioning(mock_bridge: DesktopBackendBridge):
    """8. English prompt conditions LLM system prompt to respond naturally in English."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge.provider.responses = ["I am doing great, thank you!"]

    mock_bridge.submit_text_prompt("Hello Amane, how are you?")

    assert wait_until(lambda: len(mock_bridge.provider.chat_calls) >= 1)
    last_call = mock_bridge.provider.chat_calls[-1]
    system_prompt = last_call["system"]

    assert "Conversation mode is strictly English" in system_prompt
    assert "MUST respond naturally in English" in system_prompt


def test_09_japanese_to_english_subtitle_translation(mock_bridge: DesktopBackendBridge):
    """9. Japanese response triggers English subtitle translation."""
    mock_bridge.provider.responses = [
        "今日はいい天気ですね。",  # Japanese response
        "It is nice weather today.",  # English translation
    ]

    subtitles = []
    mock_bridge.speech_started.connect(lambda text, dur, is_trans: subtitles.append((text, is_trans)))

    mock_bridge.submit_text_prompt("今日の天気は？")

    assert wait_until(lambda: len(subtitles) >= 1)
    text, is_translation = subtitles[0]
    assert is_translation is True
    assert "It is nice weather today." in text


def test_10_english_subtitle_preservation_without_redundant_translation(mock_bridge: DesktopBackendBridge):
    """10. English response is displayed directly as subtitle without redundant translation."""
    mock_bridge.set_conversation_mode("en")
    mock_bridge.provider.responses = ["Hello, I am Amane."]

    subtitles = []
    mock_bridge.speech_started.connect(lambda text, dur, is_trans: subtitles.append((text, is_trans)))

    mock_bridge.submit_text_prompt("Introduce yourself in English.")

    assert wait_until(lambda: len(subtitles) >= 1)
    text, is_translation = subtitles[0]
    assert is_translation is False
    assert text == "Hello, I am Amane."
    mock_bridge.english_tts.synthesize.assert_called_once_with(text)
    mock_bridge.synthesis_service.synthesize.assert_not_called()
    # Provider generate was NOT called for English subtitle translation
    assert len(mock_bridge.provider.generate_calls) == 0


# =============================================================================
# Test Cases 11 - 15: Synthesis, Playback, Barge-in & Recovery
# =============================================================================

def test_11_voicevox_synthesis_success(mock_bridge: DesktopBackendBridge):
    """11. VOICEVOX synthesizes and plays audio for Japanese response."""
    mock_bridge.provider.responses = [
        "了解しました。",
        "Understood.",
    ]

    states = []
    mock_bridge.state_changed.connect(lambda s: states.append(s))

    mock_bridge.submit_text_prompt("日本語で了解と言って")

    assert wait_until(lambda: mock_bridge.synthesis_service.synthesize.called)
    assert wait_until(lambda: mock_bridge.audio_output.play.called)
    assert CharacterState.SPEAKING in states


def test_12_voicevox_synthesis_failure_handling(mock_bridge: DesktopBackendBridge):
    """12. VOICEVOX synthesis failure is handled gracefully without leaving character stuck."""
    mock_bridge.provider.responses = [
        "エラーのテストです。",
        "This is an error test.",
    ]
    mock_bridge.synthesis_service.synthesize.return_value = SynthesisResult(
        audio_data=np.array([], dtype=np.float32),
        sample_rate=24000,
        duration_seconds=0.0,
        success=False,
        error_message="VOICEVOX synthesis engine crashed",
    )

    errors = []
    mock_bridge.error_occurred.connect(lambda e: errors.append(e))

    mock_bridge.submit_text_prompt("テスト")

    assert wait_until(lambda: len(errors) >= 1)
    assert "Speech synthesis error" in errors[0]
    # Character must not remain stuck in SPEAKING
    assert wait_until(lambda: not mock_bridge.is_speaking)


def test_13_audio_playback_failure_handling(mock_bridge: DesktopBackendBridge):
    """13. Audio playback failure is caught and releases character state cleanly."""
    mock_bridge.provider.responses = ["テスト音声です。", "Test audio."]
    mock_bridge.synthesis_service.synthesize.return_value = SynthesisResult(
        audio_data=np.ones(12000, dtype=np.float32) * 0.1,
        sample_rate=24000,
        duration_seconds=0.5,
        success=True,
    )
    mock_bridge.audio_output.play.side_effect = RuntimeError("WASAPI device disconnected")

    errors = []
    mock_bridge.error_occurred.connect(lambda e: errors.append(e))

    mock_bridge.submit_text_prompt("再生テスト")

    assert wait_until(lambda: len(errors) >= 1)
    assert "Audio playback error" in errors[0]
    assert not mock_bridge.is_speaking


def test_14_stop_during_playback_barge_in(mock_bridge: DesktopBackendBridge):
    """14. Stop button immediately interrupts ongoing playback and resets state to IDLE."""
    mock_bridge.provider.responses = ["長い長いお話をはじめます...", "Starting long story..."]
    mock_bridge.audio_output.play.side_effect = lambda **_kwargs: setattr(mock_bridge.audio_output, "is_playing", True)

    mock_bridge.submit_text_prompt("話して")
    assert wait_until(lambda: mock_bridge.is_speaking)

    # User clicks STOP (barge-in)
    mock_bridge.stop()

    assert not mock_bridge.is_speaking
    assert mock_bridge.audio_output.stop.called


def test_15_recovery_after_failed_voice_session(mock_bridge: DesktopBackendBridge):
    """15. Recovery after failed voice session allows subsequent interactions to succeed."""
    # First turn fails due to capture error
    mock_bridge.session_manager.start_recording.side_effect = RuntimeError("Microphone busy")
    mock_bridge.start_voice_recording()
    assert not mock_bridge.is_recording

    # Second turn succeeds normally
    mock_bridge.session_manager.start_recording.side_effect = None
    mock_bridge.start_voice_recording()
    assert mock_bridge.is_recording
    mock_bridge.stop_voice_recording()
    assert not mock_bridge.is_recording


# =============================================================================
# Test Cases 16 - 18: Async Stale Responses, States & Alternating Interactions
# =============================================================================

def test_16_prevention_of_stale_asynchronous_responses(mock_bridge: DesktopBackendBridge):
    """16. Calling stop prevents stale asynchronous transcription callbacks from executing."""
    mock_bridge.stop()
    assert mock_bridge._stop_requested.is_set()

    # Call background processor with stop flag set
    mock_bridge._process_recorded_audio(np.ones(16000, dtype=np.float32))

    # STT transcription should NOT have been called due to early stop exit
    assert not mock_bridge.transcription_service.transcribe_audio.called


def test_17_correct_character_state_transitions(mock_bridge: DesktopBackendBridge):
    """17. Transitions: IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE."""
    states_observed = []
    mock_bridge.state_changed.connect(lambda s: states_observed.append(s))

    mock_bridge.provider.responses = ["了解です。", "Understood."]

    # 1. Start push-to-talk
    mock_bridge.start_voice_recording()
    assert CharacterState.LISTENING in states_observed

    # 2. Stop push-to-talk -> THINKING
    mock_bridge.stop_voice_recording()
    assert wait_until(lambda: CharacterState.THINKING in states_observed)

    # 3. Playback -> SPEAKING
    assert wait_until(lambda: CharacterState.SPEAKING in states_observed)

    # 4. Finish -> IDLE
    assert wait_until(lambda: states_observed[-1] == CharacterState.IDLE)


def test_18_consecutive_japanese_and_english_voice_interactions(mock_bridge: DesktopBackendBridge):
    """18. Consecutive Japanese and English voice turns handle language switching cleanly."""
    mock_bridge.provider.responses = [
        "はい、天音です。",  # Japanese response
        "Yes, I am Amane.",  # Subtitle
        "Sure, I can assist you in English as well.",  # English response
    ]

    assistant_msgs = []
    mock_bridge.message_received.connect(
        lambda r, c: assistant_msgs.append((r, c)) if r == "assistant" else None
    )

    # Turn 1: Japanese
    mock_bridge.transcription_service.transcribe_audio.return_value = TranscriptionResult(
        text="天音さんですか？", language="ja", success=True
    )
    mock_bridge.start_voice_recording()
    mock_bridge.stop_voice_recording()

    assert wait_until(lambda: ("assistant", "はい、天音です。") in assistant_msgs)
    assert wait_until(lambda: not mock_bridge.is_generating)

    # Turn 2: English
    mock_bridge.set_conversation_mode("en")
    mock_bridge.transcription_service.transcribe_audio.return_value = TranscriptionResult(
        text="Can you speak in English too?", language="en", success=True
    )
    mock_bridge.start_voice_recording()
    mock_bridge.stop_voice_recording()

    assert wait_until(
        lambda: ("assistant", "Sure, I can assist you in English as well.") in assistant_msgs
    )


# =============================================================================
# UI Components Synchronization Tests
# =============================================================================

def test_ui_language_button_and_tray_synchronization(qapp: QApplication, tmp_path: Path):
    """Test overlay language button cycling, tray sync, and persistence."""
    settings = CompanionSettings(custom_settings_path=tmp_path / "companion.json")
    settings.voice_language = "auto"
    settings.conversation_mode = "en"

    overlay = InteractionOverlay()
    tray = CompanionTrayManager(settings)
    mock_bb = MagicMock()
    mock_bb.voice_language = "auto"

    wm = WindowManager(settings=settings, backend_bridge=mock_bb)
    wm.overlay = overlay
    wm.tray = tray
    wm._connect_signals()

    assert overlay.lang_btn.text() == "🇺🇸 EN"

    # Click language button to cycle to 'ja'
    overlay.lang_btn.click()
    assert overlay.lang_btn.text() == "🇯🇵 JA"
    assert settings.conversation_mode == "ja"
    assert settings.voice_language == "ja"
    assert tray._lang_actions["ja"].isChecked()
    assert not tray._lang_actions["en"].isChecked()

    # Click language button to cycle to 'en'
    overlay.lang_btn.click()
    assert overlay.lang_btn.text() == "🇺🇸 EN"
    assert settings.conversation_mode == "en"
    assert tray._lang_actions["en"].isChecked()
    assert not tray._lang_actions["ja"].isChecked()
    assert settings.voice_language == "en"
    wm.shortcuts.unregister()
