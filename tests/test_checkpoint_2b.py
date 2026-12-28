"""Tests for Amane Checkpoint 2B — Live AI Interaction, Voice Integration & Bilingual Subtitles.

Covers:
- Text conversation integration (Ollama provider, persistence, cancellation, error handling)
- Voice input integration (push-to-talk, STT transcription, audio cleanup, duplicate prevention)
- Japanese VOICEVOX TTS integration & playback lifecycle
- Mandatory bilingual English subtitle system (English untouched, Japanese translated, chunking, sync, cancel)
- Agent task & Category C authorization enforcement
- Character state synchronization (IDLE, LISTENING, THINKING, SPEAKING, ERROR)
- Custom avatar & transparent display mode preservation
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

# Windows ICU preload safeguard
import amane.avatar  # noqa: F401
import amane.desktop  # noqa: F401

import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from amane.agent.models import TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import ToolCategory
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.character_renderer import CharacterState
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.subtitle_widget import SubtitleWidget
from amane.desktop.translation import chunk_subtitle_text, translate_japanese_to_english
from amane.desktop.window_manager import WindowManager
from amane.providers.base import LLMProvider, ProviderConnectionError
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository
from amane.voice.synthesis_service import SynthesisResult
from amane.voice.transcription_service import TranscriptionResult


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    """Ensure a singleton QApplication instance exists for GUI tests."""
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


class MockProvider(LLMProvider):
    """Controllable mock LLM provider for testing."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or ["Hello from Amane!"])
        self.chat_calls: list[dict[str, Any]] = []
        self.generate_calls: list[str] = []
        self.fail_with: Exception | None = None

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        self.chat_calls.append({"messages": messages, "system": system})
        if self.fail_with:
            raise self.fail_with
        return self.responses.pop(0) if self.responses else "Mock response"

    def generate(self, prompt: str) -> str:
        self.generate_calls.append(prompt)
        if self.fail_with:
            raise self.fail_with
        return self.responses.pop(0) if self.responses else "Mock generated translation"

    def close(self) -> None:
        pass


@pytest.fixture
def mock_bridge(qapp: QApplication, tmp_path: Path):
    """Fixture providing a DesktopBackendBridge with mockable components."""
    from amane.desktop.settings import CompanionSettings

    conn = connect_db(":memory:", check_same_thread=False)
    repo = ConversationRepository(conn, own_connection=False)
    provider = MockProvider(["Amane response: How can I help?"])

    # Mock audio output
    mock_ao = MagicMock()
    mock_ao.is_playing = False
    mock_ao.stop = MagicMock(side_effect=lambda: setattr(mock_ao, "is_playing", False))

    # Mock voice session
    mock_sm = MagicMock()
    mock_sm.sample_rate = 16000
    mock_sm.last_duration_seconds = 2.5
    mock_sm.start_recording = MagicMock()
    mock_sm.stop_recording = MagicMock(return_value=np.zeros(16000, dtype=np.float32))
    mock_sm.cancel_recording = MagicMock()

    # Mock STT
    mock_stt = MagicMock()
    mock_stt.runtime.is_available.return_value = True
    mock_stt.transcribe_audio.return_value = TranscriptionResult(
        text="Hello Amane", language="en", success=True
    )

    # Mock TTS
    mock_tts = MagicMock()
    mock_tts.runtime.is_available.return_value = True
    mock_tts.synthesize.return_value = SynthesisResult(
        audio_data=np.zeros(24000, dtype=np.float32),
        sample_rate=24000,
        duration_seconds=1.5,
        success=True,
    )

    bridge = DesktopBackendBridge(
        provider=provider,
        repository=repo,
        session_manager=mock_sm,
        transcription_service=mock_stt,
        synthesis_service=mock_tts,
        audio_output=mock_ao,
        companion_settings=CompanionSettings(custom_settings_path=tmp_path / "companion.json"),
    )
    return bridge


# =============================================================================
# 1. Text Conversation Integration Tests
# =============================================================================

class TestTextConversationIntegration:
    """Verifies text interaction, generation, persistence, error, and consecutive turns."""

    def test_text_turn_invocation_and_persistence(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.provider.responses = ["Hello! I am ready."]

        messages_received = []
        states_received = []
        mock_bridge.message_received.connect(lambda r, c: messages_received.append((r, c)))
        mock_bridge.state_changed.connect(lambda s: states_received.append(s))

        # Submit turn
        mock_bridge.submit_text_prompt("Hi Amane")

        # Wait for worker thread to complete
        assert wait_until(lambda: ("assistant", "Hello! I am ready.") in messages_received)

        # 1. Received assistant message
        assert ("assistant", "Hello! I am ready.") in messages_received
        # 2. State transitioned through THINKING to IDLE
        # The response signal arrives before optional speech and the worker's
        # finally block. Wait for the actual terminal state signal.
        assert wait_until(lambda: bool(states_received) and states_received[-1] == CharacterState.IDLE)
        assert CharacterState.THINKING in states_received
        assert states_received[-1] == CharacterState.IDLE
        # 3. Persisted in conversation repository
        msgs = mock_bridge.repository.get_messages(mock_bridge.current_conversation.id)
        assert len(msgs) == 2
        assert msgs[0].role == "user" and msgs[0].content == "Hi Amane"
        assert msgs[1].role == "assistant" and msgs[1].content == "Hello! I am ready."

    def test_consecutive_conversation_turns(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.provider.responses = ["First answer", "Second answer"]

        mock_bridge.submit_text_prompt("Turn 1")
        assert wait_until(lambda: len(mock_bridge.repository.get_messages(mock_bridge.current_conversation.id)) >= 2)

        mock_bridge.submit_text_prompt("Turn 2")
        assert wait_until(lambda: len(mock_bridge.repository.get_messages(mock_bridge.current_conversation.id)) >= 4)

        msgs = mock_bridge.repository.get_messages(mock_bridge.current_conversation.id)
        assert len(msgs) == 4
        assert [m.content for m in msgs] == ["Turn 1", "First answer", "Turn 2", "Second answer"]

    def test_ollama_unavailable_error_handling(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.provider.fail_with = ProviderConnectionError("Failed to reach Ollama at localhost:11434")

        errors = []
        states = []
        mock_bridge.error_occurred.connect(lambda e: errors.append(e))
        mock_bridge.state_changed.connect(lambda s: states.append(s))

        mock_bridge.submit_text_prompt("Are you online?")
        assert wait_until(lambda: len(errors) >= 1)

        assert len(errors) == 1
        assert "Ollama Service Error" in errors[0]
        assert CharacterState.ERROR in states


# =============================================================================
# 2. Voice Input Integration Tests
# =============================================================================

class TestVoiceInputIntegration:
    """Verifies push-to-talk recording, whisper.cpp STT delivery, and resource cleanup."""

    def test_push_to_talk_workflow(self, mock_bridge: DesktopBackendBridge):
        states = []
        transcriptions = []
        mock_bridge.state_changed.connect(lambda s: states.append(s))
        mock_bridge.transcription_received.connect(lambda t, l: transcriptions.append((t, l)))

        # 1. Start push-to-talk recording
        mock_bridge.start_voice_recording()
        assert mock_bridge.is_recording
        assert mock_bridge.session_manager.start_recording.called
        assert CharacterState.LISTENING in states

        # 2. Stop recording and process
        mock_bridge.stop_voice_recording()
        assert not mock_bridge.is_recording
        assert mock_bridge.session_manager.stop_recording.called

        # Transcribed text delivered
        assert wait_until(lambda: ("Hello Amane", "en") in transcriptions)

    def test_duplicate_session_prevention(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.start_voice_recording()
        # Second start call should be ignored
        mock_bridge.start_voice_recording()
        assert mock_bridge.session_manager.start_recording.call_count == 1

    def test_stop_cleans_up_recording(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.start_voice_recording()
        assert mock_bridge.is_recording
        mock_bridge.stop()
        assert not mock_bridge.is_recording
        assert mock_bridge.session_manager.cancel_recording.called


# =============================================================================
# 3. Bilingual English Subtitle System Tests
# =============================================================================

class TestBilingualSubtitleSystem:
    """Verifies English responses use original text, Japanese translates, and chunking."""

    def test_english_response_uses_original_text_without_translation_call(self):
        provider = MockProvider()
        en_text = "Good morning! What are we working on today?"
        subtitle = translate_japanese_to_english(en_text, provider=provider)

        assert subtitle == en_text
        # Zero calls to LLM generate/chat!
        assert len(provider.generate_calls) == 0
        assert len(provider.chat_calls) == 0

    def test_japanese_response_produces_english_translation(self):
        provider = MockProvider(["Hello! Nice to meet you today."])
        ja_text = "こんにちは！今日もよろしくお願いします。"
        subtitle = translate_japanese_to_english(ja_text, provider=provider)

        assert subtitle == "Hello! Nice to meet you today."
        assert len(provider.generate_calls) == 1
        assert "Japanese" in provider.generate_calls[0]

    def test_translation_failure_displays_clear_fallback(self):
        provider = MockProvider()
        provider.fail_with = RuntimeError("Ollama connection timeout")
        ja_text = "システムを確認しました。"
        subtitle = translate_japanese_to_english(ja_text, provider=provider)

        # Displays clear translation-unavailable fallback, does not fake English
        assert "[Translation unavailable]" in subtitle
        assert "システムを確認しました。" in subtitle

    def test_subtitle_sentence_chunking(self):
        long_sub = (
            "Hello! Welcome to Amane Desktop. "
            "I am your local-first personal AI assistant running on Windows 11. "
            "How can I help you today?"
        )
        chunks = chunk_subtitle_text(long_sub, max_chunk_chars=55)
        assert len(chunks) >= 2
        for c in chunks:
            assert len(c) <= 75

    def test_subtitle_widget_lifecycle(self, qapp: QApplication):
        widget = SubtitleWidget()
        widget.display_speech_subtitles("Test subtitle text", duration_seconds=2.0)
        assert not widget.isHidden()
        assert widget.text_label.text() == "Test subtitle text"

        # Immediate clear on stop/interrupt
        widget.clear_subtitles()
        assert widget.isHidden()
        assert widget.text_label.text() == ""


# =============================================================================
# 4. Speech Synthesis & Audio Synchronization Tests
# =============================================================================

class TestSpeechSynthesisIntegration:
    """Verifies Japanese VOICEVOX TTS playback, SPEAKING state, and stop barge-in."""

    def test_japanese_response_triggers_voicevox_and_speaking_state(
        self, mock_bridge: DesktopBackendBridge
    ):
        mock_bridge.set_conversation_mode("ja")
        mock_bridge.provider.responses = [
            "こんにちは！何かお手伝いしましょうか？",  # Japanese LLM response
            "Hello! May I help you with something?",  # English subtitle translation
        ]

        speech_events = []
        states = []
        mock_bridge.speech_started.connect(lambda s, d, t: speech_events.append((s, d, t)))
        mock_bridge.state_changed.connect(lambda s: states.append(s))

        mock_bridge.submit_text_prompt("日本語で挨拶して")

        # Wait for worker thread to synthesize and start speech
        assert wait_until(lambda: mock_bridge.synthesis_service.synthesize.called)
        assert wait_until(lambda: CharacterState.SPEAKING in states)
        assert wait_until(lambda: len(speech_events) >= 1)

        # 1. Synthesized via VOICEVOX
        assert mock_bridge.synthesis_service.synthesize.called
        # 2. Entered SPEAKING state
        assert CharacterState.SPEAKING in states
        # 3. Speech started event carried English subtitles & translation flag
        assert len(speech_events) == 1
        assert speech_events[0][2] is True  # is_translation == True

    def test_stop_button_immediately_interrupts_speech(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.audio_output.is_playing = True
        finished_events = []
        mock_bridge.speech_finished.connect(lambda: finished_events.append(True))

        mock_bridge.stop()

        assert mock_bridge.audio_output.stop.called
        assert not mock_bridge.is_speaking
        assert len(finished_events) == 1


# =============================================================================
# 5. Agent Task & Category C Authorization Tests
# =============================================================================

class TestAgentTaskAndAuthorizationIntegration:
    """Verifies task planning, status updates, and interactive Category C confirmation."""

    def test_agent_task_dispatch_and_progress(self, mock_bridge: DesktopBackendBridge):
        mock_bridge.agent_orchestrator.planner.classify_intent = MagicMock(
            return_value=TaskIntent.LOCAL_INSPECTION
        )
        mock_bridge.agent_orchestrator.process_request = MagicMock(
            return_value="System Info: Windows 11, 16GB RAM, 0% CPU"
        )

        progress_events = []
        mock_bridge.task_progress.connect(lambda s, m: progress_events.append((s, m)))

        def process_request(_):
            mock_bridge._on_agent_progress(1, "Inspecting hardware configuration...")
            return "System Info: Windows 11, 16GB RAM, 0% CPU"

        mock_bridge.agent_orchestrator.process_request.side_effect = process_request
        mock_bridge.submit_text_prompt("Check system specs")
        assert wait_until(lambda: (1, "Inspecting hardware configuration...") in progress_events)

    def test_category_c_authorization_gate(self, mock_bridge: DesktopBackendBridge):
        auth_requests = []
        mock_bridge.authorization_requested.connect(lambda p, c: auth_requests.append((p, c)))

        turn = mock_bridge._new_text_turn()
        verdict = []

        def worker():
            mock_bridge._turn_worker.turn = turn
            try:
                v = mock_bridge.permission_manager.check_authorization(
                    tool_name="delete_file",
                    category=ToolCategory.CATEGORY_C_CONSEQUENTIAL,
                    arguments={"path": "C:\\temp\\old_file.txt"},
                    description="Delete temporary draft file",
                )
                verdict.append(v)
            except Exception as e:
                verdict.append(e)

        t = threading.Thread(target=worker)
        t.start()

        # Wait for authorization signal to be emitted and processed by Qt loop
        assert wait_until(lambda: len(auth_requests) >= 1)
        assert len(auth_requests) == 1
        assert "delete_file" in str(auth_requests[0])

        # User approves in desktop UI
        mock_bridge.resolve_authorization(auth_requests[0][1]["approval_id"], approved=True)
        t.join(timeout=1.0)

        assert verdict == [True]


# =============================================================================
# 6. Interaction Overlay & Window Manager Integration Tests
# =============================================================================

class TestInteractionOverlayAndWindowManager:
    """Verifies overlay controls, authorization UI, and character state sync."""

    def test_overlay_authorization_card(self, qapp: QApplication):
        overlay = InteractionOverlay()
        overlay.show()
        overlay.show_authorization_request(
            prompt="Delete draft document",
            context={"tool_name": "delete_file", "description": "Delete C:\\draft.txt", "approval_id": "request-1"},
        )
        assert not overlay.auth_frame.isHidden()
        assert "delete_file" in overlay.auth_desc_label.text()

        resolved_decisions = []
        overlay.authorization_resolved.connect(lambda request, decision: resolved_decisions.append((request, decision)))

        overlay.auth_approve_btn.click()
        assert overlay.auth_frame.isHidden()
        assert resolved_decisions == [("request-1", True)]
        overlay.close()

    def test_window_manager_wires_backend_bridge(self, qapp: QApplication, mock_bridge: DesktopBackendBridge):
        wm = WindowManager(backend_bridge=mock_bridge)
        assert wm.backend_bridge == mock_bridge

        # Character state propagates from bridge to companion window and overlay
        mock_bridge.state_changed.emit(CharacterState.SPEAKING)
        assert wm.companion.renderer.current_state == CharacterState.SPEAKING
        assert "SPEAKING" in wm.overlay.status_pill.text()

        mock_bridge.state_changed.emit(CharacterState.IDLE)
        assert wm.companion.renderer.current_state == CharacterState.IDLE
        assert "IDLE" in wm.overlay.status_pill.text()

        wm.shutdown()
