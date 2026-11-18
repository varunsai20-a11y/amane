"""Amane M4 — Voice Conversation Controller.

Coordinates end-to-end conversational voice loop:
Microphone Capture -> whisper.cpp STT -> Conversation Engine (LLM + Persona + Memory)
-> VOICEVOX Core TTS -> Speaker Playback with Barge-In Support.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np

from amane.voice.audio_format import DEFAULT_SAMPLE_RATE
from amane.voice.conversation_state import (
    VoiceConversationState,
    VoiceStateMachine,
)
from amane.voice.conversation_turn import VoiceTurn
from amane.voice.language_detector import is_synthesizable_by_voicevox
from amane.voice.session_manager import AudioTooShortError, VoiceSessionError, VoiceSessionManager
from amane.voice.synthesis_service import AudioSynthesisService
from amane.voice.transcription_service import AudioTranscriptionService

logger = logging.getLogger(__name__)

ConversationCallable = Callable[[str], str]


class VoiceConversationController:
    """Manages full voice conversation turns with state tracking and barge-in."""

    def __init__(
        self,
        session_manager: VoiceSessionManager,
        transcription_service: AudioTranscriptionService | None = None,
        synthesis_service: AudioSynthesisService | None = None,
        conversation_engine: ConversationCallable | None = None,
        auto_speak: bool = True,
        speaker_id: int | None = None,
        barge_in_enabled: bool = True,
        monitoring_service: Any | None = None,
    ) -> None:
        """Initialize controller with services and callbacks.

        Args:
            session_manager: M1 session manager for audio capture/playback.
            transcription_service: M2 whisper.cpp STT service.
            synthesis_service: M3 VOICEVOX Core TTS service.
            conversation_engine: Callable accepting user prompt and returning LLM text.
            auto_speak: If True, automatically synthesize and play Japanese responses.
            speaker_id: Optional VOICEVOX speaker style ID override.
            barge_in_enabled: If True, allow user interruption to stop playback.
            monitoring_service: Optional continuous microphone monitoring service
                for automatic stream handover without hardware contention.
        """
        self.session_manager = session_manager
        self.transcription_service = transcription_service
        self.synthesis_service = synthesis_service
        self.conversation_engine = conversation_engine
        self.auto_speak = auto_speak
        self.speaker_id = speaker_id
        self.barge_in_enabled = barge_in_enabled
        self.monitoring_service = monitoring_service

        self._state_machine = VoiceStateMachine()
        self._current_turn: VoiceTurn | None = None

    @property
    def state(self) -> VoiceConversationState:
        """Current state in the conversational lifecycle."""
        return self._state_machine.state

    @property
    def current_turn(self) -> VoiceTurn | None:
        """Metrics and data from current or most recent turn."""
        return self._current_turn

    def start_listening(self) -> None:
        """Start recording user audio from microphone."""
        if self.monitoring_service is not None and getattr(self.monitoring_service, "is_listening", False):
            try:
                self.monitoring_service.pause_listening()
            except Exception as exc:
                logger.warning("Failed to pause monitoring service before recording: %s", exc)

        self._state_machine.transition_to(VoiceConversationState.LISTENING)
        self._current_turn = VoiceTurn()
        self.session_manager.start_recording()

    def cancel_listening(self) -> None:
        """Cancel an in-progress recording turn cleanly."""
        try:
            if self._state_machine.state == VoiceConversationState.LISTENING:
                self.session_manager.cancel_recording()
                self._state_machine.transition_to(VoiceConversationState.INTERRUPTED)
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                if self._current_turn is not None:
                    self._current_turn.interrupted = True
        finally:
            if self.monitoring_service is not None and getattr(self.monitoring_service, "is_paused", False):
                try:
                    self.monitoring_service.resume_listening()
                except Exception as exc:
                    logger.warning("Failed to resume monitoring service after cancel: %s", exc)

    def process_turn(
        self,
        on_recognized: Callable[[str, str], None] | None = None,
        on_response: Callable[[str], None] | None = None,
        on_speaking: Callable[[str], None] | None = None,
        on_recording_stopped: Callable[[float], None] | None = None,
        check_interrupted: Callable[[], bool] | None = None,
        audio_data: np.ndarray | None = None,
    ) -> VoiceTurn:
        """Stop recording and process the complete conversation loop.

        Steps:
        1. Stop recording and retrieve audio buffer (or use provided audio_data).
        2. Transcribe via whisper.cpp.
        3. Call conversation engine (persona + context + memory + Ollama).
        4. Synthesize response via VOICEVOX Core if applicable.
        5. Play audio with barge-in support.

        Args:
            on_recognized: Callback(text, language) invoked when speech is transcribed.
            on_response: Callback(text) invoked when LLM response is generated.
            on_speaking: Callback(attribution) invoked when playback begins.
            on_recording_stopped: Callback(duration_seconds) invoked when recording finishes.
            check_interrupted: Optional predicate polled during playback to trigger barge-in.
            audio_data: Optional pre-recorded audio buffer to process instead of stopping active session.

        Returns:
            VoiceTurn with structured metrics and outputs.
        """
        turn = self._current_turn or VoiceTurn()
        self._current_turn = turn

        try:
            # 1. Stop Recording or use supplied audio buffer
            if audio_data is None:
                try:
                    audio_data = self.session_manager.stop_recording()
                    turn.audio_duration_seconds = self.session_manager.last_duration_seconds
                except AudioTooShortError as exc:
                    turn.success = False
                    turn.error_message = f"Audio too short: {exc}"
                    self._state_machine.transition_to(VoiceConversationState.IDLE)
                    return turn
                except VoiceSessionError as exc:
                    turn.success = False
                    turn.error_message = f"Audio capture error: {exc}"
                    self._state_machine.transition_to(VoiceConversationState.ERROR)
                    self._state_machine.transition_to(VoiceConversationState.IDLE)
                    return turn
            else:
                turn.audio_duration_seconds = self.session_manager.last_duration_seconds

            if on_recording_stopped is not None:
                on_recording_stopped(turn.audio_duration_seconds)

            # 2. Transcribe Speech
            self._state_machine.transition_to(VoiceConversationState.TRANSCRIBING)
            if self.transcription_service is None or not self.transcription_service.runtime.is_available():
                turn.success = False
                turn.error_message = "Speech transcription service is unavailable."
                self._state_machine.transition_to(VoiceConversationState.ERROR)
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            t_stt0 = time.perf_counter()
            stt_result = self.transcription_service.transcribe_audio(
                audio_data, sample_rate=self.session_manager.sample_rate
            )
            turn.stt_latency_seconds = round(time.perf_counter() - t_stt0, 4)

            if not stt_result.success or not stt_result.has_speech or not stt_result.text.strip():
                turn.success = False
                turn.error_message = stt_result.error_message or "No speech detected."
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            turn.user_text = stt_result.text.strip()
            turn.detected_language = stt_result.language
            if on_recognized:
                on_recognized(turn.user_text, turn.detected_language)

            # 3. Conversational Generation (LLM + Context + Persona + Memory)
            self._state_machine.transition_to(VoiceConversationState.THINKING)
            if self.conversation_engine is None:
                turn.success = False
                turn.error_message = "Conversation engine is not configured."
                self._state_machine.transition_to(VoiceConversationState.ERROR)
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            t_llm0 = time.perf_counter()
            try:
                response_text = self.conversation_engine(turn.user_text)
                turn.llm_latency_seconds = round(time.perf_counter() - t_llm0, 4)
                turn.response_text = response_text
            except Exception as exc:
                turn.success = False
                turn.error_message = f"Conversation generation failed: {exc}"
                self._state_machine.transition_to(VoiceConversationState.ERROR)
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            if on_response:
                on_response(turn.response_text)

            # 4. Speech Synthesis Routing
            # Only synthesize if auto_speak is enabled and response contains Japanese characters
            if not self.auto_speak or self.synthesis_service is None:
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            if not is_synthesizable_by_voicevox(turn.response_text):
                # Response is pure English or non-Japanese; display text but do not force through Japanese TTS
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            self._state_machine.transition_to(VoiceConversationState.SYNTHESIZING)
            t_tts0 = time.perf_counter()
            synth_result = self.synthesis_service.synthesize(
                turn.response_text,
                speaker_id=self.speaker_id,
            )
            turn.tts_latency_seconds = round(time.perf_counter() - t_tts0, 4)

            if not synth_result.success:
                turn.error_message = f"TTS synthesis failed: {synth_result.error_message}"
                self._state_machine.transition_to(VoiceConversationState.ERROR)
                self._state_machine.transition_to(VoiceConversationState.IDLE)
                return turn

            turn.attribution = synth_result.attribution

            # 5. Audio Playback with Barge-In / Interruption
            self._state_machine.transition_to(VoiceConversationState.SPEAKING)
            if on_speaking and turn.attribution:
                on_speaking(turn.attribution)

            t_play0 = time.perf_counter()
            turn.spoken = True
            audio_output = self.synthesis_service.audio_output or self.session_manager.audio_output
            if audio_output is not None and synth_result.audio_data.size > 0:
                # Play in non-blocking mode to monitor interruption
                audio_output.play(
                    audio_data=synth_result.audio_data,
                    sample_rate=synth_result.sample_rate,
                    blocking=False,
                )
                # Poll playback completion while respecting barge-in check (with safety ceiling)
                max_wait = max((synth_result.duration_seconds or 0.0) + 5.0, 10.0)
                while audio_output.is_playing:
                    if self.barge_in_enabled and check_interrupted and check_interrupted():
                        audio_output.stop()
                        turn.interrupted = True
                        break
                    if (time.perf_counter() - t_play0) > max_wait:
                        audio_output.stop()
                        break
                    time.sleep(0.05)

            turn.playback_duration_seconds = round(time.perf_counter() - t_play0, 4)

            if turn.interrupted:
                self._state_machine.transition_to(VoiceConversationState.INTERRUPTED)
            self._state_machine.transition_to(VoiceConversationState.IDLE)
            return turn
        finally:
            if self.monitoring_service is not None and getattr(self.monitoring_service, "is_paused", False):
                try:
                    self.monitoring_service.resume_listening()
                except Exception as exc:
                    logger.warning("Failed to resume monitoring service after voice turn: %s", exc)

    def interrupt(self) -> None:
        """Emergency interrupt / barge-in triggered from UI or external signal."""
        logger.info("VoiceConversationController: interrupt requested")
        if self._state_machine.state == VoiceConversationState.LISTENING:
            self.cancel_listening()
        elif self._state_machine.state in (
            VoiceConversationState.SYNTHESIZING,
            VoiceConversationState.SPEAKING,
        ):
            audio_out = None
            if self.synthesis_service and self.synthesis_service.audio_output:
                audio_out = self.synthesis_service.audio_output
            elif self.session_manager and self.session_manager.audio_output:
                audio_out = self.session_manager.audio_output
            if audio_out:
                audio_out.stop()
            self._state_machine.transition_to(VoiceConversationState.INTERRUPTED)
            self._state_machine.transition_to(VoiceConversationState.IDLE)
            if self._current_turn:
                self._current_turn.interrupted = True
        else:
            self._state_machine.reset()

    def reset(self) -> None:
        """Reset controller to IDLE state, stopping any active recording or playback."""
        try:
            self.interrupt()
        except Exception:
            pass
        self._state_machine.reset()
        self._current_turn = None
        if self.monitoring_service is not None and getattr(self.monitoring_service, "is_paused", False):
            try:
                self.monitoring_service.resume_listening()
            except Exception:
                pass
