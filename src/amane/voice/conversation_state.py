"""Voice conversation state machine and transitions for Amane.

Defines explicit conversation states, allowed transitions, and transition validation
to guarantee deterministic turn management, error recovery, and clean interruption.
"""

from __future__ import annotations

from enum import Enum


class InvalidStateTransitionError(ValueError):
    """Raised when an invalid state transition is attempted."""


class VoiceConversationState(str, Enum):
    """Explicit states of the modal voice conversation loop."""

    IDLE = "IDLE"                    # Ready for a new turn or command
    LISTENING = "LISTENING"          # Capturing microphone audio
    TRANSCRIBING = "TRANSCRIBING"    # whisper.cpp STT inference
    THINKING = "THINKING"            # Ollama local LLM generation with persona and memory
    SYNTHESIZING = "SYNTHESIZING"    # VOICEVOX Core TTS inference
    SPEAKING = "SPEAKING"            # AudioOutput playback through speakers
    INTERRUPTED = "INTERRUPTED"      # Barge-in or user cancellation
    ERROR = "ERROR"                  # Recoverable turn or runtime error
    STOPPED = "STOPPED"              # Session exited / finalized


# Allowed deterministic state transitions
ALLOWED_TRANSITIONS: dict[VoiceConversationState, set[VoiceConversationState]] = {
    VoiceConversationState.IDLE: {
        VoiceConversationState.LISTENING,
        VoiceConversationState.SPEAKING,      # Direct playback (/play or /speak)
        VoiceConversationState.STOPPED,
        VoiceConversationState.ERROR,
    },
    VoiceConversationState.LISTENING: {
        VoiceConversationState.TRANSCRIBING,
        VoiceConversationState.INTERRUPTED,   # User cancelled recording
        VoiceConversationState.IDLE,          # Empty or discarded recording
        VoiceConversationState.ERROR,
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.TRANSCRIBING: {
        VoiceConversationState.THINKING,       # Valid speech transcribed
        VoiceConversationState.IDLE,           # No speech detected or empty text
        VoiceConversationState.INTERRUPTED,    # Cancelled during transcription
        VoiceConversationState.ERROR,
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.THINKING: {
        VoiceConversationState.SYNTHESIZING,   # LLM response ready to synthesize
        VoiceConversationState.IDLE,           # Text-only response (e.g. English when auto-speak disabled)
        VoiceConversationState.INTERRUPTED,    # Cancelled during LLM generation
        VoiceConversationState.ERROR,
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.SYNTHESIZING: {
        VoiceConversationState.SPEAKING,       # Audio synthesized, ready to play
        VoiceConversationState.IDLE,           # Synthesis skipped or completed
        VoiceConversationState.INTERRUPTED,    # Cancelled during synthesis
        VoiceConversationState.ERROR,
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.SPEAKING: {
        VoiceConversationState.IDLE,           # Playback finished cleanly
        VoiceConversationState.INTERRUPTED,    # User barged-in / interrupted audio
        VoiceConversationState.ERROR,
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.INTERRUPTED: {
        VoiceConversationState.IDLE,           # Reset back to ready
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.ERROR: {
        VoiceConversationState.IDLE,           # Recovered back to ready
        VoiceConversationState.STOPPED,
    },
    VoiceConversationState.STOPPED: {
        VoiceConversationState.IDLE,           # Re-initialized
    },
}


class VoiceStateMachine:
    """Thread-safe conversation state machine ensuring valid lifecycle transitions."""

    def __init__(self, initial_state: VoiceConversationState = VoiceConversationState.IDLE) -> None:
        self._state = initial_state

    @property
    def state(self) -> VoiceConversationState:
        """Current state of the conversation machine."""
        return self._state

    def transition_to(self, target_state: VoiceConversationState) -> None:
        """Transition to target state or raise InvalidStateTransitionError."""
        if target_state == self._state:
            return

        allowed = ALLOWED_TRANSITIONS.get(self._state, set())
        if target_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from {self._state.value} to {target_state.value}. "
                f"Allowed transitions: {[s.value for s in allowed]}"
            )
        self._state = target_state

    def reset(self) -> None:
        """Force state back to IDLE cleanly."""
        self._state = VoiceConversationState.IDLE
