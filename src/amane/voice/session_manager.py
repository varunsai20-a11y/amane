"""Voice session lifecycle and state machine management for Amane.

Orchestrates AudioInput and AudioOutput through explicit state transitions:
IDLE -> RECORDING -> RECORDED -> PLAYING -> STOPPING -> ERROR.
"""

from __future__ import annotations

from enum import Enum
import threading
from typing import Any
import numpy as np

from amane.voice.audio_format import DEFAULT_SAMPLE_RATE, calculate_duration_seconds
from amane.voice.audio_input import AudioInput, AudioInputError
from amane.voice.audio_output import AudioOutput, AudioOutputError


class AudioSessionState(str, Enum):
    """Explicit lifecycle states for an audio interaction session."""

    IDLE = "IDLE"
    RECORDING = "RECORDING"
    RECORDED = "RECORDED"
    PLAYING = "PLAYING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


class VoiceSessionError(Exception):
    """Base exception for voice session errors."""


class InvalidSessionStateError(VoiceSessionError):
    """Raised when an operation is requested in an incompatible lifecycle state."""


class AudioTooShortError(VoiceSessionError):
    """Raised when a recording is rejected because its duration is below minimum threshold."""


class VoiceSessionManager:
    """Manages audio session lifecycle states, capture, playback, and error transitions."""

    def __init__(
        self,
        audio_input: AudioInput | None = None,
        audio_output: AudioOutput | None = None,
        min_recording_seconds: float = 0.3,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.audio_input = audio_input or AudioInput(sample_rate=sample_rate)
        self.audio_output = audio_output or AudioOutput()
        self.min_recording_seconds = float(min_recording_seconds)
        self.sample_rate = sample_rate

        self._state = AudioSessionState.IDLE
        self._lock = threading.Lock()
        self._last_recording: np.ndarray | None = None
        self._last_error_message: str | None = None

    @property
    def state(self) -> AudioSessionState:
        """Current session lifecycle state."""
        with self._lock:
            return self._state

    @property
    def last_recording(self) -> np.ndarray | None:
        """The most recently recorded audio buffer (in-memory only)."""
        with self._lock:
            return self._last_recording

    @property
    def last_duration_seconds(self) -> float:
        """Duration in seconds of the most recently recorded buffer."""
        with self._lock:
            if self._last_recording is None:
                return 0.0
            return calculate_duration_seconds(len(self._last_recording), self.sample_rate)

    @property
    def last_error(self) -> str | None:
        """Last encountered error message, if in ERROR state."""
        with self._lock:
            return self._last_error_message

    def start_recording(self) -> None:
        """Begin audio recording turn.

        Allowed from: IDLE, RECORDED.
        Transitions to: RECORDING.
        """
        with self._lock:
            if self._state not in (AudioSessionState.IDLE, AudioSessionState.RECORDED):
                raise InvalidSessionStateError(
                    f"Cannot start recording while in {self._state.value} state."
                )

            # Ensure any active playback is stopped
            self.audio_output.stop()

            try:
                self.audio_input.start_recording()
                self._state = AudioSessionState.RECORDING
                self._last_recording = None
                self._last_error_message = None
            except Exception as exc:
                self._state = AudioSessionState.ERROR
                self._last_error_message = str(exc)
                raise VoiceSessionError(f"Failed to start recording: {exc}") from exc

    def stop_recording(self) -> np.ndarray:
        """Stop recording and finalize the audio buffer.

        Allowed from: RECORDING.
        Transitions to: RECORDED (if duration >= min_recording_seconds) or IDLE (if rejected).

        Returns:
            Captured 1D float32 audio samples.
        """
        with self._lock:
            if self._state != AudioSessionState.RECORDING:
                raise InvalidSessionStateError(
                    f"Cannot stop recording while in {self._state.value} state."
                )

            try:
                audio = self.audio_input.stop_recording()
            except Exception as exc:
                self._state = AudioSessionState.ERROR
                self._last_error_message = str(exc)
                raise VoiceSessionError(f"Error while stopping recording: {exc}") from exc

            duration = calculate_duration_seconds(len(audio), self.sample_rate)
            if duration < self.min_recording_seconds:
                self._state = AudioSessionState.IDLE
                self._last_recording = None
                raise AudioTooShortError(
                    f"Recording duration ({duration:.2f}s) is below minimum threshold ({self.min_recording_seconds:.2f}s)."
                )

            self._state = AudioSessionState.RECORDED
            self._last_recording = audio
            return audio

    def cancel_recording(self) -> None:
        """Cancel active recording and discard buffered audio.

        Allowed from: RECORDING.
        Transitions to: STOPPING -> IDLE.
        """
        with self._lock:
            if self._state != AudioSessionState.RECORDING:
                # Idempotent if already IDLE
                if self._state == AudioSessionState.IDLE:
                    return
                raise InvalidSessionStateError(
                    f"Cannot cancel recording while in {self._state.value} state."
                )

            self._state = AudioSessionState.STOPPING
            try:
                self.audio_input.cancel_recording()
            finally:
                self._state = AudioSessionState.IDLE
                self._last_recording = None

    def play_recorded(self, blocking: bool = False) -> None:
        """Play the most recently recorded audio buffer through speakers.

        Allowed from: RECORDED.
        Transitions to: PLAYING.
        """
        with self._lock:
            if self._state != AudioSessionState.RECORDED:
                raise InvalidSessionStateError(
                    f"Cannot play recorded audio while in {self._state.value} state."
                )
            if self._last_recording is None or len(self._last_recording) == 0:
                raise VoiceSessionError("No recorded audio buffer available for playback.")

            audio_data = self._last_recording

        # Play outside lock to allow state updates
        try:
            self.audio_output.play(
                audio_data=audio_data,
                sample_rate=self.sample_rate,
                blocking=blocking,
            )
            with self._lock:
                self._state = AudioSessionState.PLAYING
        except Exception as exc:
            with self._lock:
                self._state = AudioSessionState.ERROR
                self._last_error_message = str(exc)
            raise VoiceSessionError(f"Playback failed: {exc}") from exc

    def stop_playback(self) -> None:
        """Stop active audio playback immediately.

        Transitions to: STOPPING -> IDLE.
        """
        with self._lock:
            if self._state != AudioSessionState.PLAYING:
                # Idempotent
                return
            self._state = AudioSessionState.STOPPING

        try:
            self.audio_output.stop()
        finally:
            with self._lock:
                # Return to RECORDED if we still hold the buffer, otherwise IDLE
                self._state = (
                    AudioSessionState.RECORDED
                    if self._last_recording is not None
                    else AudioSessionState.IDLE
                )

    def reset(self) -> None:
        """Forcibly stop all streams, clear buffers, and reset state to IDLE."""
        with self._lock:
            self._state = AudioSessionState.STOPPING

        try:
            self.audio_input.cancel_recording()
        except Exception:
            pass

        try:
            self.audio_output.stop()
        except Exception:
            pass

        with self._lock:
            self._state = AudioSessionState.IDLE
            self._last_recording = None
            self._last_error_message = None
