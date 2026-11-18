"""Audio input capture and microphone streaming for Amane.

Provides non-blocking microphone audio recording using sounddevice.InputStream,
with bounded in-memory buffering, start/stop/cancellation, and deterministic cleanup.
"""

from __future__ import annotations

import threading
from typing import Any, Callable
import numpy as np
import sounddevice as sd

from amane.voice.audio_buffer import AudioBuffer
from amane.voice.audio_format import (
    DEFAULT_CHANNELS,
    DEFAULT_DTYPE,
    DEFAULT_SAMPLE_RATE,
    AudioFormatError,
    validate_channels,
    validate_sample_rate,
)
from amane.voice.device_manager import AudioDeviceError, AudioDeviceManager, DeviceNotFoundError


class AudioInputError(Exception):
    """Base error for microphone audio capture failures."""


class StreamAlreadyActiveError(AudioInputError):
    """Raised when start_recording is called while recording is already in progress."""


class AudioInput:
    """Manages microphone audio capture and streaming into an in-memory AudioBuffer."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        device: str | int | None = None,
        max_duration_seconds: float = 30.0,
        device_manager: AudioDeviceManager | None = None,
        sd_module: Any = sd,
    ) -> None:
        validate_sample_rate(sample_rate)
        validate_channels(channels)

        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self.max_duration_seconds = max_duration_seconds
        self._sd = sd_module
        self._device_manager = device_manager or AudioDeviceManager(sd_module=self._sd)

        self._buffer = AudioBuffer(
            sample_rate=self.sample_rate,
            max_duration_seconds=self.max_duration_seconds,
        )
        self._stream: Any | None = None
        self._lock = threading.Lock()
        self._is_recording = False
        self._max_reached_event = threading.Event()

    @property
    def is_recording(self) -> bool:
        """True if microphone capture stream is currently active."""
        with self._lock:
            return self._is_recording

    @property
    def current_duration_seconds(self) -> float:
        """Current duration of recorded audio in the buffer."""
        return self._buffer.duration_seconds

    def start_recording(self) -> None:
        """Start microphone audio capture.

        Initializes sounddevice.InputStream and begins streaming samples into memory.
        Raises:
            StreamAlreadyActiveError: If recording is already active.
            AudioInputError: If the device fails to open or is disconnected.
        """
        with self._lock:
            if self._is_recording:
                raise StreamAlreadyActiveError("Microphone recording is already active.")

            # Clear previous recording buffer
            self._buffer.clear()
            self._max_reached_event.clear()

            # Resolve input device index
            try:
                device_idx = self._device_manager.resolve_input_device(self.device)
            except AudioDeviceError as exc:
                raise AudioInputError(f"Failed to resolve input device: {exc}") from exc

            def _audio_callback(
                indata: np.ndarray,
                frames: int,
                time_info: Any,
                status: sd.CallbackFlags,
            ) -> None:
                """Audio stream callback running on PortAudio worker thread."""
                if status:
                    # Ignore minor overflow/underflow warnings; PortAudio continues
                    pass
                appended = self._buffer.append(indata)
                if self._buffer.is_full:
                    self._max_reached_event.set()

            try:
                self._stream = self._sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype=DEFAULT_DTYPE,
                    device=device_idx,
                    callback=_audio_callback,
                )
                self._stream.start()
                self._is_recording = True
            except Exception as exc:
                self._cleanup_stream_locked()
                raise AudioInputError(f"Failed to open microphone stream: {exc}") from exc

    def stop_recording(self) -> np.ndarray:
        """Stop microphone recording and retrieve the captured audio buffer.

        Returns:
            Concatenated 1D float32 numpy array of audio samples.
        """
        with self._lock:
            if not self._is_recording:
                return self._buffer.get_audio()

            try:
                if self._stream is not None:
                    try:
                        self._stream.stop()
                    except Exception:
                        pass
            finally:
                self._cleanup_stream_locked()
                self._is_recording = False

            return self._buffer.get_audio()

    def cancel_recording(self) -> None:
        """Cancel the active recording immediately and discard all captured samples."""
        with self._lock:
            try:
                if self._stream is not None:
                    try:
                        self._stream.stop()
                    except Exception:
                        pass
            finally:
                self._cleanup_stream_locked()
                self._buffer.clear()
                self._is_recording = False
                self._max_reached_event.clear()

    def get_captured_audio(self) -> np.ndarray:
        """Retrieve copy of currently buffered audio without stopping the stream."""
        return self._buffer.get_audio()

    def _cleanup_stream_locked(self) -> None:
        """Close and discard the PortAudio stream instance."""
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
