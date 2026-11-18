"""Audio output and speaker playback for Amane.

Provides non-blocking audio playback, immediate playback cancellation (barge-in),
device selection, and graceful recovery from device errors.
"""

from __future__ import annotations

import threading
import time
from typing import Any
import numpy as np
import sounddevice as sd

from amane.voice.audio_format import (
    DEFAULT_SAMPLE_RATE,
    ensure_float32,
    ensure_mono,
    validate_sample_rate,
)
from amane.voice.device_manager import AudioDeviceError, AudioDeviceManager


class AudioOutputError(Exception):
    """Base error for audio playback failures."""


class AudioOutput:
    """Manages audio playback through speakers with cancellation support."""

    def __init__(
        self,
        device: str | int | None = None,
        device_manager: AudioDeviceManager | None = None,
        sd_module: Any = sd,
    ) -> None:
        self.device = device
        self._sd = sd_module
        self._device_manager = device_manager or AudioDeviceManager(sd_module=self._sd)

        self._lock = threading.Lock()
        self._stream: Any | None = None
        self._is_playing = False
        self._stop_event = threading.Event()
        self._playback_thread: threading.Thread | None = None

    @property
    def is_playing(self) -> bool:
        """True if audio is actively playing through speakers."""
        with self._lock:
            return self._is_playing

    def play(
        self,
        audio_data: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        device: str | int | None = None,
        blocking: bool = False,
    ) -> None:
        """Play an in-memory audio buffer through the output device.

        If playback is already running, stops previous playback before starting.

        Args:
            audio_data: 1D or 2D numpy array of audio samples.
            sample_rate: Playback sample rate in Hz.
            device: Optional override output device spec.
            blocking: If True, blocks until playback finishes or is cancelled.
        """
        validate_sample_rate(sample_rate)
        mono_audio = ensure_mono(ensure_float32(audio_data))
        if mono_audio.size == 0:
            return

        # Stop existing playback first to prevent overlapping audio
        self.stop()

        target_device = device if device is not None else self.device
        try:
            device_idx = self._device_manager.resolve_output_device(target_device)
        except AudioDeviceError as exc:
            raise AudioOutputError(f"Failed to resolve output device: {exc}") from exc

        with self._lock:
            self._stop_event.clear()
            self._is_playing = True

            def _playback_worker() -> None:
                """Worker thread executing blocking sounddevice playback with cancellation."""
                try:
                    # We use an OutputStream with callback or direct blocking play
                    self._sd.play(mono_audio, samplerate=sample_rate, device=device_idx)
                    # Poll sounddevice status while monitoring stop_event
                    while self._sd.get_stream() is not None and self._sd.get_stream().active:
                        if self._stop_event.is_set():
                            try:
                                self._sd.stop()
                            except Exception:
                                pass
                            break
                        time.sleep(0.02)
                except Exception:
                    try:
                        self._sd.stop()
                    except Exception:
                        pass
                finally:
                    with self._lock:
                        self._is_playing = False

            self._playback_thread = threading.Thread(
                target=_playback_worker,
                name="AmaneAudioPlaybackThread",
                daemon=True,
            )
            self._playback_thread.start()

        if blocking and self._playback_thread is not None:
            self._playback_thread.join()

    def stop(self) -> None:
        """Immediately stop active audio playback (idempotent)."""
        with self._lock:
            self._stop_event.set()
            try:
                self._sd.stop()
            except Exception:
                pass
            self._is_playing = False

        if (
            self._playback_thread is not None
            and self._playback_thread.is_alive()
            and threading.current_thread() != self._playback_thread
        ):
            self._playback_thread.join(timeout=0.5)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for current playback to finish.

        Returns True if finished, False if timed out.
        """
        thread = self._playback_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return True
