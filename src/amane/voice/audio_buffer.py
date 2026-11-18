"""In-memory bounded audio buffer for Amane voice processing.

Guarantees thread-safe audio frame accumulation, duration tracking, maximum duration
capping, and immediate in-memory disposal without disk retention.
"""

from __future__ import annotations

import threading
from typing import Sequence
import numpy as np

from amane.voice.audio_format import (
    DEFAULT_DTYPE,
    DEFAULT_SAMPLE_RATE,
    AudioFormatError,
    calculate_duration_seconds,
    ensure_float32,
    ensure_mono,
    validate_sample_rate,
)


class AudioBufferOverflowError(AudioFormatError):
    """Raised when an audio chunk exceeds maximum buffer capacity."""


class AudioBuffer:
    """Thread-safe, in-memory bounded audio accumulator.

    Stores audio frames in volatile RAM as a sequence of float32 mono arrays.
    Enforces a strict upper bound on recording duration to prevent uncontrolled
    memory growth.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        max_duration_seconds: float = 30.0,
    ) -> None:
        validate_sample_rate(sample_rate)
        if max_duration_seconds <= 0:
            raise AudioFormatError(
                f"max_duration_seconds must be positive, got {max_duration_seconds}"
            )

        self.sample_rate = sample_rate
        self.max_duration_seconds = float(max_duration_seconds)
        self.max_samples = int(self.sample_rate * self.max_duration_seconds)

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._total_samples: int = 0

    @property
    def total_samples(self) -> int:
        """Total number of audio samples currently accumulated."""
        with self._lock:
            return self._total_samples

    @property
    def duration_seconds(self) -> float:
        """Current audio duration in seconds."""
        with self._lock:
            return calculate_duration_seconds(self._total_samples, self.sample_rate)

    @property
    def is_full(self) -> bool:
        """Check if buffer has reached or exceeded max duration capacity."""
        with self._lock:
            return self._total_samples >= self.max_samples

    def append(self, chunk: np.ndarray) -> int:
        """Append an audio chunk into the buffer.

        Converts input to mono float32. Cursors chunk if it would exceed max_samples.

        Args:
            chunk: Audio array from recording stream.

        Returns:
            Number of samples actually appended.
        """
        mono_chunk = ensure_mono(ensure_float32(chunk))
        if mono_chunk.size == 0:
            return 0

        with self._lock:
            available_slots = self.max_samples - self._total_samples
            if available_slots <= 0:
                return 0

            if mono_chunk.size > available_slots:
                # Truncate chunk to fit exactly within bounds
                mono_chunk = mono_chunk[:available_slots]

            self._chunks.append(mono_chunk)
            self._total_samples += mono_chunk.size
            return mono_chunk.size

    def get_audio(self) -> np.ndarray:
        """Retrieve the concatenated audio data as a 1D float32 numpy array.

        Returns:
            A new concatenated numpy array containing all accumulated samples.
        """
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=DEFAULT_DTYPE)
            if len(self._chunks) == 1:
                return self._chunks[0].copy()
            return np.concatenate(self._chunks, dtype=DEFAULT_DTYPE)

    def clear(self) -> None:
        """Clear all audio chunks and reset sample count.

        Explicitly de-references accumulated numpy arrays to prompt garbage collection.
        """
        with self._lock:
            self._chunks.clear()
            self._total_samples = 0
