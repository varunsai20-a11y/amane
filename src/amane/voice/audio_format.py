"""Audio format specifications, validation, and conversion utilities for Amane.

Defines canonical audio format representations for Whisper STT and VOICEVOX TTS
integration, duration calculation, and audio validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


class AudioFormatError(ValueError):
    """Raised when audio data or format parameters fail validation."""


# Canonical Audio Constants
# Whisper models expect 16 kHz mono float32 audio normalized to [-1.0, 1.0].
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = np.float32

# Validation constraints
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000
ALLOWED_CHANNELS = (1, 2)


@dataclass(frozen=True)
class AudioFormat:
    """Canonical audio format specification."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    channels: int = DEFAULT_CHANNELS
    dtype: type = DEFAULT_DTYPE

    def __post_init__(self) -> None:
        validate_sample_rate(self.sample_rate)
        validate_channels(self.channels)


def validate_sample_rate(sample_rate: int) -> None:
    """Validate sample rate is an integer within supported bounds."""
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool):
        raise AudioFormatError(f"Sample rate must be an integer, got {type(sample_rate).__name__}")
    if sample_rate < MIN_SAMPLE_RATE or sample_rate > MAX_SAMPLE_RATE:
        raise AudioFormatError(
            f"Sample rate {sample_rate} Hz out of bounds ({MIN_SAMPLE_RATE} - {MAX_SAMPLE_RATE} Hz)"
        )


def validate_channels(channels: int) -> None:
    """Validate channel count is 1 (mono) or 2 (stereo)."""
    if not isinstance(channels, int) or isinstance(channels, bool):
        raise AudioFormatError(f"Channel count must be an integer, got {type(channels).__name__}")
    if channels not in ALLOWED_CHANNELS:
        raise AudioFormatError(
            f"Unsupported channel count {channels}. Must be 1 (mono) or 2 (stereo)."
        )


def calculate_duration_seconds(num_samples: int, sample_rate: int) -> float:
    """Calculate audio duration in seconds given sample count and sample rate."""
    if sample_rate <= 0:
        raise AudioFormatError(f"Sample rate must be positive, got {sample_rate}")
    if num_samples < 0:
        raise AudioFormatError(f"Sample count cannot be negative, got {num_samples}")
    return round(float(num_samples) / float(sample_rate), 4)


def ensure_mono(audio_data: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio data to 1D mono float32 array.

    If input is already 1D, returns the array flattened. If 2D with shape (N, C),
    averages across channels to produce (N,).
    """
    if not isinstance(audio_data, np.ndarray):
        raise AudioFormatError(f"Expected numpy.ndarray, got {type(audio_data).__name__}")

    if audio_data.size == 0:
        return np.zeros(0, dtype=DEFAULT_DTYPE)

    if audio_data.ndim == 1:
        return audio_data.astype(DEFAULT_DTYPE)
    elif audio_data.ndim == 2:
        if audio_data.shape[1] == 1:
            return audio_data[:, 0].astype(DEFAULT_DTYPE)
        # Average across channels
        return np.mean(audio_data, axis=1, dtype=DEFAULT_DTYPE)
    else:
        raise AudioFormatError(
            f"Unsupported audio array dimension {audio_data.ndim}. Expected 1D or 2D."
        )


def ensure_float32(audio_data: np.ndarray) -> np.ndarray:
    """Ensure audio data is float32 normalized to [-1.0, 1.0].

    Converts int16, int32, or float64 to float32 normalized representation.
    """
    if not isinstance(audio_data, np.ndarray):
        raise AudioFormatError(f"Expected numpy.ndarray, got {type(audio_data).__name__}")

    if audio_data.size == 0:
        return np.zeros(0, dtype=DEFAULT_DTYPE)

    if audio_data.dtype == np.int16:
        return (audio_data.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    elif audio_data.dtype == np.int32:
        return (audio_data.astype(np.float32) / 2147483648.0).clip(-1.0, 1.0)
    elif audio_data.dtype == np.float32:
        return np.clip(audio_data, -1.0, 1.0)
    elif audio_data.dtype == np.float64:
        return np.clip(audio_data.astype(np.float32), -1.0, 1.0)
    else:
        return audio_data.astype(DEFAULT_DTYPE)
