"""Isolated Japanese Wake-Word Verification Prototype using Silero VAD + ReazonSpeech INT8 ASR.

Implements a VAD-gated speech endpointing and ASR keyword verification pipeline:
Microphone audio -> Silero VAD -> bounded speech buffer -> endpoint detection -> ReazonSpeech ASR -> text normalization -> wake-word matching.

Recognizes target phrases: 天音, あまね, アマネ, Amane, and Amani.
Strictly CPU-only execution, bounded in-memory processing, zero raw audio persistence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

import numpy as np
import sherpa_onnx

from amane.voice.audio_format import (
    DEFAULT_SAMPLE_RATE,
    ensure_float32,
    ensure_mono,
)
from amane.voice.vad_service import (
    SILERO_SAMPLE_RATE,
    SILERO_WINDOW_SIZE,
    SileroVADService,
    VADResult,
)

logger = logging.getLogger(__name__)

# Target wake-words in Japanese and Latin script
DEFAULT_JAPANESE_WAKE_WORDS: tuple[str, ...] = ("天音", "あまね", "アマネ", "amane", "amani")

# Expected SHA-256 hashes for official ReazonSpeech INT8 assets
REAZONSPEECH_MODEL_DIR_NAME = "reazonspeech-k2-v2"
REAZONSPEECH_ASSETS: dict[str, dict[str, Any]] = {
    "encoder": {
        "filename": "encoder-epoch-99-avg-1.int8.onnx",
        "sha256": "2c7bd08a8a99f9ddd0d9e458456577b1f6279214e51426f114f9eced44c54e1d",
        "size": 154670139,
    },
    "decoder": {
        "filename": "decoder-epoch-99-avg-1.int8.onnx",
        "sha256": "8f0bff94d38797b03b762634ed03211a8e303d06cc4603cdd0cf4199d6eb1485",
        "size": 2959337,
    },
    "joiner": {
        "filename": "joiner-epoch-99-avg-1.int8.onnx",
        "sha256": "49cc7ea1d3d35a40a27442db5e89996da64bf0e683a903dce76e99e57a12e4de",
        "size": 2696970,
    },
    "tokens": {
        "filename": "tokens.txt",
        "sha256": "2c3ac659818a48a0c04010e0593bbc4d7c8a24a054340b01131499c05fd52def",
        "size": 45754,
    },
}


class JapaneseWakeWordError(Exception):
    """Base exception for Japanese wake-word verification errors."""


class ModelVerificationError(JapaneseWakeWordError):
    """Raised when ReazonSpeech model files are missing or corrupt."""


@dataclass(frozen=True)
class JapaneseWakeWordResult:
    """Structured result returned by the Japanese wake-word verifier with rich diagnostics."""

    detected: bool
    keyword: str | None
    raw_text: str
    normalized_text: str
    latency_ms: float
    speech_duration_s: float
    utterance_samples: int
    vad_triggered: bool = True
    vad_start_time_s: float | None = None
    endpoint_time_s: float | None = None
    pre_speech_chunks_retained: int = 0
    audio_peak: float = 0.0
    audio_rms: float = 0.0
    error_message: str | None = None


def normalize_japanese_wake_word_text(text: str) -> str:
    """Normalize Japanese and Latin text for robust wake-word matching.

    Performs NFKC normalization, lowercasing, and removal of Japanese
    and Western punctuation, spaces, and formatting symbols.
    """
    if not text:
        return ""

    # NFKC normalizes fullwidth characters, halfwidth katakana, etc.
    norm = unicodedata.normalize("NFKC", text)
    norm = norm.lower()

    # Remove Japanese and standard punctuation, whitespace, and symbols
    # 「」、。！？・〜…ー \t\r\n etc.
    norm = re.sub(r"[\s\u3000\u3001\u3002\uFF01\uFF1F\u30FB\u301C\u2026\u2014\-\.,!?\"'・〜]+", "", norm)
    return norm


def is_wake_word_match(
    normalized_text: str,
    target_keywords: tuple[str, ...] = DEFAULT_JAPANESE_WAKE_WORDS,
) -> tuple[bool, str | None]:
    """Determine whether normalized text contains an accepted wake word.

    Ensures that matches are true target occurrences (e.g. 「あまね」, 「天音」, "Amane", "Amani")
    and not false partial matches of unrelated Japanese or English words.
    """
    if not normalized_text:
        return False, None

    text_nfkc = unicodedata.normalize("NFKC", normalized_text).lower()
    clean_text = normalize_japanese_wake_word_text(normalized_text)

    for kw in target_keywords:
        kw_clean = normalize_japanese_wake_word_text(kw)
        if not kw_clean:
            continue
        # For Latin-script keywords, enforce non-alphabetic boundaries to prevent
        # false positives in words like "shamanic", "ramani", or "permanence".
        if kw_clean.isascii() and kw_clean.isalpha():
            pattern = r"(?<![a-zA-Z])" + re.escape(kw_clean) + r"(?![a-zA-Z])"
            if re.search(pattern, text_nfkc):
                return True, kw
        else:
            # Japanese script lacks inter-word whitespace; match substring directly
            if kw_clean in clean_text:
                return True, kw

    return False, None


def get_default_reazonspeech_model_dir() -> Path:
    """Resolve the default ReazonSpeech model directory under %LOCALAPPDATA%\\Amane\\models."""
    env_dir = os.environ.get("AMANE_VOICE_REAZONSPEECH_MODEL_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip())

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "models" / REAZONSPEECH_MODEL_DIR_NAME

    return Path.home() / ".local" / "share" / "amane" / "models" / REAZONSPEECH_MODEL_DIR_NAME


class ReazonSpeechModelManager:
    """Validates and manages local ReazonSpeech INT8 ONNX model files."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else get_default_reazonspeech_model_dir()

    def get_paths(self) -> dict[str, Path]:
        """Return resolved paths to the four model assets."""
        return {
            key: self.model_dir / meta["filename"]
            for key, meta in REAZONSPEECH_ASSETS.items()
        }

    def verify_files(self) -> bool:
        """Verify that all four required model assets exist and match SHA-256 checksums."""
        if not self.model_dir.exists():
            raise ModelVerificationError(f"ReazonSpeech model directory not found: {self.model_dir}")

        for key, meta in REAZONSPEECH_ASSETS.items():
            path = self.model_dir / meta["filename"]
            if not path.exists():
                raise ModelVerificationError(f"Missing ReazonSpeech model file: {path}")
            if path.stat().st_size != meta["size"]:
                raise ModelVerificationError(
                    f"Size mismatch for {meta['filename']}: expected {meta['size']}, got {path.stat().st_size}"
                )
            with open(path, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if h != meta["sha256"]:
                raise ModelVerificationError(
                    f"Checksum mismatch for {meta['filename']}: expected {meta['sha256']}, got {h}"
                )

        return True


class JapaneseWakeWordVerifier:
    """Isolated Japanese wake-word verification prototype.

    Connects Silero VAD speech detection to a bounded speech buffer, marks utterance endpoints,
    and invokes sherpa-onnx ReazonSpeech INT8 ASR on CPU to verify wake-word phrases.
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        vad_service: SileroVADService | None = None,
        target_keywords: tuple[str, ...] = DEFAULT_JAPANESE_WAKE_WORDS,
        num_threads: int = 2,
        min_speech_duration_s: float = 0.25,
        max_speech_duration_s: float = 3.5,
        silence_endpoint_duration_s: float = 0.35,
        pre_speech_padding_chunks: int = 10,  # 320ms pre-speech ring buffer to protect initial vowel
    ) -> None:
        self.model_manager = ReazonSpeechModelManager(model_dir)
        self.model_manager.verify_files()
        paths = self.model_manager.get_paths()

        # Initialize sherpa-onnx OfflineRecognizer on CPU
        logger.info("Initializing ReazonSpeech INT8 OfflineRecognizer on CPU...")
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            tokens=str(paths["tokens"]),
            num_threads=num_threads,
            sample_rate=DEFAULT_SAMPLE_RATE,
            feature_dim=80,
            provider="cpu",
        )

        self.vad_service = vad_service or SileroVADService()
        self.target_keywords = target_keywords
        self.min_speech_duration_s = min_speech_duration_s
        self.max_speech_duration_s = max_speech_duration_s
        self.silence_endpoint_duration_s = silence_endpoint_duration_s
        self.pre_speech_padding_chunks = pre_speech_padding_chunks

        # State tracking for chunked streaming
        self._speech_buffer: list[np.ndarray] = []
        self._pre_speech_ring: list[np.ndarray] = []
        self._in_speech: bool = False
        self._consecutive_silence_chunks: int = 0
        self._silence_threshold_chunks: int = max(
            1, int(round(silence_endpoint_duration_s / (SILERO_WINDOW_SIZE / SILERO_SAMPLE_RATE)))
        )
        self._max_buffer_chunks: int = int(
            round(max_speech_duration_s / (SILERO_WINDOW_SIZE / SILERO_SAMPLE_RATE))
        )

        # Diagnostic state tracking
        self._samples_processed_total: int = 0
        self._speech_start_sample: int | None = None
        self._pre_speech_chunks_count: int = 0

    def verify_audio(self, audio: np.ndarray) -> JapaneseWakeWordResult:
        """Directly verify a complete audio buffer for wake-word presence.

        Audio must be canonical 16 kHz mono float32 (or will be coerced).
        """
        if audio is None or len(audio) == 0:
            return JapaneseWakeWordResult(
                detected=False,
                keyword=None,
                raw_text="",
                normalized_text="",
                latency_ms=0.0,
                speech_duration_s=0.0,
                utterance_samples=0,
                vad_triggered=False,
                audio_peak=0.0,
                audio_rms=0.0,
            )

        mono_audio = ensure_mono(audio)
        float_audio = ensure_float32(mono_audio)

        peak = float(np.max(np.abs(float_audio))) if len(float_audio) > 0 else 0.0
        rms = float(np.sqrt(np.mean(float_audio ** 2))) if len(float_audio) > 0 else 0.0
        duration_s = len(float_audio) / DEFAULT_SAMPLE_RATE

        if duration_s < self.min_speech_duration_s:
            return JapaneseWakeWordResult(
                detected=False,
                keyword=None,
                raw_text="",
                normalized_text="",
                latency_ms=0.0,
                speech_duration_s=duration_s,
                utterance_samples=len(float_audio),
                vad_triggered=False,
                audio_peak=peak,
                audio_rms=rms,
            )

        # Pad 200ms silence front and back to ensure clean acoustic boundary for Zipformer feature extractor
        pad = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.2), dtype=np.float32)
        padded_audio = np.concatenate([pad, float_audio, pad])

        t0 = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(DEFAULT_SAMPLE_RATE, padded_audio)
        self.recognizer.decode_stream(stream)
        raw_text = stream.result.text.strip()
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        normalized_text = normalize_japanese_wake_word_text(raw_text)
        detected, keyword = is_wake_word_match(normalized_text, self.target_keywords)

        return JapaneseWakeWordResult(
            detected=detected,
            keyword=keyword,
            raw_text=raw_text,
            normalized_text=normalized_text,
            latency_ms=latency_ms,
            speech_duration_s=duration_s,
            utterance_samples=len(float_audio),
            vad_triggered=True,
            audio_peak=peak,
            audio_rms=rms,
        )

    def accept_chunk(self, chunk: np.ndarray) -> JapaneseWakeWordResult | None:
        """Ingest a 512-sample float32 audio chunk from continuous monitoring.

        Drives Silero VAD state, accumulates bounded speech buffer, detects endpoint,
        and triggers ReazonSpeech verification on speech termination.
        Returns a JapaneseWakeWordResult on endpoint completion, or None if in progress.
        """
        if chunk is None or len(chunk) == 0:
            return None

        mono_chunk = ensure_mono(chunk)
        float_chunk = ensure_float32(mono_chunk)

        self._samples_processed_total += len(float_chunk)

        # Silero VAD evaluation
        vad_res: VADResult = self.vad_service.process_chunk(float_chunk)
        is_speech = vad_res.is_speech

        if not self._in_speech:
            # Maintain pre-speech circular padding ring
            self._pre_speech_ring.append(float_chunk)
            if len(self._pre_speech_ring) > self.pre_speech_padding_chunks:
                self._pre_speech_ring.pop(0)

            if is_speech:
                # Speech onset detected: transfer pre-speech padding into speech buffer
                self._in_speech = True
                self._speech_start_sample = max(0, self._samples_processed_total - len(float_chunk))
                self._pre_speech_chunks_count = len(self._pre_speech_ring)
                self._speech_buffer.extend(self._pre_speech_ring)
                self._pre_speech_ring.clear()
                self._consecutive_silence_chunks = 0
            return None
        else:
            # Currently accumulating speech
            self._speech_buffer.append(float_chunk)

            if not is_speech:
                self._consecutive_silence_chunks += 1
            else:
                self._consecutive_silence_chunks = 0

            # Check if endpoint silence threshold reached or buffer limit exceeded
            endpoint_reached = (
                self._consecutive_silence_chunks >= self._silence_threshold_chunks
                or len(self._speech_buffer) >= self._max_buffer_chunks
            )

            if endpoint_reached:
                # Utterance complete: concatenate buffer and verify
                accumulated_audio = np.concatenate(self._speech_buffer)
                self._speech_buffer.clear()
                self._in_speech = False
                self._consecutive_silence_chunks = 0

                vad_start_s = (
                    self._speech_start_sample / DEFAULT_SAMPLE_RATE
                    if self._speech_start_sample is not None
                    else None
                )
                endpoint_s = self._samples_processed_total / DEFAULT_SAMPLE_RATE
                pre_chunks = self._pre_speech_chunks_count

                # Run verification on the endpointed utterance
                res = self.verify_audio(accumulated_audio)
                return JapaneseWakeWordResult(
                    detected=res.detected,
                    keyword=res.keyword,
                    raw_text=res.raw_text,
                    normalized_text=res.normalized_text,
                    latency_ms=res.latency_ms,
                    speech_duration_s=res.speech_duration_s,
                    utterance_samples=res.utterance_samples,
                    vad_triggered=True,
                    vad_start_time_s=vad_start_s,
                    endpoint_time_s=endpoint_s,
                    pre_speech_chunks_retained=pre_chunks,
                    audio_peak=res.audio_peak,
                    audio_rms=res.audio_rms,
                )

            return None

    def reset(self) -> None:
        """Reset internal buffers, tracking, and VAD state."""
        self._speech_buffer.clear()
        self._pre_speech_ring.clear()
        self._in_speech = False
        self._consecutive_silence_chunks = 0
        self._samples_processed_total = 0
        self._speech_start_sample = None
        self._pre_speech_chunks_count = 0
        if hasattr(self.vad_service, "reset"):
            self.vad_service.reset()
