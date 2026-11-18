"""Wake-Word Detection Service using sherpa-onnx Zipformer KWS on CPU.

Accepts canonical 16 kHz mono float32 audio, maintains streaming transducer state,
spots the configured keyword (default: "Amane"), and returns structured detection results.
Optionally integrates Silero VAD as a speech gate to conserve CPU cycles.
Strictly offline and CPU-only execution without PyTorch or CUDA dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any
import numpy as np

from amane.voice.audio_format import DEFAULT_SAMPLE_RATE, ensure_float32, ensure_mono
from amane.voice.kws_model_manager import (
    DEFAULT_KWS_MODEL_NAME,
    KWSModelManager,
    KWSModelNotFoundError,
    KWSModelPaths,
)
from amane.voice.vad_service import SileroVADService

logger = logging.getLogger(__name__)

DEFAULT_WAKE_WORD = "Amane"
DEFAULT_WAKE_WORDS: tuple[str, ...] = ("Amane", "Amani")
WAKE_WORD_ALIASES: dict[str, tuple[str, ...]] = {
    "amane": ("Amane", "Amani"),
    "amani": ("Amane", "Amani"),
}
DEFAULT_KEYWORDS_SCORE = 1.5
DEFAULT_KEYWORDS_THRESHOLD = 0.25
DEFAULT_NUM_THREADS = 2
KWS_SAMPLE_RATE = 16000


class WakeWordError(Exception):
    """Base exception for wake-word detection errors."""


class WakeWordAudioError(ValueError, WakeWordError):
    """Raised when audio data passed to wake-word spotter is invalid, empty, or malformed."""


class WakeWordRuntimeError(RuntimeError, WakeWordError):
    """Raised when runtime initialization or inference fails."""


@dataclass(frozen=True)
class WakeWordResult:
    """Structured result returned by the wake-word detection service."""

    detected: bool
    keyword: str = ""
    timestamp_seconds: float = 0.0
    tokens: list[str] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    vad_speech_detected: bool | None = None


class SherpaWakeWordService:
    """Offline streaming wake-word spotter powered by sherpa-onnx Zipformer KWS."""

    def __init__(
        self,
        model_manager: KWSModelManager | None = None,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        keyword: str = DEFAULT_WAKE_WORD,
        keywords_score: float = DEFAULT_KEYWORDS_SCORE,
        keywords_threshold: float = DEFAULT_KEYWORDS_THRESHOLD,
        num_threads: int = DEFAULT_NUM_THREADS,
        use_int8: bool = False,
        vad_service: SileroVADService | None = None,
        enable_vad_gate: bool = False,
        spotter: Any | None = None,
        custom_keywords_file: Path | str | None = None,
    ) -> None:
        """Initialize wake-word service with model manager and configuration.

        Args:
            model_manager: KWSModelManager instance resolving model paths.
            model_name: KWS model identifier.
            keyword: Trigger word (e.g. "Amane").
            keywords_score: Boosting score for keyword tokens (default: 1.5).
            keywords_threshold: Trigger threshold probability (default: 0.25).
            num_threads: Number of CPU threads for inference (default: 2).
            use_int8: If True, uses INT8 quantized ONNX models.
            vad_service: Optional SileroVADService instance for speech gating.
            enable_vad_gate: If True, gates decoding through VAD to save CPU.
            spotter: Optional pre-configured or mock KeywordSpotter instance.
        """
        self.model_manager = model_manager or KWSModelManager()
        self.model_name = model_name
        self.keyword = keyword.strip()
        self.keywords_score = float(keywords_score)
        self.keywords_threshold = float(keywords_threshold)
        self.num_threads = max(1, int(num_threads))
        self.use_int8 = use_int8
        self.vad_service = vad_service
        self.enable_vad_gate = enable_vad_gate

        self._spotter = spotter
        self._stream: Any | None = None
        self._is_initialized = spotter is not None
        self._paths: KWSModelPaths | None = None
        self._keywords_file: Path | None = None
        self._custom_keywords_file: Path | str | None = custom_keywords_file
        self._total_samples_processed = 0

    @property
    def is_initialized(self) -> bool:
        """True if the keyword spotter and streaming decoder are initialized."""
        return self._is_initialized

    def is_available(self) -> bool:
        """Check if sherpa_onnx and required model files are available."""
        if self._spotter is not None:
            return True
        try:
            import sherpa_onnx  # noqa: F401
            return self.model_manager.is_model_available(self.model_name, use_int8=self.use_int8)
        except ImportError:
            return False

    def initialize(self) -> None:
        """Initialize the sherpa-onnx KeywordSpotter strictly on CPU.

        Raises:
            WakeWordRuntimeError: If sherpa_onnx is missing or initialization fails.
            KWSModelNotFoundError: If required model files are missing on disk.
        """
        if self._is_initialized and self._spotter is not None:
            return

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise WakeWordRuntimeError(
                f"sherpa_onnx Python package is not installed: {exc}. "
                "Install sherpa-onnx to enable wake-word detection."
            ) from exc

        # Validate model assets on disk
        self._paths = self.model_manager.validate_model(
            model_name=self.model_name,
            use_int8=self.use_int8,
            verify_checksums=False,
        )

        # Generate keywords file formatted for the Zipformer KWS transducer (or use custom)
        if self._custom_keywords_file is not None and Path(self._custom_keywords_file).is_file():
            self._keywords_file = Path(self._custom_keywords_file)
        else:
            # Resolve target keywords including canonical aliases
            kw_input = self.keyword
            if isinstance(kw_input, str):
                target_kws = list(WAKE_WORD_ALIASES.get(kw_input.strip().lower(), (kw_input.strip(),)))
            else:
                target_kws = []
                for k in kw_input:
                    k_str = str(k).strip()
                    target_kws.extend(WAKE_WORD_ALIASES.get(k_str.lower(), (k_str,)))
            self._keywords_file = self.model_manager.create_keywords_file(
                keywords=target_kws,
                model_name=self.model_name,
                boost_score=self.keywords_score,
                threshold=self.keywords_threshold,
            )

        try:
            self._spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(self._paths.tokens),
                encoder=str(self._paths.encoder),
                decoder=str(self._paths.decoder),
                joiner=str(self._paths.joiner),
                keywords_file=str(self._keywords_file),
                num_threads=self.num_threads,
                sample_rate=KWS_SAMPLE_RATE,
                keywords_score=self.keywords_score,
                keywords_threshold=self.keywords_threshold,
                provider="cpu",
            )
            self._stream = self._spotter.create_stream()
            self._is_initialized = True
            self._total_samples_processed = 0
            logger.info("SherpaWakeWordService: initialized on CPU (keyword=%s)", self.keyword)
        except Exception as exc:
            self._is_initialized = False
            self._spotter = None
            self._stream = None
            raise WakeWordRuntimeError(f"Failed to initialize sherpa-onnx KeywordSpotter: {exc}") from exc

    def reset(self) -> None:
        """Reset the streaming decoder and tracking counters."""
        if self._spotter is not None and self._stream is not None:
            try:
                self._spotter.reset_stream(self._stream)
            except Exception:
                # If reset_stream fails, recreate a fresh stream
                self._stream = self._spotter.create_stream()
        self._total_samples_processed = 0

    def close(self) -> None:
        """Release spotter resources and streams."""
        self._stream = None
        self._spotter = None
        self._is_initialized = False
        self._total_samples_processed = 0

    def accept_audio(
        self,
        chunk: np.ndarray,
        sample_rate: int = KWS_SAMPLE_RATE,
    ) -> WakeWordResult:
        """Feed a single audio chunk into the streaming spotter.

        Args:
            chunk: Audio array (float32 mono, e.g. 512, 1024, or 1600 samples).
            sample_rate: Audio sampling rate in Hz (must be 16000).

        Returns:
            WakeWordResult indicating whether keyword completion occurred.

        Raises:
            WakeWordAudioError: If audio is empty, invalid, NaN/Inf, or unsupported rate.
            WakeWordRuntimeError: If spotter runtime is not initialized.
        """
        if not self._is_initialized or self._spotter is None or self._stream is None:
            self.initialize()

        if sample_rate != KWS_SAMPLE_RATE:
            raise WakeWordAudioError(
                f"Unsupported sample rate {sample_rate} Hz. Wake-word spotter requires {KWS_SAMPLE_RATE} Hz."
            )

        if chunk is None or chunk.size == 0:
            raise WakeWordAudioError("Audio chunk is empty or None.")

        if np.isnan(chunk).any() or np.isinf(chunk).any():
            raise WakeWordAudioError("Audio chunk contains NaN or Infinite values.")

        clean_chunk = ensure_float32(ensure_mono(chunk))
        self._total_samples_processed += clean_chunk.size

        # Optional VAD gating
        vad_speech: bool | None = None
        if self.enable_vad_gate and self.vad_service is not None:
            try:
                vad_res = self.vad_service.process_chunk(clean_chunk, sample_rate=sample_rate)
                vad_speech = vad_res.is_speech
                # If silence and no previous speech state, skip feeding to decoder
                if not vad_speech:
                    return WakeWordResult(
                        detected=False,
                        vad_speech_detected=False,
                    )
            except Exception:
                # Fall back to decoding if VAD chunk size mismatch or error
                pass

        # Feed waveform into stream
        self._stream.accept_waveform(sample_rate, clean_chunk)

        # Decode available transducer frames
        detected_keyword = ""
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            res = self._spotter.get_result(self._stream)
            if res:
                detected_keyword = res
                break

        if detected_keyword:
            tokens = self._spotter.tokens(self._stream) if hasattr(self._spotter, "tokens") else []
            timestamps = self._spotter.timestamps(self._stream) if hasattr(self._spotter, "timestamps") else []
            current_time = round(self._total_samples_processed / KWS_SAMPLE_RATE, 3)

            # Reset stream immediately after keyword detection as required by sherpa-onnx
            self._spotter.reset_stream(self._stream)

            return WakeWordResult(
                detected=True,
                keyword=detected_keyword,
                timestamp_seconds=current_time,
                tokens=list(tokens),
                timestamps=list(timestamps),
                vad_speech_detected=vad_speech,
            )

        return WakeWordResult(
            detected=False,
            vad_speech_detected=vad_speech,
        )

    def process_buffer(
        self,
        audio_data: np.ndarray,
        sample_rate: int = KWS_SAMPLE_RATE,
        chunk_size: int = 512,
        add_tail_padding: bool = True,
        reset_first: bool = True,
    ) -> list[WakeWordResult]:
        """Process an entire audio buffer incrementally to simulate streaming audio.

        Args:
            audio_data: Audio array of arbitrary duration.
            sample_rate: Sample rate in Hz (16000 required).
            chunk_size: Chunk size in samples (default: 512 = 32 ms).
            add_tail_padding: If True, adds 0.66s silence padding at the end to flush decoder.
            reset_first: If True, resets decoder stream before processing.

        Returns:
            List of WakeWordResult for each chunk where detection was evaluated.
        """
        if reset_first:
            self.reset()

        if audio_data is None or audio_data.size == 0:
            raise WakeWordAudioError("Audio buffer is empty or None.")

        clean_audio = ensure_float32(ensure_mono(audio_data))
        results: list[WakeWordResult] = []

        # Slice into chunks
        total_samples = clean_audio.size
        for start in range(0, total_samples, chunk_size):
            end = min(start + chunk_size, total_samples)
            chunk = clean_audio[start:end]
            res = self.accept_audio(chunk, sample_rate=sample_rate)
            if res.detected:
                results.append(res)

        # Tail padding if requested (flushes any pending frames in Zipformer)
        if add_tail_padding and self._spotter is not None and self._stream is not None:
            tail = np.zeros(int(0.66 * sample_rate), dtype=np.float32)
            self._stream.accept_waveform(sample_rate, tail)
            self._stream.input_finished()
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
                res_str = self._spotter.get_result(self._stream)
                if res_str:
                    tokens = self._spotter.tokens(self._stream) if hasattr(self._spotter, "tokens") else []
                    timestamps = (
                        self._spotter.timestamps(self._stream) if hasattr(self._spotter, "timestamps") else []
                    )
                    results.append(
                        WakeWordResult(
                            detected=True,
                            keyword=res_str,
                            timestamp_seconds=round(self._total_samples_processed / sample_rate, 3),
                            tokens=list(tokens),
                            timestamps=list(timestamps),
                        )
                    )
                    self._spotter.reset_stream(self._stream)

        return results

    def is_keyword_detected(
        self,
        audio_data: np.ndarray,
        sample_rate: int = KWS_SAMPLE_RATE,
        chunk_size: int = 512,
    ) -> bool:
        """Convenience method returning True if buffer triggers the keyword."""
        results = self.process_buffer(
            audio_data,
            sample_rate=sample_rate,
            chunk_size=chunk_size,
            add_tail_padding=True,
            reset_first=True,
        )
        return any(r.detected for r in results)
