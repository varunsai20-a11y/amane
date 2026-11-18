"""Voice Activity Detection (VAD) service using Silero VAD ONNX on CPU.

Accepts canonical 16 kHz mono float32 audio, maintains recurrent state across
consecutive frames, and yields speech probabilities and binary decisions.
Strictly CPU-only execution without PyTorch or CUDA dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any
import numpy as np

from amane.voice.audio_format import DEFAULT_SAMPLE_RATE, ensure_float32, ensure_mono
from amane.voice.vad_model_manager import (
    DEFAULT_VAD_MODEL_NAME,
    VADModelManager,
    VADModelNotFoundError,
)

logger = logging.getLogger(__name__)

# Silero VAD v5 requires exact chunk window of 512 samples (32 ms at 16 kHz)
# and prepends 64 samples of context from the preceding chunk.
SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SIZE = 512
SILERO_CONTEXT_SIZE = 64
DEFAULT_SPEECH_THRESHOLD = 0.5


class VADAudioError(ValueError):
    """Raised when audio data passed to VAD is empty, malformed, or invalid."""


class VADRuntimeError(RuntimeError):
    """Raised when VAD runtime initialization or inference fails."""


@dataclass(frozen=True)
class VADResult:
    """Structured result for a VAD evaluation chunk."""

    is_speech: bool
    probability: float
    chunk_samples: int = SILERO_WINDOW_SIZE
    sample_rate: int = SILERO_SAMPLE_RATE


class SileroVADService:
    """CPU-only Silero VAD ONNX inference service with recurrent state management."""

    def __init__(
        self,
        model_manager: VADModelManager | None = None,
        model_name: str = DEFAULT_VAD_MODEL_NAME,
        default_threshold: float = DEFAULT_SPEECH_THRESHOLD,
        session: Any | None = None,
    ) -> None:
        """Initialize VAD service with model manager and configuration.

        Args:
            model_manager: VADModelManager instance resolving model path.
            model_name: Name of the VAD model (default: "silero_vad").
            default_threshold: Probability threshold for speech decision (0.0 to 1.0).
            session: Optional pre-configured or mock ONNX inference session.
        """
        self.model_manager = model_manager or VADModelManager()
        self.model_name = model_name
        self.default_threshold = default_threshold
        self._session = session
        self._is_initialized = session is not None

        # Recurrent state: shape (2, batch_size=1, 128) float32
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        # Context buffer from previous frame: shape (1, 64) float32
        self._context = np.zeros((1, SILERO_CONTEXT_SIZE), dtype=np.float32)

    @property
    def is_initialized(self) -> bool:
        """True if the ONNX session is loaded and ready for inference."""
        return self._is_initialized

    def reset_state(self) -> None:
        """Reset internal recurrent state and context window to zeros."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT_SIZE), dtype=np.float32)

    def is_available(self) -> bool:
        """Check if model asset and runtime are available for inference."""
        if self._session is not None:
            return True
        try:
            import onnxruntime  # noqa: F401
            return self.model_manager.is_model_available(self.model_name)
        except ImportError:
            return False

    def initialize(self) -> None:
        """Initialize the ONNX Runtime session strictly on CPU.

        Raises:
            VADRuntimeError: If onnxruntime is missing or initialization fails.
            VADModelNotFoundError: If model file is not found on disk.
        """
        if self._is_initialized:
            return

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise VADRuntimeError(
                f"onnxruntime Python package is not installed: {exc}. "
                "Install onnxruntime to enable physical VAD inference."
            ) from exc

        model_path = self.model_manager.validate_model(self.model_name)

        # Configure session strictly for CPU execution
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = True

        try:
            self._session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
            # Verify that only CPU provider is active
            active_providers = self._session.get_providers()
            if "CPUExecutionProvider" not in active_providers:
                raise VADRuntimeError(f"CPUExecutionProvider is not available. Active: {active_providers}")

            self._is_initialized = True
            self.reset_state()
            logger.info("SileroVADService: initialized on CPU (path=%s)", model_path)
        except Exception as exc:
            self._is_initialized = False
            self._session = None
            if isinstance(exc, VADRuntimeError):
                raise
            raise VADRuntimeError(f"Failed to initialize Silero VAD ONNX session: {exc}") from exc

    def close(self) -> None:
        """Release session and reset memory buffers."""
        self._session = None
        self._is_initialized = False
        self.reset_state()

    def process_chunk(
        self,
        chunk: np.ndarray,
        sample_rate: int = SILERO_SAMPLE_RATE,
        threshold: float | None = None,
    ) -> VADResult:
        """Evaluate a single 512-sample audio chunk and update recurrent state.

        Args:
            chunk: Audio array (512 float32 samples at 16 kHz).
            sample_rate: Sample rate in Hz (must be 16000).
            threshold: Speech decision threshold (defaults to default_threshold).

        Returns:
            VADResult with speech probability and boolean classification.

        Raises:
            VADAudioError: If chunk shape, type, or sample rate is invalid.
            VADRuntimeError: If runtime is not initialized.
        """
        if not self._is_initialized or self._session is None:
            self.initialize()

        if sample_rate != SILERO_SAMPLE_RATE:
            raise VADAudioError(
                f"Unsupported sample rate {sample_rate} Hz. Silero VAD requires {SILERO_SAMPLE_RATE} Hz."
            )

        if chunk is None or chunk.size == 0:
            raise VADAudioError("Audio chunk is empty or None.")

        if np.isnan(chunk).any() or np.isinf(chunk).any():
            raise VADAudioError("Audio chunk contains NaN or Infinite values.")

        # Ensure float32 mono
        chunk_clean = ensure_float32(ensure_mono(chunk))

        if chunk_clean.size != SILERO_WINDOW_SIZE:
            raise VADAudioError(
                f"Audio chunk must contain exactly {SILERO_WINDOW_SIZE} samples (got {chunk_clean.size})."
            )

        # Normalize audio amplitude if not already in [-1.0, 1.0] range
        max_val = float(np.max(np.abs(chunk_clean)))
        if max_val > 1.0:
            chunk_clean = chunk_clean / max_val

        # Reshape to (1, 512)
        chunk_2d = np.expand_dims(chunk_clean, axis=0)

        # Prepend 64 samples of context from previous frame -> (1, 576)
        x = np.concatenate([self._context, chunk_2d], axis=1).astype(np.float32)

        inputs = {
            "input": x,
            "state": self._state,
            "sr": np.array(SILERO_SAMPLE_RATE, dtype=np.int64),
        }

        try:
            outputs = self._session.run(None, inputs)
            prob_raw = float(np.asarray(outputs[0]).flat[0])
            new_state = outputs[1]
        except Exception as exc:
            raise VADRuntimeError(f"Silero VAD ONNX inference step failed: {exc}") from exc

        # Clamp probability to [0.0, 1.0]
        prob = max(0.0, min(1.0, prob_raw))

        # Update context buffer and recurrent state for next chunk
        self._context = chunk_2d[:, -SILERO_CONTEXT_SIZE:]
        self._state = new_state

        active_threshold = threshold if threshold is not None else self.default_threshold
        is_speech = prob >= active_threshold

        return VADResult(
            is_speech=is_speech,
            probability=round(prob, 4),
            chunk_samples=SILERO_WINDOW_SIZE,
            sample_rate=SILERO_SAMPLE_RATE,
        )

    def process_buffer(
        self,
        audio_data: np.ndarray,
        sample_rate: int = SILERO_SAMPLE_RATE,
        threshold: float | None = None,
        reset_state_first: bool = True,
    ) -> list[VADResult]:
        """Process an arbitrary length audio buffer by slicing into 512-sample chunks.

        Maintains sequential recurrent state across all chunks in the buffer.
        Trailing samples that do not fill a complete 512-sample window are zero-padded.

        Args:
            audio_data: Audio array of arbitrary duration.
            sample_rate: Sample rate in Hz (16000 required).
            threshold: Decision threshold.
            reset_state_first: If True, resets recurrent state before processing.

        Returns:
            List of VADResult for each 512-sample chunk.
        """
        if audio_data is None or audio_data.size == 0:
            raise VADAudioError("Audio buffer is empty or None.")

        if np.isnan(audio_data).any() or np.isinf(audio_data).any():
            raise VADAudioError("Audio buffer contains NaN or Infinite values.")

        if reset_state_first:
            self.reset_state()

        clean_audio = ensure_float32(ensure_mono(audio_data))
        total_samples = clean_audio.size

        # Pad with zeros if necessary to make integer multiple of 512
        remainder = total_samples % SILERO_WINDOW_SIZE
        if remainder > 0:
            pad_len = SILERO_WINDOW_SIZE - remainder
            clean_audio = np.pad(clean_audio, (0, pad_len), mode="constant")
            total_samples = clean_audio.size

        results: list[VADResult] = []
        num_chunks = total_samples // SILERO_WINDOW_SIZE

        for i in range(num_chunks):
            start = i * SILERO_WINDOW_SIZE
            end = start + SILERO_WINDOW_SIZE
            chunk = clean_audio[start:end]
            res = self.process_chunk(chunk, sample_rate=sample_rate, threshold=threshold)
            results.append(res)

        return results

    def has_speech(
        self,
        audio_data: np.ndarray,
        sample_rate: int = SILERO_SAMPLE_RATE,
        threshold: float | None = None,
        min_speech_chunks: int = 2,
    ) -> bool:
        """Convenience method returning True if buffer contains recognizable speech.

        Args:
            audio_data: Audio buffer.
            sample_rate: Sample rate (16000).
            threshold: Speech threshold.
            min_speech_chunks: Minimum consecutive or total speech chunks required.
        """
        try:
            results = self.process_buffer(
                audio_data,
                sample_rate=sample_rate,
                threshold=threshold,
                reset_state_first=True,
            )
            speech_count = sum(1 for r in results if r.is_speech)
            return speech_count >= min_speech_chunks
        except VADAudioError:
            return False
