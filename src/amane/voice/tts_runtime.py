"""VOICEVOX Core execution runtime for local CPU speech synthesis in Amane.

Provides lifecycle management, ONNX Runtime dynamic library loading, Open JTalk integration,
model loading, and CPU-only synthesis execution.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from amane.voice.tts_model_manager import (
    TTSModelError,
    TTSModelManager,
    TTSModelNotFoundError,
)


class TTSRuntimeError(Exception):
    """Base exception for TTS runtime errors."""


class TTSInitializationError(TTSRuntimeError):
    """Raised when initializing the VOICEVOX Core engine fails."""


class TTSSynthesisError(TTSRuntimeError):
    """Raised when speech synthesis fails during inference."""


class VoicevoxRuntime:
    """Manages the VOICEVOX Core CPU synthesis runtime and model lifecycle."""

    def __init__(
        self,
        model_manager: TTSModelManager | None = None,
        acceleration_mode: str = "CPU",
    ) -> None:
        self.model_manager = model_manager or TTSModelManager()
        self.acceleration_mode = acceleration_mode

        self._lock = threading.Lock()
        self._synthesizer: Any | None = None
        self._ort: Any | None = None
        self._open_jtalk: Any | None = None
        self._loaded_models: set[str] = set()
        self._is_initialized = False

    @property
    def is_initialized(self) -> bool:
        """True if the VOICEVOX synthesizer is initialized and ready for inference."""
        with self._lock:
            return self._is_initialized

    def is_available(self) -> bool:
        """Check if voicevox_core library and required assets are available."""
        try:
            import voicevox_core  # noqa: F401
            return self.model_manager.is_ready()
        except ImportError:
            return False

    def initialize(self) -> None:
        """Initialize the VOICEVOX Core runtime on CPU.

        Loads ONNX Runtime, Open JTalk dictionary, and pre-trained voice models.
        """
        with self._lock:
            if self._is_initialized:
                return

            try:
                import voicevox_core
                from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile
            except ImportError as exc:
                raise TTSInitializationError(
                    f"voicevox_core Python package is not installed: {exc}"
                ) from exc

            # 1. Resolve asset paths
            try:
                ort_path = self.model_manager.get_onnxruntime_path()
                dict_path = self.model_manager.get_open_jtalk_dict_path()
            except TTSModelError as exc:
                raise TTSInitializationError(f"Failed to resolve VOICEVOX assets: {exc}") from exc

            # 2. Load ONNX Runtime & Open JTalk
            try:
                self._ort = Onnxruntime.load_once(filename=str(ort_path))
                self._open_jtalk = OpenJtalk(str(dict_path))
            except Exception as exc:
                raise TTSInitializationError(
                    f"Failed to load ONNX Runtime or Open JTalk dictionary: {exc}"
                ) from exc

            # 3. Create Synthesizer on CPU
            try:
                self._synthesizer = Synthesizer(
                    self._ort,
                    self._open_jtalk,
                    acceleration_mode=self.acceleration_mode,
                )
            except Exception as exc:
                raise TTSInitializationError(
                    f"Failed to initialize Synthesizer with mode={self.acceleration_mode}: {exc}"
                ) from exc

            # 4. Load Models (1.vvm for Meimei Himari, 0.vvm for Shikoku Metan)
            models_to_load = ["1.vvm", "0.vvm"]
            loaded_any = False
            for model_name in models_to_load:
                try:
                    m_path = self.model_manager.get_model_path(model_name)
                    with VoiceModelFile.open(m_path) as vmf:
                        self._synthesizer.load_voice_model(vmf)
                    self._loaded_models.add(model_name)
                    loaded_any = True
                except (TTSModelNotFoundError, Exception):
                    # Continue trying other models
                    pass

            if not loaded_any:
                raise TTSInitializationError(
                    "No VOICEVOX voice models (.vvm) could be loaded. "
                    f"Checked {models_to_load} in {self.model_manager.base_dir / 'models'}."
                )

            self._is_initialized = True

    def get_metas(self) -> list[Any]:
        """Return character metadata from the active synthesizer."""
        with self._lock:
            if not self._is_initialized or self._synthesizer is None:
                return []
            try:
                return self._synthesizer.metas()
            except Exception:
                return []

    def synthesize(
        self,
        text: str,
        style_id: int,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> bytes:
        """Synthesize Japanese text to WAV audio bytes on CPU.

        Args:
            text: Normalized Japanese text.
            style_id: VOICEVOX style ID.
            speed: Playback speed scale (default 1.0).
            volume: Volume scale (default 1.0).

        Returns:
            RIFF WAV formatted audio bytes (24,000 Hz, 16-bit mono PCM).

        Raises:
            TTSInitializationError: If the runtime is not initialized.
            TTSSynthesisError: If synthesis fails during inference.
        """
        with self._lock:
            if not self._is_initialized or self._synthesizer is None:
                raise TTSInitializationError("VOICEVOX runtime is not initialized.")

            try:
                # If speed or volume customization is requested, use audio_query
                if abs(speed - 1.0) > 0.01 or abs(volume - 1.0) > 0.01:
                    query = self._synthesizer.audio_query(text=text, style_id=style_id)
                    query.speed_scale = float(speed)
                    query.volume_scale = float(volume)
                    wav_bytes = self._synthesizer.synthesis(query=query, style_id=style_id)
                else:
                    wav_bytes = self._synthesizer.tts(text=text, style_id=style_id)

                if not wav_bytes or len(wav_bytes) == 0:
                    raise TTSSynthesisError("Synthesizer returned empty audio bytes.")

                return bytes(wav_bytes)

            except Exception as exc:
                if isinstance(exc, TTSSynthesisError):
                    raise
                raise TTSSynthesisError(f"Synthesis failed for style_id={style_id}: {exc}") from exc

    def close(self) -> None:
        """Release synthesizer resources and reset runtime state."""
        with self._lock:
            self._synthesizer = None
            self._ort = None
            self._open_jtalk = None
            self._loaded_models.clear()
            self._is_initialized = False
