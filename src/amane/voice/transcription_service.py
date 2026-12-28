"""Audio transcription service orchestrating whisper.cpp local execution."""

from __future__ import annotations

import io
import logging
import re
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from amane.voice.audio_format import DEFAULT_SAMPLE_RATE, ensure_float32, ensure_mono
from amane.voice.language_detector import has_japanese_text
from amane.voice.stt_model_manager import (
    DEFAULT_MODEL_NAME,
    ModelCorruptError,
    ModelNotFoundError,
    STTModelManager,
)
from amane.voice.stt_runtime import (
    RuntimeExecutionError,
    RuntimeNotFoundError,
    RuntimeTimeoutError,
    STTRuntimeError,
    WhisperCppRuntime,
)

logger = logging.getLogger(__name__)

SUPPORTED_STT_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "ja": "Japanese",
    "en": "English",
}


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured result returned by the transcription service."""

    text: str
    language: str
    segments: list[dict[str, Any]] = field(default_factory=list)
    processing_duration_seconds: float = 0.0
    model_name: str = DEFAULT_MODEL_NAME
    success: bool = True
    error_message: str | None = None

    @property
    def has_speech(self) -> bool:
        """True if recognizable speech was transcribed."""
        return bool(self.text and self.text.strip())


class AudioTranscriptionService:
    """Orchestrates audio preparation and local whisper.cpp transcription."""

    def __init__(
        self,
        runtime: WhisperCppRuntime | None = None,
        model_manager: STTModelManager | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        language: str = "auto",
        cpu_threads: int = 6,
        threads: int | None = None,
        timeout_seconds: float = 45.0,
        voice_activity_gate: bool = False,
    ) -> None:
        self.runtime = runtime or WhisperCppRuntime()
        self.model_manager = model_manager or STTModelManager()
        self.model_name = model_name
        self.language = language or "auto"
        eff_threads = threads if threads is not None else cpu_threads
        self.cpu_threads = max(1, int(eff_threads))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.voice_activity_gate = voice_activity_gate

    @property
    def threads(self) -> int:
        """Alias for cpu_threads."""
        return self.cpu_threads

    def set_language(self, language: str) -> str:
        """Update recognition language at runtime without reinitializing the engine.

        Args:
            language: Desired language code ('auto', 'ja', or 'en').

        Returns:
            The normalized language code.

        Raises:
            ValueError: If the language code is unsupported.
        """
        clean = (language or "").strip().lower()
        if clean not in SUPPORTED_STT_LANGUAGES:
            raise ValueError(
                f"Unsupported STT language '{language}'. Supported options: {', '.join(SUPPORTED_STT_LANGUAGES.keys())}."
            )
        self.language = clean
        return clean

    def is_ready(self) -> bool:
        """Return True if both the runtime binary and configured model are available."""
        return self.runtime.is_available() and self.model_manager.is_model_available(
            self.model_name
        )

    def get_readiness_status(self) -> dict[str, Any]:
        """Return diagnostic status of runtime and model availability."""
        runtime_ok = self.runtime.is_available()
        model_ok = self.model_manager.is_model_available(self.model_name)
        model_path = self.model_manager.resolve_model_path(self.model_name)
        return {
            "ready": runtime_ok and model_ok,
            "runtime_available": runtime_ok,
            "runtime_version": self.runtime.get_version() if runtime_ok else None,
            "model_name": self.model_name,
            "model_available": model_ok,
            "model_path": str(model_path),
            "language": self.language,
            "cpu_threads": self.cpu_threads,
        }

    def transcribe_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an in-memory audio array using whisper.cpp.

        Args:
            audio: 1D or 2D numpy array of audio samples (float32 or int16).
            sample_rate: Audio sampling rate (expected 16000 Hz).
            language: Optional explicit language override ('auto', 'ja', 'en').

        Returns:
            TranscriptionResult with transcribed text, language, and segments.
        """
        start_time = time.perf_counter()

        # 1. Validation & Preprocessing
        if audio is None or len(audio) == 0:
            return TranscriptionResult(
                text="",
                language="unknown",
                processing_duration_seconds=0.0,
                model_name=self.model_name,
                success=True,
                error_message="Audio buffer is empty",
            )

        mono_audio = ensure_mono(audio)
        float_audio = ensure_float32(mono_audio)

        # Duration check (minimum 0.25s)
        duration = len(float_audio) / float(sample_rate)
        if duration < 0.25:
            return TranscriptionResult(
                text="",
                language="unknown",
                processing_duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.model_name,
                success=True,
                error_message="Audio duration too short (<0.25s)",
            )

        # Energy / silence validation: check peak amplitude and RMS energy
        peak = float(np.max(np.abs(float_audio))) if len(float_audio) > 0 else 0.0
        rms = float(np.sqrt(np.mean(float_audio**2))) if len(float_audio) > 0 else 0.0
        if peak < 0.005 or rms < 0.0008:
            return TranscriptionResult(
                text="",
                language="unknown",
                processing_duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.model_name,
                success=True,
                error_message="Audio is silent or below energy threshold",
            )

        if self.voice_activity_gate:
            from amane.voice.vad_service import SileroVADService

            vad = SileroVADService()
            try:
                speech = vad.has_speech(float_audio, sample_rate=sample_rate, min_speech_chunks=4)
            except Exception:
                logger.warning("Speech detection unavailable", exc_info=True)
                return TranscriptionResult(
                    text="", language="unknown", model_name=self.model_name,
                    processing_duration_seconds=time.perf_counter() - start_time,
                    success=False, error_message="Local speech detection is unavailable.",
                )
            finally:
                vad.close()
            if not speech:
                return TranscriptionResult(
                    text="", language="unknown", model_name=self.model_name,
                    processing_duration_seconds=time.perf_counter() - start_time,
                    error_message="No clear speech detected.",
                )

        # 2. Check Runtime Availability
        if not self.runtime.is_available():
            return TranscriptionResult(
                text="",
                language="unknown",
                processing_duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.model_name,
                success=False,
                error_message="whisper.cpp runtime binary is not available or not installed or not executable",
            )

        # 3. Model Resolution
        try:
            self.model_manager.validate_model(self.model_name)
            model_path = self.model_manager.resolve_model_path(self.model_name)
        except (ModelNotFoundError, ModelCorruptError) as exc:
            return TranscriptionResult(
                text="",
                language="unknown",
                processing_duration_seconds=round(time.perf_counter() - start_time, 3),
                model_name=self.model_name,
                success=False,
                error_message=f"Model error: {exc}",
            )

        # 4. Resolve Recognition Language
        active_lang = (language or self.language or "auto").strip().lower()
        if active_lang not in SUPPORTED_STT_LANGUAGES:
            active_lang = "auto"

        # Initial prompt bias: Guide decoder away from exotic languages (e.g. Tamil hallucinations)
        initial_prompt = "こんにちは、天音です。Hello, Amane." if active_lang in ("auto", "ja") else "Hello, Amane."

        # Only whisper-cli's transcript output uses a private temporary directory.
        with tempfile.TemporaryDirectory(prefix="amane-stt-") as directory:
            return self._transcribe_wav(
                self._encode_wav(float_audio, sample_rate), Path(directory) / "transcript",
                model_path, active_lang, initial_prompt, start_time,
            )

    def _transcribe_wav(
        self, wav: bytes, output_stem: Path, model_path: Path, active_lang: str,
        initial_prompt: str, start_time: float,
    ) -> TranscriptionResult:
        try:

            # 6. Execute whisper.cpp
            raw_result = self.runtime.transcribe(
                audio_path=wav,
                output_stem=output_stem,
                model_path=model_path,
                language=active_lang,
                cpu_threads=self.cpu_threads,
                threads=self.cpu_threads,
                timeout_seconds=self.timeout_seconds,
                prompt=initial_prompt,
            )

            raw_text = raw_result.get("text", "") if hasattr(raw_result, "get") else getattr(raw_result, "text", "")
            text = WhisperCppRuntime._clean_transcript_text(raw_text)
            raw_lang = raw_result.get("language", active_lang) if hasattr(raw_result, "get") else getattr(raw_result, "language", active_lang)
            detected_lang = str(raw_lang or active_lang).strip().lower()

            # 7. Disambiguation / Recovery for Non-Target Languages (e.g., Tamil misclassification)
            # If auto-detect classified speech as an unexpected language (like 'ta'), attempt
            # a targeted Japanese retry first, then English.
            if active_lang == "auto" and detected_lang not in ("ja", "en"):
                logger.warning(
                    "Whisper auto-detected unexpected language '%s' (text: %s). Running Japanese disambiguation pass.",
                    detected_lang,
                    text,
                )
                try:
                    retry_ja = self.runtime.transcribe(
                        audio_path=wav,
                        output_stem=output_stem,
                        model_path=model_path,
                        language="ja",
                        cpu_threads=self.cpu_threads,
                        threads=self.cpu_threads,
                        timeout_seconds=self.timeout_seconds,
                        prompt="こんにちは、天音です。",
                    )
                    raw_ja_text = retry_ja.get("text", "") if hasattr(retry_ja, "get") else getattr(retry_ja, "text", "")
                    ja_text = WhisperCppRuntime._clean_transcript_text(raw_ja_text)
                    if ja_text and has_japanese_text(ja_text):
                        logger.info("Disambiguation recovered Japanese speech: %s", ja_text)
                        text = ja_text
                        detected_lang = "ja"
                    else:
                        # Try English
                        retry_en = self.runtime.transcribe(
                            audio_path=wav,
                            output_stem=output_stem,
                            model_path=model_path,
                            language="en",
                            cpu_threads=self.cpu_threads,
                            threads=self.cpu_threads,
                            timeout_seconds=self.timeout_seconds,
                            prompt="Hello, Amane.",
                        )
                        raw_en_text = retry_en.get("text", "") if hasattr(retry_en, "get") else getattr(retry_en, "text", "")
                        en_text = WhisperCppRuntime._clean_transcript_text(raw_en_text)
                        if en_text and not self._contains_tamil_script(en_text):
                            logger.info("Disambiguation recovered English speech: %s", en_text)
                            text = en_text
                            detected_lang = "en"
                        else:
                            # Safely reject invalid/hallucinated text
                            text = ""
                            detected_lang = "unknown"
                except Exception as disambig_exc:
                    logger.warning("Disambiguation pass failed: %s", disambig_exc)

            # Final safety check: strip any foreign Unicode script artifacts (like Tamil \u0B80-\u0BFF)
            if self._contains_tamil_script(text):
                logger.warning("Rejected transcript containing Tamil script: %s", text)
                text = ""

            duration_s = round(time.perf_counter() - start_time, 3)
            segments = raw_result.get("segments", []) if hasattr(raw_result, "get") else getattr(raw_result, "segments", [])
            return TranscriptionResult(
                text=text,
                language=detected_lang,
                segments=segments if isinstance(segments, list) else [],
                processing_duration_seconds=duration_s,
                model_name=self.model_name,
                success=True,
            )

        except RuntimeTimeoutError:
            duration_s = round(time.perf_counter() - start_time, 3)
            logger.error("whisper.cpp transcription timed out after %.1fs", self.timeout_seconds)
            return TranscriptionResult(
                text="",
                language=active_lang,
                processing_duration_seconds=duration_s,
                model_name=self.model_name,
                success=False,
                error_message=f"Transcription timed out after {self.timeout_seconds}s",
            )
        except STTRuntimeError as exc:
            duration_s = round(time.perf_counter() - start_time, 3)
            logger.error("whisper.cpp execution failed: %s", exc)
            return TranscriptionResult(
                text="",
                language=active_lang,
                processing_duration_seconds=duration_s,
                model_name=self.model_name,
                success=False,
                error_message=str(exc),
            )

    @staticmethod
    def _contains_tamil_script(text: str) -> bool:
        """Check if string contains characters in the Tamil Unicode block (U+0B80 - U+0BFF)."""
        return bool(re.search(r"[\u0b80-\u0bff]", text))

    @staticmethod
    def _encode_wav(audio_data: np.ndarray, sample_rate: int) -> bytes:
        """Encode float32 memory as little-endian PCM for whisper-cli stdin."""
        samples = (np.clip(audio_data, -1.0, 1.0) * 32767.0).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(samples.tobytes())
        return buffer.getvalue()
