"""High-level speech synthesis service integrating VOICEVOX Core with AudioOutput playback.

Coordinates text preprocessing, runtime inference, speaker management, structured result
reporting, and speaker output playback with cancellation.
"""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from typing import Any
import numpy as np

from amane.voice.audio_format import calculate_duration_seconds, ensure_float32, ensure_mono
from amane.voice.audio_output import AudioOutput, AudioOutputError
from amane.voice.japanese_normalizer import normalize_japanese_speech_text
from amane.voice.text_preprocessor import preprocess_japanese_text, split_japanese_sentences
from amane.voice.tts_runtime import TTSRuntimeError, VoicevoxRuntime
from amane.voice.tts_speaker_manager import (
    FALLBACK_SPEAKER_ID,
    PRIMARY_SPEAKER_ID,
    VoicevoxSpeakerManager,
)


@dataclass
class SynthesisResult:
    """Structured result returned by the speech synthesis service."""

    audio_data: np.ndarray
    sample_rate: int = 24000
    duration_seconds: float = 0.0
    speaker_id: int = PRIMARY_SPEAKER_ID
    speaker_name: str = "冥鳴ひまり"
    style_name: str = "ノーマル"
    attribution: str = "VOICEVOX:冥鳴ひまり"
    latency_seconds: float = 0.0
    success: bool = True
    error_message: str | None = None


class AudioSynthesisService:
    """Coordinates local Japanese text synthesis and playback through AudioOutput."""

    def __init__(
        self,
        runtime: VoicevoxRuntime | None = None,
        speaker_manager: VoicevoxSpeakerManager | None = None,
        audio_output: AudioOutput | None = None,
        default_speaker_id: int = PRIMARY_SPEAKER_ID,
        default_speed: float = 1.0,
        default_volume: float = 1.0,
    ) -> None:
        self.runtime = runtime or VoicevoxRuntime()
        self.speaker_manager = speaker_manager or VoicevoxSpeakerManager()
        self.audio_output = audio_output
        self.default_speaker_id = default_speaker_id
        self.default_speed = max(0.5, min(2.0, float(default_speed)))
        self.default_volume = max(0.1, min(2.0, float(default_volume)))

    def get_readiness_status(self) -> dict[str, Any]:
        """Check the readiness status of the TTS subsystem."""
        runtime_available = self.runtime.is_available()
        is_initialized = self.runtime.is_initialized
        primary = self.speaker_manager.get_primary_speaker()

        return {
            "ready": runtime_available,
            "initialized": is_initialized,
            "runtime_available": runtime_available,
            "default_speaker_id": self.default_speaker_id,
            "primary_speaker": primary[0].name,
            "primary_style": primary[1].name,
            "attribution": primary[0].attribution,
            "terms_summary": primary[0].terms_summary,
        }

    def ensure_initialized(self) -> None:
        """Ensure the underlying VOICEVOX runtime is initialized and metadata is synced."""
        if not self.runtime.is_initialized:
            self.runtime.initialize()
            metas = self.runtime.get_metas()
            if metas:
                self.speaker_manager.register_from_runtime_metas(metas)

    def _synthesize_single_phrase(
        self,
        cleaned_text: str,
        style_id: int,
        speed: float,
        volume: float,
    ) -> tuple[np.ndarray, int, float]:
        """Synthesize a single preprocessed clause into float32 audio."""
        t0 = time.perf_counter()
        wav_bytes = self.runtime.synthesize(
            text=cleaned_text,
            style_id=style_id,
            speed=speed,
            volume=volume,
        )
        latency = time.perf_counter() - t0

        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            num_frames = wav_file.getnframes()
            raw_frames = wav_file.readframes(num_frames)

        int16_samples = np.frombuffer(raw_frames, dtype=np.int16)
        float32_audio = ensure_mono(ensure_float32(int16_samples))
        return float32_audio, sample_rate, latency

    def synthesize(
        self,
        text: str,
        speaker_id: int | None = None,
        speed: float | None = None,
        volume: float | None = None,
    ) -> SynthesisResult:
        """Preprocess Japanese text and synthesize audio using VOICEVOX Core on CPU.

        Args:
            text: Japanese text string.
            speaker_id: VOICEVOX style ID (defaults to configured speaker_id).
            speed: Speed scale (0.5 to 2.0).
            volume: Volume scale (0.1 to 2.0).

        Returns:
            SynthesisResult containing canonical float32 audio data and metadata.
        """
        target_speaker_id = speaker_id if speaker_id is not None else self.default_speaker_id
        speed_scale = speed if speed is not None else self.default_speed
        volume_scale = volume if volume is not None else self.default_volume

        # 1. Validate speaker style ID (strict: no silent substitutions)
        speaker_match = self.speaker_manager.get_speaker(target_speaker_id)
        if speaker_match is None:
            return SynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                speaker_id=target_speaker_id,
                speaker_name="Unknown",
                style_name="Unknown",
                attribution="VOICEVOX",
                success=False,
                error_message=(
                    f"Invalid speaker style ID {target_speaker_id}. "
                    "Use /voices to list available styles."
                ),
            )

        char_meta, style_meta = speaker_match

        # 2. Phonetic speech normalization & text preprocessing
        try:
            # Preprocess markdown first, then normalize phonetics, then clean punctuation
            pre_cleaned = preprocess_japanese_text(text)
            normalized_text = normalize_japanese_speech_text(pre_cleaned)
            cleaned_text = preprocess_japanese_text(normalized_text)
        except ValueError as exc:
            return SynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                speaker_id=target_speaker_id,
                speaker_name=char_meta.name,
                style_name=style_meta.name,
                attribution=char_meta.attribution,
                success=False,
                error_message=f"Text preprocessing failed: {exc}",
            )

        # 3. Ensure runtime initialization
        try:
            self.ensure_initialized()
        except TTSRuntimeError as exc:
            return SynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                speaker_id=target_speaker_id,
                speaker_name=char_meta.name,
                style_name=style_meta.name,
                attribution=char_meta.attribution,
                success=False,
                error_message=f"TTS engine initialization failed: {exc}",
            )

        # 4. Safe chunked synthesis: split long/compound clauses to avoid ONNX memory errors
        phrases = split_japanese_sentences(cleaned_text)
        if not phrases:
            phrases = [cleaned_text]

        total_latency = 0.0
        audio_segments: list[np.ndarray] = []
        sample_rate = 24000

        for i, phrase in enumerate(phrases):
            try:
                cleaned_phrase = preprocess_japanese_text(phrase)
            except ValueError:
                continue

            try:
                audio_chunk, sr, lat = self._synthesize_single_phrase(
                    cleaned_text=cleaned_phrase,
                    style_id=target_speaker_id,
                    speed=speed_scale,
                    volume=volume_scale,
                )
                sample_rate = sr
                total_latency += lat
                if audio_chunk.size > 0:
                    audio_segments.append(audio_chunk)
                    if i < len(phrases) - 1:
                        silence = np.zeros(int(sr * 0.12), dtype=np.float32)
                        audio_segments.append(silence)
            except (TTSRuntimeError, Exception) as exc:
                if not audio_segments:
                    return SynthesisResult(
                        audio_data=np.zeros(0, dtype=np.float32),
                        speaker_id=target_speaker_id,
                        speaker_name=char_meta.name,
                        style_name=style_meta.name,
                        attribution=char_meta.attribution,
                        latency_seconds=round(total_latency, 4),
                        success=False,
                        error_message=f"Synthesis inference failed: {exc}",
                    )

        if not audio_segments:
            return SynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                speaker_id=target_speaker_id,
                speaker_name=char_meta.name,
                style_name=style_meta.name,
                attribution=char_meta.attribution,
                latency_seconds=round(total_latency, 4),
                success=False,
                error_message="Synthesis produced no audio content.",
            )

        combined_audio = np.concatenate(audio_segments)
        duration = calculate_duration_seconds(combined_audio.size, sample_rate)

        return SynthesisResult(
            audio_data=combined_audio,
            sample_rate=sample_rate,
            duration_seconds=duration,
            speaker_id=target_speaker_id,
            speaker_name=char_meta.name,
            style_name=style_meta.name,
            attribution=char_meta.attribution,
            latency_seconds=round(total_latency, 4),
            success=True,
        )

    def synthesize_and_play(
        self,
        text: str,
        speaker_id: int | None = None,
        speed: float | None = None,
        volume: float | None = None,
        blocking: bool = True,
    ) -> SynthesisResult:
        """Synthesize text and play the result through AudioOutput.

        Args:
            text: Japanese text string.
            speaker_id: Optional style ID override.
            speed: Optional speed override.
            volume: Optional volume override.
            blocking: If True, blocks until playback finishes.

        Returns:
            SynthesisResult with synthesis metrics and outcome.
        """
        result = self.synthesize(text=text, speaker_id=speaker_id, speed=speed, volume=volume)
        if not result.success:
            return result

        if self.audio_output is not None and result.audio_data.size > 0:
            try:
                self.audio_output.play(
                    audio_data=result.audio_data,
                    sample_rate=result.sample_rate,
                    blocking=blocking,
                )
            except AudioOutputError as exc:
                result.success = False
                result.error_message = f"Audio playback failed: {exc}"

        return result

    def stop_playback(self) -> None:
        """Immediately cancel any active playback through AudioOutput."""
        if self.audio_output is not None:
            self.audio_output.stop()
