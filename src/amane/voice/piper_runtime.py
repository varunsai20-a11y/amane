"""Offline English text-to-speech for Linux using an installed Piper model."""

import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from amane.paths import data_dir
from amane.voice.english_tts_runtime import EnglishSynthesisResult, preprocess_english_text_for_speech


class PiperSpeechRuntime:
    def __init__(self, model_path: str | Path | None = None):
        default = data_dir() / "piper" / "en_US-ljspeech-medium.onnx"
        self.model = Path(os.environ.get("AMANE_PIPER_MODEL") or model_path or default)
        self._voice = None
        self._lock = Lock()

    def is_available(self) -> bool:
        return self.model.is_file() and self.model.with_suffix(".onnx.json").is_file()

    def synthesize(self, text: str, voice_name: str | None = None, *, speed=1.0, volume=1.0) -> EnglishSynthesisResult:
        started = perf_counter()
        try:
            from piper_tts import PiperVoice
            from piper_tts.config import SynthesisConfig

            if not self.is_available():
                raise FileNotFoundError(f"Install the Piper voice model and configuration at {self.model}.")
            with self._lock:
                if self._voice is None:
                    self._voice = PiperVoice.load(self.model, use_cuda=False)
                chunks = list(self._voice.synthesize(preprocess_english_text_for_speech(text), SynthesisConfig(length_scale=1 / speed, volume=volume)))
            if not chunks:
                raise ValueError("Piper returned no speech.")
            sample_rate = chunks[0].sample_rate
            audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
            return EnglishSynthesisResult(audio, sample_rate, audio.size / sample_rate,
                                          self.model.stem, perf_counter() - started)
        except Exception as exc:
            return EnglishSynthesisResult(
                np.empty(0, dtype=np.float32), voice_name=self.model.stem,
                latency_seconds=perf_counter() - started, success=False, error_message=str(exc),
            )
