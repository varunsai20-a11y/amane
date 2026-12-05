"""Bounded PCM envelopes and PortAudio presentation clock for desktop speech."""
from dataclasses import dataclass
from itertools import count
import math
import threading
import time

import numpy as np

from amane.voice.audio_format import ensure_float32, ensure_mono

_ids = count(1)


def analyze_energy(audio: np.ndarray, rate: int) -> tuple[int, np.ndarray]:
    """Compute 20 ms RMS windows with bounded temporary storage."""
    if rate <= 0:
        raise ValueError("PCM analysis needs a positive sample rate.")
    frames = max(1, round(rate * 0.020))
    energy = []
    block = 128 * frames
    for start in range(0, len(audio), block):
        samples = audio[start:start + block]
        if samples.dtype != np.float32 or samples.ndim != 1:
            samples = ensure_mono(ensure_float32(samples))
        samples = np.nan_to_num(samples, nan=0, posinf=1, neginf=-1)
        np.clip(samples, -1.0, 1.0, out=samples)
        complete = len(samples) // frames
        if complete:
            windows = samples[:complete * frames].reshape(-1, frames)
            energy.extend(np.sqrt(np.einsum("ij,ij->i", windows, windows) / frames))
        tail = samples[complete * frames:]
        if len(tail):
            energy.append(np.sqrt(np.dot(tail, tail) / len(tail)))
    rms = np.asarray(energy, dtype=np.float32)
    if not len(rms):
        return frames, rms
    floor = min(0.012, max(0.004, float(np.quantile(rms, 0.15)) * 1.6))
    peak = max(floor + 0.025, float(np.quantile(rms, 0.93)))
    target = np.sqrt(np.clip((rms - floor) / (peak - floor), 0, 1))
    # Attack follows speech onsets. A full silence window closes immediately.
    level = 0.0
    for index, weight in enumerate(target):
        level = (level + (float(weight) - level) * (0.82 if weight > level else 0.58)) if weight else 0.0
        target[index] = level
    target.setflags(write=False)
    return frames, target


@dataclass(frozen=True)
class SpeechPosition:
    identity: int
    frames: int
    rate: int
    opening: float
    clock: str


class SpeechPlayback:
    def __init__(self, rate: int, length: int, frames: int, levels: np.ndarray):
        self.identity = next(_ids)
        self.rate, self.length, self.frames, self.levels = rate, length, frames, levels
        self.cancelled = threading.Event()
        self.anchor = None

    def submit(self, offset, end, timing, latency, now=None):
        now = time.monotonic() if now is None else now
        dac = float(timing.outputBufferDacTime)
        current = float(timing.currentTime)
        measured = math.isfinite(dac - current) and dac > 0 and current > 0 and -0.1 <= dac - current <= 2
        delay = max(0.0, dac - current) if measured else latency
        if self.anchor is None or measured:
            self.anchor = (now + delay, offset, end, measured)
        else:
            base, initial, _, clock = self.anchor
            self.anchor = (base, initial, end, clock)

    def position(self, now=None):
        anchor = self.anchor
        if anchor is None or self.cancelled.is_set():
            return None
        base, offset, end, measured = anchor
        now = time.monotonic() if now is None else now
        frame = offset + math.floor((now - base) * self.rate)
        if frame < 0 or frame >= self.length:
            return None
        frame = min(frame, end - 1)
        weight = float(self.levels[frame // self.frames])
        return SpeechPosition(self.identity, frame, self.rate, weight, "dac" if measured else "latency")
