"""Deterministic audio envelope and output-clock tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from amane.voice.speech_animation import SpeechPlayback, analyze_energy


@pytest.mark.parametrize("rate", [16000, 22050, 24000, 48000])
@pytest.mark.parametrize("format_name", ["int16", "int32", "float32", "float64"])
def test_pcm_envelope_silence_and_range(rate, format_name):
    size = round(rate * .02)
    pcm = np.repeat([0.0, 0.002, 0.1, 0.6, 0.15, 0], size)
    if format_name.startswith("int"):
        pcm = (pcm * np.iinfo(format_name).max).astype(format_name)
    else:
        pcm = pcm.astype(format_name)
    samples, weights = analyze_energy(np.column_stack([pcm, pcm]), rate)
    assert samples == size
    assert 0 < weights[2] < weights[3] <= 1
    assert weights[0] == weights[1] == weights[-1] == 0
    assert 0 < weights[4] < weights[3]


def test_output_clock_defers_until_dac_and_clears_on_cancel():
    rate = 24000
    levels = np.array([0, 0.6, 0, 0.7], dtype=np.float32)
    speech = SpeechPlayback(rate, 1920, 480, levels)
    assert speech.position(10) is None
    speech.submit(0, 1920, SimpleNamespace(currentTime=20, outputBufferDacTime=20.05), .031, now=10)
    assert speech.position(10.04) is None
    position = speech.position(10.078)
    assert position.identity == speech.identity
    assert position.opening == pytest.approx(.6)
    assert position.clock == "dac"
    assert speech.position(10.100).opening == 0
    assert speech.position(10.14) is None
    speech.cancelled.set()
    assert speech.position(10.078) is None


def test_missing_timing_falls_back_to_latency_and_limits_submitted_frames():
    speech = SpeechPlayback(24000, 1920, 480, np.ones(4))
    timing = SimpleNamespace(currentTime=0, outputBufferDacTime=0)
    speech.submit(0, 480, timing, .04, now=15)
    assert speech.position(15.03) is None
    assert speech.position(15.07).frames == 479
    speech.submit(480, 960, timing, .04, now=15.02)
    position = speech.position(15.07)
    assert position.clock == "latency"
    assert 700 < position.frames < 750



def test_queued_dac_buffers_preserve_current_playback_position():
    speech = SpeechPlayback(24000, 1920, 480, np.ones(4))
    timing = SimpleNamespace(currentTime=20, outputBufferDacTime=20.05)
    speech.submit(0, 480, timing, .05, now=10)
    speech.submit(480, 960, timing, .05, now=10.02)
    speech.submit(960, 1440, timing, .05, now=10.04)
    assert speech.position(10.049) is None
    assert 0 < speech.position(10.06).frames < 480
    assert 480 < speech.position(10.08).frames < 960
    assert 960 < speech.position(10.10).frames < 1440
