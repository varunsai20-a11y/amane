"""Bounded Linux desktop synthesis outside the Qt process."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

_MAX_SECONDS = 65
_MAX_BYTES = 4 * 1024 * 1024


def synthesize(phrases, language, preferences, model, cancelled):
    payload = {
        "phrases": phrases, "language": language, "speed": preferences["speed"],
        "volume": preferences["volume"], "japanese_style": preferences["japanese_style"],
        "model": str(model) if model else "",
    }
    command = [sys.executable, "-m", "amane.voice.desktop_synthesis"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child:
        data = json.dumps(payload).encode()
        deadline = time.monotonic() + 38
        try:
            while not cancelled.is_set():
                try:
                    output, _ = child.communicate(data, timeout=0.15)
                    break
                except subprocess.TimeoutExpired:
                    data = None
                    if time.monotonic() >= deadline:
                        raise RuntimeError("The speech engine did not respond before its deadline.")
            else:
                return None
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
    if not output or len(output) > 2 * _MAX_BYTES:
        raise RuntimeError("The isolated speech engine exited without a valid audio response.")
    message = json.loads(output)
    if not message.get("ok"):
        raise RuntimeError(message.get("error", "Speech synthesis failed."))
    rate = message.get("rate")
    if not isinstance(rate, int) or not 8000 <= rate <= 48000:
        raise RuntimeError("The speech engine returned an unsupported rate.")
    buffers = [np.frombuffer(base64.b64decode(pcm, validate=True), dtype="<i2").astype(np.float32) / 32768
               for pcm in message["pcm"]]
    if len(buffers) != len(phrases) or any(not buf.size for buf in buffers):
        raise RuntimeError("The speech engine returned an incomplete response.")
    return rate, buffers


def _worker():
    request = json.loads(sys.stdin.buffer.read(32768))
    phrases = request["phrases"]
    if not 1 <= len(phrases) <= 12 or sum(map(len, phrases)) > 1100:
        raise ValueError("The speech request exceeds the safe length.")
    language = request["language"]
    kwargs = {"speed": request["speed"], "volume": request["volume"]}
    if language == "ja":
        from amane.voice.synthesis_service import AudioSynthesisService

        engine = AudioSynthesisService()
        kwargs["speaker_id"] = request["japanese_style"]
    elif language == "en":
        from amane.voice.piper_runtime import PiperSpeechRuntime

        engine = PiperSpeechRuntime(model_path=Path(request["model"]) if request["model"] else None)
    else:
        raise ValueError("Unsupported speech language.")
    rate = None
    audio = []
    frames = 0
    for phrase in phrases:
        result = engine.synthesize(phrase, **kwargs)
        if not result.success or not result.audio_data.size:
            raise RuntimeError(result.error_message or "Speech synthesis produced no audio.")
        if rate is not None and rate != result.sample_rate:
            raise RuntimeError("The speech engine changed rates within the response.")
        rate = result.sample_rate
        frames += result.audio_data.size
        if frames > min(rate * _MAX_SECONDS, _MAX_BYTES // 2):
            raise RuntimeError("The speech engine produced too much audio.")
        samples = np.nan_to_num(result.audio_data, nan=0, posinf=1, neginf=-1)
        pcm = (np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2")
        audio.append(base64.b64encode(pcm.tobytes()).decode("ascii"))
    return {"ok": True, "rate": rate, "pcm": audio}


if __name__ == "__main__":
    import os

    # Keep native libraries' stdout away from the bounded JSON protocol.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as response, open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())
        try:
            outcome = _worker()
        except Exception as exc:
            outcome = {"ok": False, "error": str(exc)[:400]}
        json.dump(outcome, response)
