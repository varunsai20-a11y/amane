"""Build phrase captions from the same PCM segments used for playback."""
from dataclasses import dataclass
import re

import numpy as np

from amane.voice.text_preprocessor import preprocess_japanese_text, split_japanese_sentences


@dataclass(frozen=True)
class SpeechCue:
    start_frame: int
    end_frame: int
    text: str
    translated: bool


def speech_phrases(text: str, japanese: bool) -> list[str]:
    text = re.sub(r"```[\s\S]*?```", "", text)
    if not japanese:
        return [phrase.strip() for phrase in re.split(r"(?<=[.!?])\s+|\n+", text)
                if any(character.isalnum() for character in phrase)]
    phrases = []
    for phrase in split_japanese_sentences(text):
        try:
            cleaned = preprocess_japanese_text(phrase)
        except ValueError:
            continue
        # Formatting-only spans have no phonemes in Open JTalk.
        if any(character.isalnum() for character in cleaned):
            phrases.append(cleaned)
    return phrases


def phrase_cue(pcm: np.ndarray, rate: int, offset: int, text: str, translated: bool) -> SpeechCue:
    """Locate the first audible window without changing or trimming the audio."""
    width = max(1, rate // 100)
    onset = next((start for start in range(0, pcm.size, width)
                  if np.max(np.abs(pcm[start:start + width])) >= 0.015), 0)
    return SpeechCue(offset + onset, offset + pcm.size, text, translated)
