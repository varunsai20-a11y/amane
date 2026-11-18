"""Language detection utilities for Amane conversational voice intelligence.

Distinguishes Japanese and English utterances and responses to determine appropriate
speech synthesis routing without unnatural pronunciation artifacts.
"""

from __future__ import annotations

import re

# Unicode ranges for Japanese scripts:
# Hiragana: \u3040-\u309f
# Katakana: \u30a0-\u30ff
# Kanji (CJK Unified Ideographs): \u4e00-\u9fff
# Japanese punctuation / symbols: \u3000-\u303f
JAPANESE_CHAR_REGEX = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
LATIN_CHAR_REGEX = re.compile(r"[A-Za-z]")


def has_japanese_text(text: str) -> bool:
    """True if text contains any Japanese Hiragana, Katakana, or Kanji characters."""
    if not text:
        return False
    return bool(JAPANESE_CHAR_REGEX.search(text))


def detect_primary_language(text: str, default: str = "en") -> str:
    """Detect whether text is primarily Japanese ('ja') or English ('en').

    Counts script characters. If any significant Japanese characters are present,
    classifies as 'ja' since mixed Japanese responses should use Japanese TTS.

    Args:
        text: Text to analyze.
        default: Fallback language code ('en' or 'ja').

    Returns:
        'ja' if Japanese script is detected, otherwise 'en'.
    """
    if not text or not text.strip():
        return default

    ja_count = len(JAPANESE_CHAR_REGEX.findall(text))
    latin_count = len(LATIN_CHAR_REGEX.findall(text))

    if ja_count > 0:
        return "ja"
    if latin_count > 0:
        return "en"

    return default


def is_synthesizable_by_voicevox(text: str) -> bool:
    """Determine whether text is suitable for Japanese VOICEVOX Core synthesis.

    Returns True if text contains Japanese characters. Pure English text should not
    be fed to VOICEVOX to avoid unintelligible katakana pronunciation artifacts.
    """
    return has_japanese_text(text)
