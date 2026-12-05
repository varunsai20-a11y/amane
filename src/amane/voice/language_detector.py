"""Voice-specific language routing."""

from amane.language import (
    JAPANESE_CHAR_REGEX,
    LATIN_CHAR_REGEX,
    detect_primary_language,
    has_japanese_text,
)


def is_synthesizable_by_voicevox(text: str) -> bool:
    """Determine whether text is suitable for Japanese VOICEVOX Core synthesis.

    Returns True if text contains Japanese characters. Pure English text should not
    be fed to VOICEVOX to avoid unintelligible katakana pronunciation artifacts.
    """
    return has_japanese_text(text)
