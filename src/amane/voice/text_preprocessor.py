"""Text preprocessing for Japanese speech synthesis.

Prepares raw text for VOICEVOX Core synthesis by stripping markdown formatting,
cleaning extraneous symbols, normalizing punctuation and pauses, and validating input.
"""

from __future__ import annotations

import re


def split_japanese_sentences(text: str, max_chunk_chars: int = 50) -> list[str]:
    """Split long Japanese text into natural, manageable phrases for safe TTS synthesis.

    VOICEVOX Core's ONNX BFC memory allocator can fail or overflow if fed overly long
    compound utterances at once. Splitting along Japanese punctuation (。, ！, ？, newline)
    ensures stable inference and natural prosodic pauses.

    Args:
        text: Input Japanese text.
        max_chunk_chars: Maximum character length threshold to split overly long clauses.

    Returns:
        List of non-empty phrase/sentence strings.
    """
    if not text or not text.strip():
        return []

    delimiters = r"([。\n！？\?!]+)"
    tokens = re.split(delimiters, text)
    chunks: list[str] = []
    current = ""
    for part in tokens:
        if not part:
            continue
        current += part
        if re.search(r"[。\n！？\?!]", part) or len(current) >= max_chunk_chars:
            c = current.strip()
            if c:
                chunks.append(c)
            current = ""
    if current.strip():
        chunks.append(current.strip())
    return chunks


def preprocess_japanese_text(text: str, normalize_speech: bool = False) -> str:
    """Clean and normalize Japanese text for TTS synthesis.

    Args:
        text: Input text string (can contain markdown, punctuation, formatting).
        normalize_speech: If True, applies global Japanese speech normalization
            (converting English terminology, acronyms, and units to natural Katakana/Kanji).

    Returns:
        Cleaned Japanese text string suitable for phonetic analysis.

    Raises:
        ValueError: If the text is empty or contains only whitespace.
    """
    if not isinstance(text, str):
        raise ValueError(f"Input text must be a string, got {type(text).__name__}")

    raw = text.strip()
    if not raw:
        raise ValueError("Input text cannot be empty.")

    # 1. Remove markdown code blocks (```...```)
    cleaned = re.sub(r"```[\s\S]*?```", "", raw)

    # 2. Remove inline code (`...`) keeping inner text
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)

    # 3. Clean markdown links: [text](url) -> text
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)

    # 4. Remove standalone URLs (http:// or https://)
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    # 5. Remove markdown formatting markers: **, *, __, _, ~~
    cleaned = re.sub(r"\*\*([^\*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^\*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"_([^_]+)_", r"\1", cleaned)
    cleaned = re.sub(r"~~([^~]+)~~", r"\1", cleaned)

    # 6. Remove markdown headers (#, ##, etc.)
    cleaned = re.sub(r"^\s*#+\s*", "", cleaned, flags=re.MULTILINE)

    # 7. Remove markdown list markers (-, *, 1., 2.)
    cleaned = re.sub(r"^\s*[-*]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+\.\s+", "", cleaned, flags=re.MULTILINE)

    # 8. Collapse consecutive spaces within lines
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    # 9. Phonetic speech normalization (if requested)
    if normalize_speech:
        from amane.voice.japanese_normalizer import normalize_japanese_speech_text
        cleaned = normalize_japanese_speech_text(cleaned)

    # 10. Normalize Japanese punctuation and ellipsis
    # Replace multiple dots (.., ..., ....) with Japanese ellipsis …
    cleaned = re.sub(r"\.{2,}", "…", cleaned)
    cleaned = re.sub(r"…+", "…", cleaned)

    # Replace multiple exclamation/question marks (!!, ??, !?, ?!)
    cleaned = re.sub(r"!+", "！", cleaned)
    cleaned = re.sub(r"\?+", "？", cleaned)

    # Convert half-width ASCII punctuation to full-width Japanese equivalents where helpful
    cleaned = cleaned.replace(",", "、").replace("?", "？").replace("!", "！")

    # 11. Normalize multiple newlines and spaces to a single clean pause or space
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Input text contains no readable speech content.")

    # Join lines with Japanese comma or period if line does not end with punctuation
    result_parts: list[str] = []
    for line in lines:
        if result_parts and not result_parts[-1].endswith(("。", "！", "？", "…", "、")):
            result_parts.append("、")
        result_parts.append(line)

    result = "".join(result_parts).strip()
    if not result:
        raise ValueError("Preprocessed text contains no readable speech content.")

    return result
