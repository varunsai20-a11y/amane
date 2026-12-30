"""Bilingual Translation and Subtitle Chunking Service for Amane Desktop Companion.

Enforces the Core Checkpoint 2B Language Rule:
Amane must always display English subtitles when she speaks, whether the spoken
language is English or Japanese.

- If spoken language is English:
  Returns original English response text directly (0 latency, no unnecessary LLM call).
- If spoken language is Japanese:
  Uses the local Ollama provider to generate a natural, conversational English
  translation derived from the response text.
- If translation fails or Ollama is unreachable:
  Preserves original speech and displays a clear translation-unavailable fallback.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from amane.language import has_japanese_text

logger = logging.getLogger(__name__)

TRANSLATION_SYSTEM_INSTRUCTION = (
    "You are an expert bilingual Japanese-to-English translator for Amane's voice subtitle system. "
    "Translate the given Japanese dialogue into natural, conversational, fluent English. "
    "Maintain the warm, polite, and helpful tone of the assistant. "
    "Output ONLY the English translation with no introductory remarks, explanations, notes, or quotation marks."
)


def translate_japanese_to_english(
    text: str,
    provider: Any | None = None,
    timeout_seconds: float = 8.0,
) -> str:
    """Derive natural English subtitle text from an assistant response.

    Args:
        text: Response text to prepare for English subtitle display.
        provider: LLMProvider (e.g. OllamaProvider) for local synthesis translation.
        timeout_seconds: Maximum time to wait for local model translation.

    Returns:
        English subtitle string.
    """
    clean_text = text.strip() if text else ""
    if not clean_text:
        return ""

    # Rule 1: If text has no Japanese characters, it is already English (or numeric/punctuation).
    # Return directly without any redundant LLM translation call.
    if not has_japanese_text(clean_text):
        logger.debug("Response is already English; using original text for subtitles.")
        return clean_text

    # Rule 2: If Japanese text is detected, translate to natural English using local Ollama model.
    if provider is None:
        logger.warning("No LLM provider available for Japanese-to-English subtitle translation.")
        return f"[Translation unavailable] {clean_text}"

    prompt = (
        f"{TRANSLATION_SYSTEM_INSTRUCTION}\n\n"
        f"Japanese text to translate:\n{clean_text}\n\n"
        f"English translation:"
    )

    try:
        if hasattr(provider, "generate") and callable(getattr(provider, "generate")):
            raw_translation = provider.generate(prompt)
        elif hasattr(provider, "chat") and callable(getattr(provider, "chat")):
            messages = [{"role": "user", "content": f"Translate to natural English: {clean_text}"}]
            raw_translation = provider.chat(messages, system=TRANSLATION_SYSTEM_INSTRUCTION)
        else:
            return f"[Translation unavailable] {clean_text}"

        cleaned_trans = raw_translation.strip().strip("\"'").strip()
        # Clean any trailing or leading tags that the model might produce
        cleaned_trans = re.sub(r"^(English translation:\s*|Translation:\s*)", "", cleaned_trans, flags=re.IGNORECASE).strip()

        if cleaned_trans:
            return cleaned_trans

        return f"[Translation unavailable] {clean_text}"

    except Exception as exc:
        logger.warning("Subtitle translation failed (%s); using fallback indicator.", exc)
        return f"[Translation unavailable] {clean_text}"


_NUMBER = re.compile(r"[+−-]?\d[\d,]*(?:\.\d+)?")
_TECHNICAL = re.compile(r"\b(?:CPU|GPU|RAM|VRAM|API|HTTPS?|SQL|Python|JavaScript|KDE|Wayland|pathlib)\b", re.I | re.ASCII)


def translate_readout_to_japanese(text: str, provider: Any) -> str:
    """Verify that a general model translation retains the source quantities and terms."""
    import unicodedata

    def numbers(value: str) -> set[str]:
        return {token.replace(",", "").replace("−", "-")
                for token in _NUMBER.findall(unicodedata.normalize("NFKC", value))}

    expected_numbers = numbers(text)
    expected_terms = {term.casefold() for term in _TECHNICAL.findall(text)}
    literals = dict.fromkeys(re.findall(_TECHNICAL, text) + sorted(expected_numbers))
    required = ", ".join(literals)
    prompt = f"次の原文を日本語に訳してください。必ず残す表記: {required or 'なし'}\n\n原文:\n{text}"
    result = provider.generate(
        prompt,
        system="あなたは日英翻訳者です。原文の自然な日本語訳だけを書いてください。"
               "数値は変更せず半角で書き、必ず残す表記は翻訳せずそのまま使ってください。",
    ).strip()
    if not has_japanese_text(result):
        raise ValueError("No Japanese translation was returned.")

    actual_numbers = numbers(result)
    actual_terms = {term.casefold() for term in _TECHNICAL.findall(result)}
    # Rephrasing can remove a repeated mention without losing that value.
    if expected_numbers != actual_numbers or not expected_terms <= actual_terms:
        raise ValueError("Japanese translation could not preserve all numbers and terms.")
    return result


def chunk_subtitle_text(text: str, max_chunk_chars: int = 80) -> list[str]:
    """Break long subtitle text into readable sentence or clause chunks.

    Ensures subtitles do not overwhelm the UI or flash by too quickly:
    - Splits along sentence terminators (. ! ? \\n) and clause boundaries.
    - Respects max_chunk_chars ceiling per chunk.
    - Preserves sentence meaning and punctuation.

    Args:
        text: Input subtitle text.
        max_chunk_chars: Maximum target character count per subtitle frame.

    Returns:
        List of formatted subtitle chunk strings.
    """
    clean_text = text.strip()
    if not clean_text:
        return []

    if len(clean_text) <= max_chunk_chars:
        return [clean_text]

    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?\n])\s+", clean_text)
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_len = 0

    for s in sentences:
        s = s.strip()
        if not s:
            continue

        # If a single sentence is exceptionally long, split by clause punctuation (, ; —)
        if len(s) > max_chunk_chars:
            clauses = re.split(r"(?<=[,;—])\s+", s)
            for clause in clauses:
                clause = clause.strip()
                if not clause:
                    continue
                if current_chunk and (current_len + len(clause) + 1 > max_chunk_chars):
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [clause]
                    current_len = len(clause)
                else:
                    current_chunk.append(clause)
                    current_len += len(clause) + 1
            continue

        if current_chunk and (current_len + len(s) + 1 > max_chunk_chars):
            chunks.append(" ".join(current_chunk))
            current_chunk = [s]
            current_len = len(s)
        else:
            current_chunk.append(s)
            current_len += len(s) + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks if chunks else [clean_text]
