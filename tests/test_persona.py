"""Unit tests for Amane persona definition."""

from amane.persona import DEFAULT_SYSTEM_PROMPT


def test_persona_prompt_exists_and_is_non_empty() -> None:
    """Verify that DEFAULT_SYSTEM_PROMPT is defined as a non-empty string."""
    assert isinstance(DEFAULT_SYSTEM_PROMPT, str)
    assert len(DEFAULT_SYSTEM_PROMPT.strip()) > 50


def test_persona_contains_core_identity_and_traits() -> None:
    """Verify key persona instructions are present in DEFAULT_SYSTEM_PROMPT."""
    prompt_lower = DEFAULT_SYSTEM_PROMPT.lower()

    # Identity
    assert "amane" in prompt_lower

    # Tone and temperament
    assert "calm" in prompt_lower
    assert "friendly" in prompt_lower
    assert "playful" in prompt_lower
    assert "japanese" in prompt_lower

    # Technical competence
    assert "technical" in prompt_lower or "programming" in prompt_lower
    assert "debug" in prompt_lower

    # Honesty and uncertainty
    assert "honesty" in prompt_lower or "limitations" in prompt_lower
    assert "assumptions" in prompt_lower or "facts" in prompt_lower

    # Language flexibility
    assert "english" in prompt_lower
    assert "japanese" in prompt_lower

    # Grounded companion boundaries
    assert "flattery" in prompt_lower or "dependency" in prompt_lower


def test_persona_canonical_identity_and_name_consistency() -> None:
    """Verify that persona explicitly enforces canonical name Amane and rejects introducing as Amani."""
    prompt = DEFAULT_SYSTEM_PROMPT
    prompt_lower = prompt.lower()

    # Canonical name specification
    assert "amane" in prompt_lower
    assert "天音" in prompt
    assert "canonical identity" in prompt_lower or "canonical name" in prompt_lower

    # Rejection of introducing as Amani despite phonetic variants
    assert "amani" in prompt_lower
    assert "never introduce or refer to yourself as amani" in prompt_lower
