"""Tests for Amane configuration settings and validation."""

import pytest

from amane.config import (
    DEFAULT_MAX_CONTEXT_CHARACTERS,
    DEFAULT_MAX_CONTEXT_MESSAGES,
    DEFAULT_MAX_MEMORY_RETRIEVAL,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_UNLOAD_ON_EXIT,
    ConfigurationError,
    Settings,
)
from amane.persona import DEFAULT_SYSTEM_PROMPT


def test_default_settings() -> None:
    """Verify default Settings values match documented project baselines."""
    settings = Settings()
    assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert settings.model_name == DEFAULT_MODEL_NAME
    assert settings.request_timeout_seconds == DEFAULT_TIMEOUT_SECONDS
    assert settings.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert settings.max_context_messages == DEFAULT_MAX_CONTEXT_MESSAGES
    assert settings.max_context_messages == 10
    assert settings.max_memory_retrieval == DEFAULT_MAX_MEMORY_RETRIEVAL
    assert settings.max_memory_retrieval == 5
    assert settings.max_context_characters == DEFAULT_MAX_CONTEXT_CHARACTERS
    assert settings.max_context_characters == 16000
    assert settings.unload_on_exit == DEFAULT_UNLOAD_ON_EXIT
    assert settings.unload_on_exit is False


def test_explicit_valid_overrides() -> None:
    """Verify explicit parameters override defaults."""
    settings = Settings(
        ollama_base_url="https://remote-ollama.internal:11434",
        model_name="llama3.2:3b",
        request_timeout_seconds=45.5,
    )
    assert settings.ollama_base_url == "https://remote-ollama.internal:11434"
    assert settings.model_name == "llama3.2:3b"
    assert settings.request_timeout_seconds == 45.5


def test_from_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify from_env returns defaults when no relevant env vars are set."""
    for var in (
        "AMANE_OLLAMA_URL",
        "AMANE_OLLAMA_BASE_URL",
        "AMANE_MODEL",
        "AMANE_TIMEOUT",
        "AMANE_REQUEST_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings.from_env()
    assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert settings.model_name == DEFAULT_MODEL_NAME
    assert settings.request_timeout_seconds == DEFAULT_TIMEOUT_SECONDS


def test_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables correctly override defaults."""
    monkeypatch.setenv("AMANE_OLLAMA_URL", "http://192.168.1.100:11434")
    monkeypatch.setenv("AMANE_MODEL", "llama3.2:3b")
    monkeypatch.setenv("AMANE_TIMEOUT", "60.0")

    settings = Settings.from_env()
    assert settings.ollama_base_url == "http://192.168.1.100:11434"
    assert settings.model_name == "llama3.2:3b"
    assert settings.request_timeout_seconds == 60.0


def test_from_env_alternative_var_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify alternative environment variable names AMANE_OLLAMA_BASE_URL and AMANE_REQUEST_TIMEOUT work."""
    monkeypatch.delenv("AMANE_OLLAMA_URL", raising=False)
    monkeypatch.delenv("AMANE_TIMEOUT", raising=False)
    monkeypatch.setenv("AMANE_OLLAMA_BASE_URL", "http://custom-host:8000")
    monkeypatch.setenv("AMANE_REQUEST_TIMEOUT", "15.0")

    settings = Settings.from_env()
    assert settings.ollama_base_url == "http://custom-host:8000"
    assert settings.request_timeout_seconds == 15.0


def test_precedence_explicit_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify explicit parameters take precedence over environment variables."""
    monkeypatch.setenv("AMANE_OLLAMA_URL", "http://env-url:11434")
    monkeypatch.setenv("AMANE_MODEL", "env-model:3b")
    monkeypatch.setenv("AMANE_TIMEOUT", "99.0")

    settings = Settings.from_env(
        ollama_base_url="http://explicit-url:11434",
        model_name="explicit-model:3b",
        request_timeout_seconds=12.0,
    )
    assert settings.ollama_base_url == "http://explicit-url:11434"
    assert settings.model_name == "explicit-model:3b"
    assert settings.request_timeout_seconds == 12.0


def test_invalid_model_names() -> None:
    """Verify empty or non-string model names raise ConfigurationError."""
    for invalid in ("", "   ", "\t\n", None):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Model name must be a non-empty string"):
            Settings(model_name=invalid)  # type: ignore[arg-type]


def test_invalid_ollama_urls() -> None:
    """Verify invalid or non-HTTP/HTTPS URLs raise ConfigurationError without leaking secrets."""
    for invalid in (
        "",
        "   ",
        "ftp://localhost:11434",
        "file:///tmp/ollama",
        "not-a-url",
        "http://",
        "http:///path",
    ):
        with pytest.raises(ConfigurationError, match="Invalid Ollama base URL"):
            Settings(ollama_base_url=invalid)


def test_invalid_timeouts() -> None:
    """Verify non-positive or non-numeric timeout values raise ConfigurationError."""
    for invalid in (0, -1, -0.5, float("nan"), float("inf"), "invalid_str"):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Request timeout must be a positive number"):
            Settings(request_timeout_seconds=invalid)  # type: ignore[arg-type]


def test_invalid_env_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-numeric AMANE_TIMEOUT in environment raises ConfigurationError."""
    monkeypatch.setenv("AMANE_TIMEOUT", "not-a-number")
    with pytest.raises(ConfigurationError, match="Invalid AMANE_TIMEOUT environment variable"):
        Settings.from_env()


def test_system_prompt_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify system_prompt can be overridden via constructor, from_env, and environment variable."""
    # Explicit constructor
    settings = Settings(system_prompt="Custom prompt 1")
    assert settings.system_prompt == "Custom prompt 1"

    # Explicit from_env
    settings_env = Settings.from_env(system_prompt="Custom prompt 2")
    assert settings_env.system_prompt == "Custom prompt 2"

    # Via environment variable
    monkeypatch.setenv("AMANE_SYSTEM_PROMPT", "Env custom prompt")
    settings_from_env_var = Settings.from_env()
    assert settings_from_env_var.system_prompt == "Env custom prompt"


def test_invalid_system_prompt() -> None:
    """Verify non-string system_prompt raises ConfigurationError."""
    for invalid in (123, None, ["prompt"], {}):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="System prompt must be a string"):
            Settings(system_prompt=invalid)  # type: ignore[arg-type]


def test_max_context_messages_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify max_context_messages can be overridden via constructor, from_env, and environment variable."""
    # Explicit constructor
    settings = Settings(max_context_messages=15)
    assert settings.max_context_messages == 15

    # Explicit from_env
    settings_env = Settings.from_env(max_context_messages=8)
    assert settings_env.max_context_messages == 8

    # Via environment variable
    monkeypatch.setenv("AMANE_MAX_CONTEXT_MESSAGES", "20")
    settings_from_env_var = Settings.from_env()
    assert settings_from_env_var.max_context_messages == 20


def test_invalid_max_context_messages() -> None:
    """Verify non-positive or non-integer max_context_messages raises ConfigurationError."""
    # Strict validation: non-positive integers, booleans, floats, strings, None
    for invalid in (0, -1, -10, True, False, 12.5, "10", None, []):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Max context messages must be a positive integer"):
            Settings(max_context_messages=invalid)  # type: ignore[arg-type]


def test_invalid_env_max_context_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid AMANE_MAX_CONTEXT_MESSAGES in environment raises ConfigurationError."""
    for invalid in ("0", "-5", "not-a-number", "10.5", ""):
        if invalid == "":
            continue  # empty string falls back to default
        monkeypatch.setenv("AMANE_MAX_CONTEXT_MESSAGES", invalid)
        with pytest.raises(ConfigurationError, match="Invalid AMANE_MAX_CONTEXT_MESSAGES"):
            Settings.from_env()


def test_max_memory_retrieval_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify max_memory_retrieval can be overridden via constructor, from_env, and environment variable."""
    # Explicit constructor
    settings = Settings(max_memory_retrieval=8)
    assert settings.max_memory_retrieval == 8

    # Explicit from_env
    settings_env = Settings.from_env(max_memory_retrieval=3)
    assert settings_env.max_memory_retrieval == 3

    # Via environment variable
    monkeypatch.setenv("AMANE_MAX_MEMORY_RETRIEVAL", "7")
    settings_from_env_var = Settings.from_env()
    assert settings_from_env_var.max_memory_retrieval == 7


def test_invalid_max_memory_retrieval() -> None:
    """Verify non-positive or non-integer max_memory_retrieval raises ConfigurationError."""
    for invalid in (0, -1, -5, True, False, 5.5, "5", None, []):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Max memory retrieval must be a positive integer"):
            Settings(max_memory_retrieval=invalid)  # type: ignore[arg-type]


def test_invalid_env_max_memory_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid AMANE_MAX_MEMORY_RETRIEVAL in environment raises ConfigurationError."""
    for invalid in ("0", "-2", "abc", "5.5"):
        monkeypatch.setenv("AMANE_MAX_MEMORY_RETRIEVAL", invalid)
        with pytest.raises(ConfigurationError, match="Invalid AMANE_MAX_MEMORY_RETRIEVAL"):
            Settings.from_env()


def test_max_context_characters_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify max_context_characters can be overridden via constructor, from_env, and environment variable."""
    # Explicit constructor
    settings = Settings(max_context_characters=8000)
    assert settings.max_context_characters == 8000

    # Explicit from_env
    settings_env = Settings.from_env(max_context_characters=4000)
    assert settings_env.max_context_characters == 4000

    # Via environment variable
    monkeypatch.setenv("AMANE_MAX_CONTEXT_CHARACTERS", "32000")
    settings_from_env_var = Settings.from_env()
    assert settings_from_env_var.max_context_characters == 32000


def test_invalid_max_context_characters() -> None:
    """Verify non-positive or non-integer max_context_characters raises ConfigurationError."""
    for invalid in (0, -1, -500, True, False, 16000.5, "16000", None, []):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Max context characters must be a positive integer"):
            Settings(max_context_characters=invalid)  # type: ignore[arg-type]


def test_invalid_env_max_context_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid AMANE_MAX_CONTEXT_CHARACTERS in environment raises ConfigurationError."""
    for invalid in ("0", "-100", "not-a-number", "16000.5"):
        monkeypatch.setenv("AMANE_MAX_CONTEXT_CHARACTERS", invalid)
        with pytest.raises(ConfigurationError, match="Invalid AMANE_MAX_CONTEXT_CHARACTERS"):
            Settings.from_env()


def test_unload_on_exit_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unload_on_exit can be set via constructor, from_env, and environment variables."""
    # Explicit constructor
    settings_true = Settings(unload_on_exit=True)
    assert settings_true.unload_on_exit is True
    settings_false = Settings(unload_on_exit=False)
    assert settings_false.unload_on_exit is False

    # Explicit from_env
    settings_env_true = Settings.from_env(unload_on_exit=True)
    assert settings_env_true.unload_on_exit is True
    settings_env_false = Settings.from_env(unload_on_exit=False)
    assert settings_env_false.unload_on_exit is False

    # Valid truthy environment values
    for val in ("true", "1", "yes", "t", "y", "TRUE", "True", "YES"):
        monkeypatch.setenv("AMANE_UNLOAD_ON_EXIT", val)
        assert Settings.from_env().unload_on_exit is True

    # Valid falsy environment values
    for val in ("false", "0", "no", "f", "n", "FALSE", "False", "NO"):
        monkeypatch.setenv("AMANE_UNLOAD_ON_EXIT", val)
        assert Settings.from_env().unload_on_exit is False


def test_invalid_unload_on_exit() -> None:
    """Verify non-boolean unload_on_exit raises ConfigurationError in constructor."""
    for invalid in (1, 0, "true", "false", None, [], {}, 1.0):  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="Unload on exit must be a boolean"):
            Settings(unload_on_exit=invalid)  # type: ignore[arg-type]


def test_invalid_env_unload_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid AMANE_UNLOAD_ON_EXIT values in environment raise ConfigurationError."""
    for invalid in ("maybe", "2", "-1", "on", "off", "enabled", "disabled", "null"):
        monkeypatch.setenv("AMANE_UNLOAD_ON_EXIT", invalid)
        with pytest.raises(ConfigurationError, match="Invalid AMANE_UNLOAD_ON_EXIT"):
            Settings.from_env()
