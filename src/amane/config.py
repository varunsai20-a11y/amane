"""Configuration settings and validation for Amane."""

from dataclasses import dataclass
import math
import os
from urllib.parse import urlsplit

from amane.persona import DEFAULT_SYSTEM_PROMPT


class ConfigurationError(ValueError):
    """Raised when configuration values are invalid."""


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "qwen2.5:3b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_CONTEXT_MESSAGES = 10
DEFAULT_MAX_MEMORY_RETRIEVAL = 5
DEFAULT_MAX_CONTEXT_CHARACTERS = 16000
DEFAULT_UNLOAD_ON_EXIT = False


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for model provider and storage."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    model_name: str = DEFAULT_MODEL_NAME
    request_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_context_messages: int = DEFAULT_MAX_CONTEXT_MESSAGES
    max_memory_retrieval: int = DEFAULT_MAX_MEMORY_RETRIEVAL
    max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS
    unload_on_exit: bool = DEFAULT_UNLOAD_ON_EXIT

    @classmethod
    def from_env(
        cls,
        ollama_base_url: str | None = None,
        model_name: str | None = None,
        request_timeout_seconds: float | None = None,
        system_prompt: str | None = None,
        max_context_messages: int | None = None,
        max_memory_retrieval: int | None = None,
        max_context_characters: int | None = None,
        unload_on_exit: bool | None = None,
    ) -> "Settings":
        """Resolve settings with precedence: Explicit args > Environment variables > Defaults.

        Supported environment variables:
            - AMANE_OLLAMA_URL / AMANE_OLLAMA_BASE_URL: Base URL for Ollama service.
            - AMANE_MODEL: Model name to use.
            - AMANE_TIMEOUT / AMANE_REQUEST_TIMEOUT: Request timeout in seconds.
            - AMANE_SYSTEM_PROMPT: Centralized system prompt instructions.
            - AMANE_MAX_CONTEXT_MESSAGES: Maximum conversation messages to retain in context (counts messages, not tokens).
            - AMANE_MAX_MEMORY_RETRIEVAL: Maximum memories to retrieve into context per request (must be positive integer).
            - AMANE_MAX_CONTEXT_CHARACTERS: Maximum character length of assembled context (must be positive integer).
            - AMANE_UNLOAD_ON_EXIT: Request Ollama model unload when CLI session terminates (default: false).
        """
        # 1. Base URL
        if ollama_base_url is None:
            env_url = os.environ.get("AMANE_OLLAMA_URL") or os.environ.get("AMANE_OLLAMA_BASE_URL")
            if env_url is not None and env_url.strip():
                ollama_base_url = env_url.strip()
            else:
                ollama_base_url = DEFAULT_OLLAMA_BASE_URL

        # 2. Model name
        if model_name is None:
            env_model = os.environ.get("AMANE_MODEL")
            if env_model is not None and env_model.strip():
                model_name = env_model.strip()
            else:
                model_name = DEFAULT_MODEL_NAME

        # 3. Timeout
        if request_timeout_seconds is None:
            env_timeout = os.environ.get("AMANE_TIMEOUT") or os.environ.get("AMANE_REQUEST_TIMEOUT")
            if env_timeout is not None and env_timeout.strip():
                try:
                    request_timeout_seconds = float(env_timeout.strip())
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_TIMEOUT environment variable: '{env_timeout}'. Must be a positive number."
                    )
            else:
                request_timeout_seconds = DEFAULT_TIMEOUT_SECONDS

        # 4. System prompt
        if system_prompt is None:
            env_prompt = os.environ.get("AMANE_SYSTEM_PROMPT")
            if env_prompt is not None and env_prompt.strip():
                system_prompt = env_prompt
            else:
                system_prompt = DEFAULT_SYSTEM_PROMPT

        # 5. Max context messages (counts stored messages, not tokens)
        if max_context_messages is None:
            env_max_context = os.environ.get("AMANE_MAX_CONTEXT_MESSAGES")
            if env_max_context is not None and env_max_context.strip():
                try:
                    val = int(env_max_context.strip())
                    if val <= 0:
                        raise ValueError()
                    max_context_messages = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_CONTEXT_MESSAGES environment variable: '{env_max_context}'. Must be a positive integer."
                    )
            else:
                max_context_messages = DEFAULT_MAX_CONTEXT_MESSAGES

        # 6. Max memory retrieval (counts memories to inject into context)
        if max_memory_retrieval is None:
            env_max_mem = os.environ.get("AMANE_MAX_MEMORY_RETRIEVAL")
            if env_max_mem is not None and env_max_mem.strip():
                try:
                    val = int(env_max_mem.strip())
                    if val <= 0:
                        raise ValueError()
                    max_memory_retrieval = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_MEMORY_RETRIEVAL environment variable: '{env_max_mem}'. Must be a positive integer."
                    )
            else:
                max_memory_retrieval = DEFAULT_MAX_MEMORY_RETRIEVAL

        # 7. Max context characters (counts characters of assembled context)
        if max_context_characters is None:
            env_max_chars = os.environ.get("AMANE_MAX_CONTEXT_CHARACTERS")
            if env_max_chars is not None and env_max_chars.strip():
                try:
                    val = int(env_max_chars.strip())
                    if val <= 0:
                        raise ValueError()
                    max_context_characters = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_CONTEXT_CHARACTERS environment variable: '{env_max_chars}'. Must be a positive integer."
                    )
            else:
                max_context_characters = DEFAULT_MAX_CONTEXT_CHARACTERS

        # 8. Unload on exit
        if unload_on_exit is None:
            env_unload = os.environ.get("AMANE_UNLOAD_ON_EXIT")
            if env_unload is not None and env_unload.strip():
                val = env_unload.strip().lower()
                if val in ("true", "1", "yes", "t", "y"):
                    unload_on_exit = True
                elif val in ("false", "0", "no", "f", "n"):
                    unload_on_exit = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_UNLOAD_ON_EXIT environment variable: '{env_unload}'. "
                        "Must be a boolean value (e.g. 'true' or 'false')."
                    )
            else:
                unload_on_exit = DEFAULT_UNLOAD_ON_EXIT

        return cls(
            ollama_base_url=ollama_base_url,
            model_name=model_name,
            request_timeout_seconds=request_timeout_seconds,
            system_prompt=system_prompt,
            max_context_messages=max_context_messages,
            max_memory_retrieval=max_memory_retrieval,
            max_context_characters=max_context_characters,
            unload_on_exit=unload_on_exit,
        )

    def __post_init__(self) -> None:
        """Validate configuration settings."""
        # Validate model_name
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ConfigurationError("Model name must be a non-empty string.")

        # Validate ollama_base_url
        if not isinstance(self.ollama_base_url, str) or not self.ollama_base_url.strip():
            raise ConfigurationError("Invalid Ollama base URL: must be a non-empty string.")

        parsed = urlsplit(self.ollama_base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ConfigurationError(
                f"Invalid Ollama base URL '{self.ollama_base_url}': URL must include http:// or https:// and a valid host."
            )

        # Validate request_timeout_seconds
        try:
            timeout_val = float(self.request_timeout_seconds)
            if timeout_val <= 0 or math.isnan(timeout_val) or math.isinf(timeout_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Request timeout must be a positive number, got '{self.request_timeout_seconds}'."
            )

        # Validate system_prompt
        if not isinstance(self.system_prompt, str):
            raise ConfigurationError("System prompt must be a string.")

        # Validate max_context_messages (counts individual messages, not tokens)
        if (
            not isinstance(self.max_context_messages, int)
            or isinstance(self.max_context_messages, bool)
            or self.max_context_messages <= 0
        ):
            raise ConfigurationError(
                f"Max context messages must be a positive integer, got '{self.max_context_messages}'."
            )

        # Validate max_memory_retrieval
        if (
            not isinstance(self.max_memory_retrieval, int)
            or isinstance(self.max_memory_retrieval, bool)
            or self.max_memory_retrieval <= 0
        ):
            raise ConfigurationError(
                f"Max memory retrieval must be a positive integer, got '{self.max_memory_retrieval}'."
            )

        # Validate max_context_characters
        if (
            not isinstance(self.max_context_characters, int)
            or isinstance(self.max_context_characters, bool)
            or self.max_context_characters <= 0
        ):
            raise ConfigurationError(
                f"Max context characters must be a positive integer, got '{self.max_context_characters}'."
            )

        # Validate unload_on_exit
        if not isinstance(self.unload_on_exit, bool):
            raise ConfigurationError(
                f"Unload on exit must be a boolean, got '{self.unload_on_exit}'."
            )
