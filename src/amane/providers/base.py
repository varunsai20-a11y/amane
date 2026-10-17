"""Base abstractions and domain exceptions for language model providers."""

from typing import Protocol, runtime_checkable


class ProviderError(Exception):
    """Base exception for all language model provider errors."""


class ProviderConnectionError(ProviderError):
    """Raised when the provider service cannot be reached."""


class ProviderTimeoutError(ProviderError):
    """Raised when a request to the provider service times out."""


class ProviderResponseError(ProviderError):
    """Raised when the provider returns an HTTP error, malformed JSON, or invalid payload."""


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol defining the interface for language model providers."""

    def generate(self, prompt: str) -> str:
        """Generate a text completion for the given prompt."""
        ...

    def close(self) -> None:
        """Release underlying network and client resources."""
        ...

    def __enter__(self) -> "LLMProvider":
        ...

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        ...


@runtime_checkable
class ChatProvider(Protocol):
    """Protocol defining the interface for multi-turn chat language model providers."""

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        """Generate a response given a list of conversation message dictionaries."""
        ...
