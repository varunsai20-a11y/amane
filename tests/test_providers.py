"""Tests for language model providers."""

import httpx
import pytest

from amane.config import Settings
from amane.providers.base import (
    LLMProvider,
    ProviderConnectionError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from amane.providers.ollama import OllamaProvider


def test_ollama_provider_implements_protocol() -> None:
    """Verify OllamaProvider adheres to LLMProvider protocol."""
    provider = OllamaProvider()
    assert isinstance(provider, LLMProvider)
    provider.close()


def test_generate_success() -> None:
    """Verify successful generation parses and returns the response field."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        return httpx.Response(200, json={"response": "Hello, world!"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        result = provider.generate("Hi")
        assert result == "Hello, world!"


def test_generate_connection_failure() -> None:
    """Verify connection failure maps to ProviderConnectionError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Failed to connect", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderConnectionError, match="Unable to connect to Ollama service"):
            provider.generate("Hi")


def test_generate_timeout() -> None:
    """Verify request timeout maps to ProviderTimeoutError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client, timeout=5.0) as provider:
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            provider.generate("Hi")


def test_generate_http_error_status() -> None:
    """Verify non-2xx HTTP status maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="returned HTTP status 500"):
            provider.generate("Hi")


def test_generate_malformed_json() -> None:
    """Verify non-JSON response maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>error</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="malformed non-JSON"):
            provider.generate("Hi")


def test_generate_missing_response_field() -> None:
    """Verify JSON without 'response' key maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"other_key": "value"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="missing or empty 'response' field"):
            provider.generate("Hi")


def test_generate_empty_response_field() -> None:
    """Verify JSON with blank 'response' string maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "   "})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="missing or empty 'response' field"):
            provider.generate("Hi")


def test_generate_non_object_json() -> None:
    """Verify non-dict JSON payload maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["unexpected", "array"])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="unexpected non-object JSON"):
            provider.generate("Hi")


def test_provider_close_and_context_manager() -> None:
    """Verify close() closes the underlying HTTP client."""
    client = httpx.Client()
    assert not client.is_closed
    with OllamaProvider(client=client) as provider:
        assert not client.is_closed
    assert client.is_closed


@pytest.mark.integration
def test_live_ollama_generate() -> None:
    """Live integration test against running local Ollama instance."""
    settings = Settings()
    with OllamaProvider(
        base_url=settings.ollama_base_url,
        model=settings.model_name,
        timeout=settings.request_timeout_seconds,
    ) as provider:
        reply = provider.generate("Reply with 'TEST_OK' and nothing else.")
        assert isinstance(reply, str)
        assert len(reply.strip()) > 0
