"""Ollama provider implementation using httpx."""

from typing import Any
import httpx

from amane.providers.base import (
    ProviderConnectionError,
    ProviderResponseError,
    ProviderTimeoutError,
)


class OllamaProvider:
    """Provider for communicating with a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._custom_client = client is not None
        self._client = client or httpx.Client(timeout=timeout)

    def generate(self, prompt: str) -> str:
        """Send a single prompt to the local Ollama instance and return the generated text."""
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ProviderConnectionError(
                f"Unable to connect to Ollama service at {self.base_url}. Ensure the service is active."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to Ollama timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderResponseError(
                f"Ollama service returned HTTP status {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(
                f"Network request to Ollama failed at {self.base_url}."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Ollama returned malformed non-JSON payload.") from exc

        if not isinstance(data, dict):
            raise ProviderResponseError("Ollama returned an unexpected non-object JSON payload.")

        raw_response = data.get("response")
        if raw_response is None or not isinstance(raw_response, str) or not raw_response.strip():
            raise ProviderResponseError("Ollama response contained a missing or empty 'response' field.")

        return raw_response

    def close(self) -> None:
        """Close the underlying HTTP client resources."""
        self._client.close()

    def __enter__(self) -> "OllamaProvider":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
