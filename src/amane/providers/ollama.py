import asyncio
import json
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
import threading
from collections.abc import Callable
import time
from typing import Any
import httpx

from amane.config import DEFAULT_MODEL_NAME, Settings
from amane.persona import DEFAULT_SYSTEM_PROMPT
from amane.providers.base import (
    ProviderConnectionError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
)


_INFERENCE_OPTIONS = {"num_ctx": 4096, "num_predict": 1024, "num_thread": 4}
_KEEP_ALIVE = "90s"

_request_slots = threading.BoundedSemaphore(2)
_inference_slot = threading.BoundedSemaphore(1)
_cancel_check: ContextVar[Callable[[], None] | None] = ContextVar("ollama_cancel_check", default=None)


@contextmanager
def inference_cancellation(check: Callable[[], None]):
    """Propagate a turn's cancellation through synchronous planner and synthesis calls."""
    token = _cancel_check.set(check)
    try:
        yield
    finally:
        _cancel_check.reset(token)


def _format_http_status_error(exc: httpx.HTTPStatusError) -> str:
    # Error bodies are server-controlled and may contain input text.
    return f"Ollama service returned HTTP status {exc.response.status_code}."


class OllamaProvider:
    """Provider for communicating with a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = DEFAULT_MODEL_NAME,
        timeout: float = 30.0,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = min(120.0, float(timeout))
        self.system_prompt = system_prompt
        self._custom_client = client is not None
        self._client = client or httpx.Client(timeout=self.timeout, trust_env=False)
        self._async_client = async_client
        self._reconnect_after = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> "OllamaProvider":
        return cls(
            base_url=settings.ollama_base_url, model=settings.model_name,
            timeout=settings.request_timeout_seconds,
            system_prompt=settings.system_prompt or DEFAULT_SYSTEM_PROMPT,
        )

    @asynccontextmanager
    async def _inference(self):
        if time.monotonic() < self._reconnect_after:
            raise ProviderConnectionError("The local Ollama service is reconnecting. Please try again shortly.")
        if not _request_slots.acquire(blocking=False):
            raise ProviderTimeoutError("Local Qwen is busy. Please try again shortly.")
        acquired = False
        try:
            async with asyncio.timeout(self.timeout):
                end_queue_wait = time.monotonic() + 4
                while not (acquired := _inference_slot.acquire(blocking=False)):
                    if time.monotonic() >= end_queue_wait:
                        raise ProviderTimeoutError("Local Qwen is busy. Please try again shortly.")
                    await asyncio.sleep(.05)
                yield
        except (httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            self._reconnect_after = time.monotonic() + 1.5
            raise ProviderConnectionError("The local Ollama connection was lost or is unavailable. Please try again.") from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderTimeoutError(f"Local Qwen did not finish within {self.timeout:g} seconds.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (502, 503, 504):
                self._reconnect_after = time.monotonic() + 1.5
            raise ProviderResponseError(_format_http_status_error(exc)) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError("The local Ollama request failed.") from exc
        finally:
            if acquired:
                _inference_slot.release()
            _request_slots.release()

    @asynccontextmanager
    async def _client_session(self):
        if self._async_client is not None:
            yield self._async_client
        else:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=min(2.0, self.timeout)), trust_env=False
            ) as client:
                yield client

    async def _async_post(self, path, payload):
        async with self._inference(), self._client_session() as client:
            response = await client.post(f"{self.base_url}{path}", json=payload)
            response.raise_for_status()
            return response

    def _post(self, path: str, payload: dict[str, Any]) -> httpx.Response:
        payload["options"] = _INFERENCE_OPTIONS
        payload["keep_alive"] = _KEEP_ALIVE
        if self._custom_client and self._async_client is None:
            # The injected synchronous transport belongs to the embedding caller.
            response = self._client.post(f"{self.base_url}{path}", json=payload)
            response.raise_for_status()
            return response

        async def post():
            check = _cancel_check.get()
            if check is None:
                return await self._async_post(path, payload)
            check()
            request = asyncio.create_task(self._async_post(path, payload))
            try:
                while not request.done():
                    await asyncio.wait({request}, timeout=.05)
                    check()
                return request.result()
            finally:
                if not request.done():
                    request.cancel()
                # Retrieve any result or exception when cancellation wins the race.
                with suppress(Exception, asyncio.CancelledError):
                    await request

        return asyncio.run(post())

    def health(self) -> str:
        """Query local reachability and installed model without scheduling inference."""
        try:
            installed = self.get_installed_models(timeout=2.0)
        except ProviderError:
            return f"{self.model} — Ollama is unreachable"
        if self.model not in installed:
            return f"{self.model} — Ollama is reachable, model is missing"
        return f"{self.model} — Ollama is reachable, model is installed"

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Send a single prompt to the local Ollama instance and return the generated text."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        effective_system = system if system is not None else self.system_prompt
        if effective_system and effective_system.strip():
            payload["system"] = effective_system.strip()

        try:
            response = self._post("/api/generate", payload)
        except httpx.ConnectError as exc:
            raise ProviderConnectionError(
                f"Unable to connect to Ollama service at {self.base_url}. Ensure the service is active."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to Ollama timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderResponseError(_format_http_status_error(exc)) from exc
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

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        """Send a list of message turns to Ollama /api/chat and return the generated text.

        Args:
            messages: Chronological list of message dictionaries with 'role' and 'content'.
            system: Optional system prompt to override the provider's default system prompt.

        Returns:
            The generated assistant reply text.

        Raises:
            ProviderConnectionError: If the Ollama service cannot be reached.
            ProviderTimeoutError: If the request times out.
            ProviderResponseError: If Ollama returns an HTTP error, malformed JSON, or empty response.
        """
        if not messages:
            raise ProviderResponseError("Chat messages sequence cannot be empty.")

        payload = self._chat_payload(messages, system, stream=False)

        try:
            response = self._post("/api/chat", payload)
        except httpx.ConnectError as exc:
            raise ProviderConnectionError(
                f"Unable to connect to Ollama service at {self.base_url}. Ensure the service is active."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to Ollama timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderResponseError(_format_http_status_error(exc)) from exc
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

        message_obj = data.get("message")
        if not isinstance(message_obj, dict):
            raise ProviderResponseError("Ollama response contained a missing or invalid 'message' object.")

        raw_content = message_obj.get("content")
        if raw_content is None or not isinstance(raw_content, str) or not raw_content.strip():
            raise ProviderResponseError("Ollama response contained a missing or empty 'content' field.")

        return raw_content

    def _chat_payload(self, messages, system, *, stream: bool) -> dict[str, Any]:
        payload_messages: list[dict[str, str]] = []

        effective_system = system if system is not None else self.system_prompt
        if effective_system and effective_system.strip():
            payload_messages.append({"role": "system", "content": effective_system.strip()})

        for msg in messages:
            payload_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        return {
            "model": self.model,
            "messages": payload_messages,
            "stream": stream,
        }

    async def stream_chat(self, messages: list[dict[str, str]], system: str | None = None):
        """Stream Ollama reply text and close the transport on cancellation."""
        if self._custom_client:
            yield self.chat(messages, system=system)
            return
        url = f"{self.base_url}/api/chat"
        payload = self._chat_payload(messages, system, stream=True)
        payload["options"] = _INFERENCE_OPTIONS
        payload["keep_alive"] = _KEEP_ALIVE
        try:
            async with self._inference(), self._client_session() as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.is_error:
                        await response.aread()
                        response.raise_for_status()
                    has_text = False
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        if not isinstance(event, dict) or event.get("error"):
                            raise ProviderResponseError("Ollama interrupted the streamed reply.")
                        message = event.get("message") or {}
                        if not isinstance(message, dict):
                            raise ProviderResponseError("Ollama returned an invalid streamed message.")
                        content = message.get("content", "")
                        if isinstance(content, str) and content:
                            has_text = has_text or bool(content.strip())
                            yield content
                        if event.get("done") is True and has_text:
                            return
                    raise ProviderResponseError("Ollama finished without a complete text reply.")
        except httpx.HTTPStatusError as exc:
            raise ProviderResponseError(_format_http_status_error(exc)) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"Request to Ollama timed out after {self.timeout}s.") from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(f"Network request to Ollama failed at {self.base_url}.") from exc
        except ValueError as exc:
            raise ProviderResponseError("Ollama returned a malformed streamed reply.") from exc

    def get_installed_models(self, *, timeout: float | None = None) -> list[str]:
        """Query Ollama /api/tags and return a list of installed model names."""
        url = f"{self.base_url}/api/tags"
        try:
            response = self._client.get(url, timeout=timeout or self.timeout)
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
            raise ProviderResponseError(_format_http_status_error(exc)) from exc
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

        models = data.get("models")
        if not isinstance(models, list):
            return []

        model_names: list[str] = []
        for m in models:
            if isinstance(m, dict) and "name" in m and isinstance(m["name"], str):
                model_names.append(m["name"])
        return model_names

    def unload_model(
        self,
        timeout: float = 1.5,
        *,
        deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        async_client: httpx.AsyncClient | None = None,
    ) -> bool:
        """Request Ollama to unload the configured model from memory by setting keep_alive to 0.

        This method sends a POST request to Ollama's /api/generate endpoint with keep_alive: 0.
        It enforces a strictly bounded shutdown wait using an end-to-end deadline and
        an asynchronous HTTP transport wrapped in an explicit timeout. When the deadline expires,
        in-flight socket I/O is cancelled and control returns immediately to shutdown.
        Any network, timeout, HTTP, or unexpected response errors are caught safely and
        will not interrupt or break process shutdown.

        Args:
            timeout: Maximum timeout in seconds (bounded to at most 1.5s).
            deadline: Optional monotonic clock deadline timestamp. If provided, remaining
                budget is evaluated against clock().
            clock: Monotonic clock source for deterministic deadline testing (default: time.monotonic).
            async_client: Optional httpx.AsyncClient for testing or dependency injection.

        Returns:
            True if Ollama returned a successful HTTP 200 response within the deadline,
            False otherwise.
        """
        start_time = clock()
        bounded_timeout = min(max(float(timeout), 0.0), 1.5)

        if deadline is not None:
            effective_deadline = min(deadline, start_time + bounded_timeout)
            remaining = effective_deadline - start_time
        else:
            effective_deadline = start_time + bounded_timeout
            remaining = bounded_timeout

        if remaining <= 0.0:
            return False

        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "keep_alive": 0,
        }

        active_async_client = async_client if async_client is not None else self._async_client
        mock_transport = None
        if active_async_client is None and self._custom_client:
            # Check if custom client has an AsyncBaseTransport (such as MockTransport).
            # NEVER reuse a synchronous HTTPTransport as an async one!
            candidate = getattr(self._client, "_transport", None)
            if isinstance(candidate, httpx.AsyncBaseTransport) and not isinstance(
                candidate, httpx.HTTPTransport
            ):
                mock_transport = candidate

        async def _do_unload() -> bool:
            try:
                async with asyncio.timeout(remaining):
                    if active_async_client is not None:
                        response = await active_async_client.post(url, json=payload)
                        response.raise_for_status()
                        return clock() <= effective_deadline
                    elif mock_transport is not None:
                        async with httpx.AsyncClient(transport=mock_transport) as client:
                            response = await client.post(url, json=payload)
                            response.raise_for_status()
                            return clock() <= effective_deadline
                    else:
                        async with httpx.AsyncClient(trust_env=False) as client:
                            response = await client.post(url, json=payload)
                            response.raise_for_status()
                            return clock() <= effective_deadline
            except (TimeoutError, asyncio.CancelledError, httpx.RequestError, httpx.HTTPStatusError):
                return False

        return asyncio.run(_do_unload())

    def close(self) -> None:
        """Close the underlying HTTP client resources."""
        self._client.close()
        if self._async_client is not None and not self._async_client.is_closed:
            try:
                asyncio.run(self._async_client.aclose())
            except Exception:
                pass

    def __enter__(self) -> "OllamaProvider":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
