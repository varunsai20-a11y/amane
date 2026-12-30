import asyncio
import json
import socket
import threading
import time

import httpx
import pytest

from amane.config import Settings
from amane.persona import DEFAULT_SYSTEM_PROMPT
from amane.providers.base import (
    ChatProvider,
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


def test_generate_includes_default_system_prompt_in_payload() -> None:
    """Verify OllamaProvider includes DEFAULT_SYSTEM_PROMPT in the outgoing JSON payload."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"response": "I am Amane."})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        reply = provider.generate("Who are you?")
        assert reply == "I am Amane."

    assert len(recorded_requests) == 1
    payload = json.loads(recorded_requests[0].content)
    assert payload["model"] == "qwen2.5:3b"
    assert payload["prompt"] == "Who are you?"
    assert payload["stream"] is False
    assert payload["system"] == DEFAULT_SYSTEM_PROMPT.strip()


def test_generate_omits_system_field_when_none_or_empty() -> None:
    """Verify OllamaProvider omits the system field when system_prompt is None or whitespace."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"response": "Plain response."})

    # None system prompt
    client1 = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client1, system_prompt=None) as provider:
        provider.generate("Test prompt 1")

    payload1 = json.loads(recorded_requests[0].content)
    assert "system" not in payload1
    assert payload1["prompt"] == "Test prompt 1"

    # Whitespace system prompt
    client2 = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client2, system_prompt="   \n\t  ") as provider:
        provider.generate("Test prompt 2")

    payload2 = json.loads(recorded_requests[1].content)
    assert "system" not in payload2
    assert payload2["prompt"] == "Test prompt 2"


def test_generate_custom_system_prompt_and_call_override() -> None:
    """Verify custom system prompt via constructor and per-call override."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"response": "Custom response."})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with OllamaProvider(client=client, system_prompt="Custom persona instructions") as provider:
        # Default for this instance
        provider.generate("Hello")
        payload1 = json.loads(recorded_requests[0].content)
        assert payload1["system"] == "Custom persona instructions"

        # Per-call override
        provider.generate("Hello again", system="Temporary override system prompt")
        payload2 = json.loads(recorded_requests[1].content)
        assert payload2["system"] == "Temporary override system prompt"

        # Per-call empty override disables system prompt
        provider.generate("Hello third", system="")
        payload3 = json.loads(recorded_requests[2].content)
        assert "system" not in payload3


def test_generate_preserves_user_prompt_intact() -> None:
    """Verify that user prompt text is preserved without alterations, prepending, or trimming."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"response": "Code response."})

    raw_user_prompt = "  def foo(x):\n      return x * 2\n\n# Test with <html> & 'quotes'  "

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        provider.generate(raw_user_prompt)

    payload = json.loads(recorded_requests[0].content)
    assert payload["prompt"] == raw_user_prompt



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


def test_get_installed_models_success() -> None:
    """Verify get_installed_models correctly extracts model names from Ollama /api/tags."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:3b"}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        models = provider.get_installed_models()
        assert models == ["qwen2.5:3b", "llama3.2:3b"]


def test_get_installed_models_connection_failure() -> None:
    """Verify connection failure in get_installed_models maps to ProviderConnectionError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Failed to connect", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderConnectionError, match="Unable to connect to Ollama service"):
            provider.get_installed_models()


def test_get_installed_models_timeout() -> None:
    """Verify timeout in get_installed_models maps to ProviderTimeoutError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client, timeout=2.0) as provider:
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            provider.get_installed_models()


def test_get_installed_models_http_error() -> None:
    """Verify HTTP error status in get_installed_models maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="returned HTTP status 502"):
            provider.get_installed_models()


def test_get_installed_models_malformed_json() -> None:
    """Verify non-JSON payload in get_installed_models maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="malformed non-JSON"):
            provider.get_installed_models()


def test_ollama_provider_implements_chat_protocol() -> None:
    """Verify OllamaProvider satisfies ChatProvider protocol."""
    provider = OllamaProvider()
    assert isinstance(provider, ChatProvider)
    provider.close()


def test_chat_success_and_role_ordering() -> None:
    """Verify successful chat parses response and constructs correct payload with system prompt."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        recorded_requests.append(request)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Follow-up response."},
                "done": True,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        result = provider.chat([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ])
        assert result == "Follow-up response."

    assert len(recorded_requests) == 1
    payload = json.loads(recorded_requests[0].content)
    assert payload["model"] == "qwen2.5:3b"
    assert payload["stream"] is False
    assert len(payload["messages"]) == 4

    # 1. System prompt first
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == DEFAULT_SYSTEM_PROMPT.strip()

    # 2. History turns in exact order
    assert payload["messages"][1] == {"role": "user", "content": "Hello"}
    assert payload["messages"][2] == {"role": "assistant", "content": "Hi there"}
    assert payload["messages"][3] == {"role": "user", "content": "How are you?"}


def test_chat_system_prompt_omitted_when_none() -> None:
    """Verify system message is omitted from chat payload when system_prompt is None."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Direct response."}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client, system_prompt=None) as provider:
        provider.chat([{"role": "user", "content": "Hello"}])

    payload = json.loads(recorded_requests[0].content)
    assert len(payload["messages"]) == 1
    assert payload["messages"][0] == {"role": "user", "content": "Hello"}


def test_chat_empty_messages_raises_error() -> None:
    """Verify passing empty messages list raises ProviderResponseError."""
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200)))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="cannot be empty"):
            provider.chat([])


def test_chat_connection_failure() -> None:
    """Verify connection failure in chat maps to ProviderConnectionError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderConnectionError, match="Unable to connect"):
            provider.chat([{"role": "user", "content": "Hello"}])


def test_chat_timeout() -> None:
    """Verify timeout in chat maps to ProviderTimeoutError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            provider.chat([{"role": "user", "content": "Hello"}])


def test_chat_http_error_status() -> None:
    """Verify non-2xx status in chat maps to ProviderResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Error")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError, match="returned HTTP status 500"):
            provider.chat([{"role": "user", "content": "Hello"}])


def test_chat_malformed_json_and_missing_content() -> None:
    """Verify non-JSON or missing content field in chat maps to ProviderResponseError."""
    # 1. Non-JSON
    client1 = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text="not-json")))
    with OllamaProvider(client=client1) as provider:
        with pytest.raises(ProviderResponseError, match="malformed non-JSON"):
            provider.chat([{"role": "user", "content": "Hello"}])

    # 2. Missing message object
    client2 = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"other": "data"})))
    with OllamaProvider(client=client2) as provider:
        with pytest.raises(ProviderResponseError, match="missing or invalid 'message' object"):
            provider.chat([{"role": "user", "content": "Hello"}])

    # 3. Missing or empty content in message
    client3 = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"message": {"role": "assistant", "content": "  "}})))
    with OllamaProvider(client=client3) as provider:
        with pytest.raises(ProviderResponseError, match="missing or empty 'content' field"):
            provider.chat([{"role": "user", "content": "Hello"}])


def test_ollama_http_status_error_does_not_expose_json_error_detail() -> None:
    """Provider errors never display server-controlled response bodies."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            headers={"content-type": "application/json"},
            json={"error": "model 'qwen2.5:3b' not found, try pulling it first"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        expected = "Ollama service returned HTTP status 404."
        with pytest.raises(ProviderResponseError) as exc_info_gen:
            provider.generate("test")
        assert str(exc_info_gen.value) == expected

        with pytest.raises(ProviderResponseError) as exc_info_chat:
            provider.chat([{"role": "user", "content": "test"}])
        assert str(exc_info_chat.value) == expected

        with pytest.raises(ProviderResponseError) as exc_info_models:
            provider.get_installed_models()
        assert str(exc_info_models.value) == expected


def test_ollama_http_status_error_omits_long_error_body() -> None:
    """Long server-side diagnostics are not shared with the desktop."""
    long_error = "This is a very long error message that repeats over and over again to test capping: " + ("x" * 250)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            headers={"content-type": "application/json"},
            json={"error": long_error},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError) as exc_info:
            provider.generate("test")
        err_msg = str(exc_info.value)
        assert err_msg == "Ollama service returned HTTP status 500."


def test_ollama_http_status_error_ignores_html_payload() -> None:
    """Verify HTML payload is not echoed as error detail."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502,
            headers={"content-type": "text/html"},
            text="<html><body><h1>502 Bad Gateway</h1></body></html>",
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        with pytest.raises(ProviderResponseError) as exc_info:
            provider.generate("test")
        assert str(exc_info.value) == "Ollama service returned HTTP status 502."


def test_unload_model_success_payload_and_endpoint() -> None:
    """Verify unload request targets configured model, /api/generate endpoint, and keep_alive: 0."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"done": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(model="custom-model:7b", client=client) as provider:
        success = provider.unload_model()
        assert success is True

    assert len(recorded_requests) == 1
    req = recorded_requests[0]
    assert req.method == "POST"
    assert req.url.path == "/api/generate"
    payload = json.loads(req.content)
    assert payload == {"model": "custom-model:7b", "keep_alive": 0}


def test_unload_model_timeout_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unload request timeout is strictly bounded to at most 1.5 seconds."""
    recorded_timeouts: list[float] = []
    original_timeout = asyncio.timeout

    def spy_timeout(delay: float | None) -> asyncio.Timeout:
        if delay is not None:
            recorded_timeouts.append(delay)
        return original_timeout(delay)

    monkeypatch.setattr(asyncio, "timeout", spy_timeout)

    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"done": True})))
    with OllamaProvider(client=client) as provider:
        # Default timeout
        provider.unload_model()
        assert len(recorded_timeouts) == 1
        assert recorded_timeouts[0] == 1.5

        # Attempting larger timeout should be clamped to 1.5s
        provider.unload_model(timeout=10.0)
        assert len(recorded_timeouts) == 2
        assert recorded_timeouts[1] == 1.5

        # Shorter timeout respected
        provider.unload_model(timeout=0.3)
        assert len(recorded_timeouts) == 3
        assert recorded_timeouts[2] == pytest.approx(0.3)


def test_unload_model_bounded_wait_on_deliberately_non_completing_operation() -> None:
    """Verify shutdown wait is bounded even when unload operation is deliberately non-completing."""
    event = asyncio.Event()

    async def hanging_handler(request: httpx.Request) -> httpx.Response:
        await event.wait()  # Deliberately non-completing
        return httpx.Response(200, json={"done": True})

    client = httpx.Client(transport=httpx.MockTransport(hanging_handler))
    with OllamaProvider(client=client) as provider:
        t0 = time.monotonic()
        # Test with a tight deadline of 0.05 seconds
        success = provider.unload_model(timeout=0.05)
        elapsed = time.monotonic() - t0

        assert success is False
        # The operation must have been cancelled and returned control within a tight bound
        assert elapsed < 0.5


def test_unload_model_preflight_expired_deadline_aborts_without_request() -> None:
    """Verify unload_model immediately returns False without sending HTTP request if deadline has passed."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"done": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        # Clock is at 100.0, deadline is at 99.0 (already expired)
        success = provider.unload_model(deadline=99.0, clock=lambda: 100.0)
        assert success is False

    # Zero HTTP requests should have been made
    assert len(recorded_requests) == 0


def test_unload_model_postflight_deadline_exceeded_returns_false() -> None:
    """Verify unload_model returns False if wall-clock elapsed time exceeded deadline."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    # Clock returns 10.0 on pre-flight, and 12.0 on post-flight (past 11.5 deadline)
    clock_readings = [10.0, 12.0]
    clock_fn = lambda: clock_readings.pop(0) if clock_readings else 15.0

    with OllamaProvider(client=client) as provider:
        success = provider.unload_model(timeout=1.5, clock=clock_fn)
        assert success is False


def test_unload_model_deterministic_blocking_fake() -> None:
    """Verify deterministic mock timeout simulation fails non-fatally without arbitrary sleep."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Socket read timed out under bounded deadline", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        success = provider.unload_model()
        assert success is False


def test_unload_model_handles_connection_error_safely() -> None:
    """Verify connection failure returns False without raising an exception."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused by Ollama", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        success = provider.unload_model()
        assert success is False


def test_unload_model_handles_timeout_error_safely() -> None:
    """Verify timeout failure returns False without raising an exception."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("Unload timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        success = provider.unload_model()
        assert success is False


def test_unload_model_handles_http_errors_safely() -> None:
    """Verify HTTP 404, 500, or 503 error responses return False safely."""
    for code in (404, 500, 503):
        def handler(request: httpx.Request, status=code) -> httpx.Response:
            return httpx.Response(status, json={"error": "model not found or error"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with OllamaProvider(client=client) as provider:
            success = provider.unload_model()
            assert success is False


def test_unload_model_handles_unexpected_non_json_body_safely() -> None:
    """Verify 200 OK with non-JSON or plain text body does not raise an exception."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="OK")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        success = provider.unload_model()
        assert success is True


def test_generate_and_chat_use_the_same_resource_limits() -> None:
    """Verify both request routes use the same bounded runner settings."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "gen reply"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "chat reply"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaProvider(client=client) as provider:
        provider.generate("test prompt")
        provider.chat([{"role": "user", "content": "test chat"}])

    assert len(recorded_requests) == 2
    gen_payload = json.loads(recorded_requests[0].content)
    assert gen_payload["keep_alive"] == "90s"
    assert gen_payload["options"] == {"num_ctx": 4096, "num_predict": 1024, "num_thread": 4}
    chat_payload = json.loads(recorded_requests[1].content)
    assert chat_payload["keep_alive"] == "90s"
    assert chat_payload["options"] == {"num_ctx": 4096, "num_predict": 1024, "num_thread": 4}


def test_unload_model_bounded_wait_on_real_local_hanging_socket() -> None:
    """Prove strict 1.5s deadline and in-flight socket cancellation against a server that never responds."""
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(("127.0.0.1", 0))
    server_socket.listen(1)
    port = server_socket.getsockname()[1]

    stop_server = threading.Event()
    client_conn: list[socket.socket] = []

    def run_server() -> None:
        try:
            server_socket.settimeout(2.0)
            conn, _ = server_socket.accept()
            client_conn.append(conn)
            # Read whatever request arrives, but never send an HTTP response
            try:
                conn.recv(1024)
            except OSError:
                pass
            stop_server.wait(5.0)
        except (socket.timeout, OSError):
            pass

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    try:
        provider = OllamaProvider(base_url=f"http://127.0.0.1:{port}")
        t0 = time.monotonic()
        # Bound to 0.1s against the completely silent local socket server
        result = provider.unload_model(timeout=0.1)
        elapsed = time.monotonic() - t0

        assert result is False
        assert elapsed < 0.5, f"Expected timeout < 0.5s, but took {elapsed:.3f}s"
    finally:
        stop_server.set()
        for conn in client_conn:
            try:
                conn.close()
            except OSError:
                pass
        server_socket.close()
        server_thread.join(timeout=1.0)
        provider.close()


def test_unload_model_real_local_socket_success_200() -> None:
    """Verify unload_model returns True over real network socket when local server responds HTTP 200."""
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(("127.0.0.1", 0))
    server_socket.listen(1)
    port = server_socket.getsockname()[1]

    recorded_request: list[bytes] = []

    def run_server() -> None:
        try:
            server_socket.settimeout(2.0)
            conn, _ = server_socket.accept()
            raw_data = b""
            while b"\r\n\r\n" not in raw_data:
                chunk = conn.recv(1024)
                if not chunk:
                    break
                raw_data += chunk

            header_part, _, body_part = raw_data.partition(b"\r\n\r\n")
            content_len = 0
            for line in header_part.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    content_len = int(line.split(b":")[1].strip())
                    break
            while len(body_part) < content_len:
                chunk = conn.recv(1024)
                if not chunk:
                    break
                body_part += chunk

            recorded_request.append(header_part + b"\r\n\r\n" + body_part)
            body = b'{"done": true}'
            response = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                b"Connection: close\r\n\r\n" + body
            )
            conn.sendall(response)
            conn.close()
        except (socket.timeout, OSError):
            pass

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    try:
        provider = OllamaProvider(base_url=f"http://127.0.0.1:{port}", model="test-socket-model")
        result = provider.unload_model(timeout=1.0)
        assert result is True
        assert len(recorded_request) == 1
        req_str = recorded_request[0].decode("utf-8", errors="replace")
        assert "POST /api/generate" in req_str
        assert '"keep_alive": 0' in req_str or '"keep_alive":0' in req_str
    finally:
        server_socket.close()
        server_thread.join(timeout=1.0)
        provider.close()


def test_unload_model_never_reuses_synchronous_transport() -> None:
    """Verify OllamaProvider never passes a synchronous HTTPTransport to AsyncClient."""
    # When initialized with standard sync client, its transport is httpx.HTTPTransport
    sync_client = httpx.Client()
    assert isinstance(sync_client._transport, httpx.HTTPTransport)
    assert not isinstance(sync_client._transport, httpx.AsyncBaseTransport)

    # Provider configured with synchronous client pointing to a dummy closed port
    provider = OllamaProvider(base_url="http://127.0.0.1:1", client=sync_client)
    # If the provider attempted to reuse sync_client._transport in AsyncClient,
    # AsyncClient.__aenter__ would raise AttributeError: 'HTTPTransport' object has no attribute '__aenter__'
    # and fail with an unexpected error. With genuine async client, it attempts genuine async request
    # and safely fails with ConnectError -> False.
    result = provider.unload_model(timeout=0.1)
    assert result is False
    provider.close()


def test_unload_model_propagates_unexpected_internal_failures() -> None:
    """Verify unload_model does NOT swallow unexpected internal errors (e.g. AttributeError, TypeError)."""
    async_client = httpx.AsyncClient()

    async def broken_post(*args, **kwargs):
        raise AttributeError("Internal unexpected attribute error")

    async_client.post = broken_post  # type: ignore[assignment]

    with OllamaProvider(async_client=async_client) as provider:
        with pytest.raises(AttributeError, match="Internal unexpected attribute error"):
            provider.unload_model()


def test_unload_model_supports_direct_async_client_injection() -> None:
    """Verify unload_model accepts explicit async_client parameter."""
    recorded_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        return httpx.Response(200, json={"done": True})

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with OllamaProvider(model="injected-model") as provider:
        result = provider.unload_model(async_client=async_client)
        assert result is True

    assert len(recorded_requests) == 1
    req = recorded_requests[0]
    payload = json.loads(req.content)
    assert payload == {"model": "injected-model", "keep_alive": 0}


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


def test_cancelling_request_releases_the_single_inference_slot():
    async def scenario():
        entered = asyncio.Event()
        finish = asyncio.Event()
        requests = []

        async def dispatch(request):
            requests.append(request)
            if len(requests) == 1:
                entered.set()
                await finish.wait()
            return httpx.Response(200, json={"response": "Recovered response"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(dispatch)) as client:
            provider = OllamaProvider(async_client=client)
            first = asyncio.create_task(provider._async_post("/api/generate", {"model": provider.model}))
            await asyncio.wait_for(entered.wait(), 1)
            second = asyncio.create_task(provider._async_post("/api/generate", {"model": provider.model}))
            await asyncio.sleep(.08)
            assert len(requests) == 1
            with pytest.raises(ProviderTimeoutError, match="busy"):
                await provider._async_post("/api/generate", {})
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            reply = await asyncio.wait_for(second, 1)
            assert reply.json()["response"] == "Recovered response"

    asyncio.run(scenario())
