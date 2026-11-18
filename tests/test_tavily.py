"""Offline unit tests for Tavily search provider implementation."""

from dataclasses import FrozenInstanceError
import json
import httpx
import pytest

from amane.config import Settings
from amane.research.base import (
    SearchAuthenticationError,
    SearchConnectionError,
    SearchError,
    SearchProvider,
    SearchRateLimitError,
    SearchTimeoutError,
)
from amane.research.models import SearchResult
from amane.research.tavily import (
    TAVILY_MAX_ALLOWED_RESULTS,
    TAVILY_SEARCH_ENDPOINT,
    TavilySearchProvider,
)


def test_tavily_provider_protocol_conformance() -> None:
    """Verify TavilySearchProvider conforms to the SearchProvider runtime-checkable protocol."""
    provider = TavilySearchProvider(api_key="tvly-mock-key")
    assert isinstance(provider, SearchProvider)
    assert provider.name == "Tavily"
    assert provider.provider_name == "Tavily"
    provider.close()


def test_tavily_initialization_defaults_and_validation() -> None:
    """Verify default parameters, explicit overrides, and API key validation."""
    provider = TavilySearchProvider(api_key="tvly-test-key")
    assert provider.api_key == "tvly-test-key"
    assert provider.endpoint == TAVILY_SEARCH_ENDPOINT
    assert provider.timeout == 10.0
    provider.close()

    # Empty or None API key is resolved as None, and search() raises SearchAuthenticationError
    p_empty = TavilySearchProvider(api_key="")
    assert p_empty.api_key is None
    with pytest.raises(SearchAuthenticationError, match="Tavily API key is not configured"):
        p_empty.search("test")

    p_none = TavilySearchProvider(api_key=None)
    assert p_none.api_key is None
    with pytest.raises(SearchAuthenticationError, match="Tavily API key is not configured"):
        p_none.search("test")

    # Settings resolution
    settings = Settings(
        ollama_base_url="http://localhost:11434",
        model_name="qwen2.5:3b",
        tavily_api_key="tvly-settings-key",
        search_timeout_seconds=7.5,
    )
    provider_from_settings = TavilySearchProvider(settings=settings)
    assert provider_from_settings.api_key == "tvly-settings-key"
    assert provider_from_settings.timeout == 7.5
    provider_from_settings.close()


def test_tavily_search_request_contract() -> None:
    """Verify HTTP POST, endpoint, headers, and request body JSON structure."""
    captured_requests: list[httpx.Request] = []

    mock_response_payload = {
        "results": [
            {
                "title": "Python 3.12 Release Notes",
                "url": "https://docs.python.org/3/whatsnew/3.12.html",
                "content": "Python 3.12 introduces new features including isolated subinterpreters.",
                "score": 0.98,
                "published_date": "2023-10-02T12:00:00Z",
            }
        ],
        "usage": {"credits": 1},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json=mock_response_payload,
            headers={"content-type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="tvly-secret-12345", client=client)

    results = provider.search("python 3.12 features", count=5)

    assert len(captured_requests) == 1
    req = captured_requests[0]

    # 1. Method and Endpoint
    assert req.method == "POST"
    assert str(req.url) == "https://api.tavily.com/search"

    # 2. Authentication and Headers
    assert req.headers["authorization"] == "Bearer tvly-secret-12345"
    assert req.headers["content-type"] == "application/json"
    assert "Amane" in req.headers.get("user-agent", "")

    # 3. Payload contract
    payload = json.loads(req.content.decode("utf-8"))
    assert payload["query"] == "python 3.12 features"
    assert payload["search_depth"] == "basic"
    assert payload["topic"] == "general"
    assert payload["max_results"] == 5
    assert payload["include_answer"] is False
    assert payload["include_raw_content"] is False
    assert payload["include_usage"] is True

    # 4. Results mapping
    assert len(results) == 1
    r = results[0]
    assert r.title == "Python 3.12 Release Notes"
    assert r.url == "https://docs.python.org/3/whatsnew/3.12.html"
    assert r.description == "Python 3.12 introduces new features including isolated subinterpreters."
    assert r.published_date == "2023-10-02T12:00:00Z"
    assert r.extra == {"score": 0.98}


def test_tavily_search_bounds_max_results() -> None:
    """Verify max_results is bounded between 1 and Tavily's max limit of 20."""
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"results": []}, headers={"content-type": "application/json"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="mock-key", max_results=20, client=client)

    # Count exceeds 20 -> clamped to 20
    provider.search("test high count", count=50)
    assert captured_payloads[-1]["max_results"] == TAVILY_MAX_ALLOWED_RESULTS

    # Count zero or negative -> clamped to 1
    provider.search("test zero count", count=0)
    assert captured_payloads[-1]["max_results"] == 1

    provider.search("test negative count", count=-5)
    assert captured_payloads[-1]["max_results"] == 1


def test_tavily_search_empty_query_returns_empty_without_request() -> None:
    """Verify whitespace or empty query returns [] immediately without making an HTTP request."""
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json={"results": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="mock-key", client=client)

    assert provider.search("") == []
    assert provider.search("   ") == []
    assert call_count == 0


def test_tavily_search_url_validation_and_deduplication() -> None:
    """Verify URL validation (HTTP/HTTPS only) and canonical URL deduplication."""
    mock_payload = {
        "results": [
            {
                "title": "First Occurrence",
                "url": "https://example.com/docs/",
                "content": "First occurrence content",
            },
            {
                "title": "Duplicate with Trailing Slash Difference",
                "url": "https://example.com/docs",
                "content": "Duplicate content",
            },
            {
                "title": "Duplicate with Case Difference in Host",
                "url": "HTTPS://EXAMPLE.COM/docs",
                "content": "Case duplicate",
            },
            {
                "title": "Different Page",
                "url": "https://example.com/about",
                "content": "About page",
            },
            {
                "title": "Invalid FTP Scheme",
                "url": "ftp://files.example.com/pub",
                "content": "FTP content",
            },
            {
                "title": "Invalid Javascript Scheme",
                "url": "javascript:alert(1)",
                "content": "JS exploit",
            },
            {
                "title": "Missing Host",
                "url": "https://",
                "content": "Malformed",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload, headers={"content-type": "application/json"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="mock-key", client=client)

    results = provider.search("test urls")
    assert len(results) == 2
    assert results[0].title == "First Occurrence"
    assert results[0].url == "https://example.com/docs/"
    assert results[1].title == "Different Page"
    assert results[1].url == "https://example.com/about"


def test_tavily_search_malformed_results_skipped() -> None:
    """Verify non-dict items, empty titles, and missing URLs are skipped safely."""
    mock_payload = {
        "results": [
            "non-dict string",
            12345,
            None,
            {"title": "", "url": "https://example.com/empty-title"},
            {"title": "   ", "url": "https://example.com/spaces-title"},
            {"title": "Missing URL"},
            {"title": "Empty URL", "url": ""},
            {"title": "Valid Result", "url": "https://example.com/valid", "content": "Valid description"},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload, headers={"content-type": "application/json"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="mock-key", client=client)

    results = provider.search("test malformed items")
    assert len(results) == 1
    assert results[0].title == "Valid Result"
    assert results[0].url == "https://example.com/valid"
    assert results[0].description == "Valid description"


def test_tavily_search_invalid_json_payload() -> None:
    """Verify non-JSON response or non-dict JSON response raises SearchError."""
    # Non-JSON HTML response
    def handler_html(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>Bad Gateway</html>", headers={"content-type": "text/html"})

    client_html = httpx.Client(transport=httpx.MockTransport(handler_html))
    provider_html = TavilySearchProvider(api_key="mock-key", client=client_html)
    with pytest.raises(SearchError, match="malformed non-JSON payload"):
        provider_html.search("test")

    # Non-object JSON (list)
    def handler_list(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3], headers={"content-type": "application/json"})

    client_list = httpx.Client(transport=httpx.MockTransport(handler_list))
    provider_list = TavilySearchProvider(api_key="mock-key", client=client_list)
    with pytest.raises(SearchError, match="unexpected non-object JSON payload"):
        provider_list.search("test")


def test_tavily_search_http_401_and_403_authentication_errors() -> None:
    """Verify HTTP 401 and 403 status codes map to SearchAuthenticationError."""
    for code in (401, 403):
        def handler(request: httpx.Request, status=code) -> httpx.Response:
            return httpx.Response(
                status,
                json={"detail": {"error": f"Invalid API key, code {status}"}},
                headers={"content-type": "application/json"},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = TavilySearchProvider(api_key="mock-key", client=client)
        with pytest.raises(SearchAuthenticationError, match=f"HTTP status {code}"):
            provider.search("test auth")


def test_tavily_search_http_429_432_433_rate_limit_errors() -> None:
    """Verify HTTP 429, 432 (plan limit exceeded), and 433 (payg limit) map to SearchRateLimitError."""
    test_cases = [
        (429, "Too Many Requests: Rate limit exceeded"),
        (432, "Plan limit exceeded: 1,000 monthly credits exhausted"),
        (433, "Pay-as-you-go limit exceeded"),
    ]

    for status_code, msg in test_cases:
        def handler(request: httpx.Request, status=status_code, text=msg) -> httpx.Response:
            return httpx.Response(
                status,
                json={"detail": {"error": text}},
                headers={"content-type": "application/json"},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = TavilySearchProvider(api_key="mock-key", client=client)
        with pytest.raises(SearchRateLimitError, match=f"HTTP status {status_code}"):
            provider.search("test rate limit")


def test_tavily_search_http_5xx_and_other_errors() -> None:
    """Verify HTTP 500, 502, 503, and 404 status codes map to SearchError."""
    for code in (500, 502, 503, 404):
        def handler(request: httpx.Request, status=code) -> httpx.Response:
            return httpx.Response(
                status,
                json={"detail": {"error": f"Server issue {status}"}},
                headers={"content-type": "application/json"},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = TavilySearchProvider(api_key="mock-key", client=client)
        with pytest.raises(SearchError, match=f"HTTP status {code}"):
            provider.search("test server error")


def test_tavily_search_timeout_error() -> None:
    """Verify network timeouts map to SearchTimeoutError with precise duration message."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Socket read timed out")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="mock-key", timeout=4.5, client=client)
    with pytest.raises(SearchTimeoutError, match="timed out after 4.5s"):
        provider.search("test timeout")


def test_tavily_search_connection_errors() -> None:
    """Verify DNS, Connection Refused, TLS, and generic connection errors map to SearchConnectionError."""
    # 1. DNS resolution failure
    def handler_dns(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")

    client_dns = httpx.Client(transport=httpx.MockTransport(handler_dns))
    provider_dns = TavilySearchProvider(api_key="mock-key", client=client_dns)
    with pytest.raises(SearchConnectionError, match="DNS resolution failed for Tavily Search host"):
        provider_dns.search("test dns")

    # 2. Connection refused / host unreachable
    def handler_refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused by peer")

    client_refused = httpx.Client(transport=httpx.MockTransport(handler_refused))
    provider_refused = TavilySearchProvider(api_key="mock-key", client=client_refused)
    with pytest.raises(SearchConnectionError, match="Connection refused or host unreachable"):
        provider_refused.search("test refused")

    # 3. TLS handshake failure
    def handler_tls(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("SSL: CERTIFICATE_VERIFY_FAILED")

    client_tls = httpx.Client(transport=httpx.MockTransport(handler_tls))
    provider_tls = TavilySearchProvider(api_key="mock-key", client=client_tls)
    with pytest.raises(SearchConnectionError, match="TLS/SSL handshake failed"):
        provider_tls.search("test tls")

    # 4. Generic RequestError
    def handler_req_err(request: httpx.Request) -> httpx.Response:
        raise httpx.RequestError("Protocol error")

    client_req_err = httpx.Client(transport=httpx.MockTransport(handler_req_err))
    provider_req_err = TavilySearchProvider(api_key="mock-key", client=client_req_err)
    with pytest.raises(SearchConnectionError, match="Network request to Tavily Search failed"):
        provider_req_err.search("test generic req")


def test_tavily_secret_redaction_in_repr_and_errors() -> None:
    """Verify API key is strictly redacted and never leaked in repr, str, or error messages."""
    secret = "tvly-super-secret-key-999888"
    provider = TavilySearchProvider(api_key=secret)

    # 1. repr and str check
    assert secret not in repr(provider)
    assert secret not in str(provider)
    assert "has_api_key=True" in repr(provider)

    # 2. Error response check
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": f"Invalid key {secret}"},
            headers={"content-type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider_error = TavilySearchProvider(api_key=secret, client=client)

    with pytest.raises(SearchAuthenticationError) as exc_info:
        provider_error.search("test secret leak")

    assert secret not in str(exc_info.value)
    provider.close()


def test_tavily_client_lifecycle_and_context_manager() -> None:
    """Verify resource cleanup via close() and context manager support."""
    # Context manager
    with TavilySearchProvider(api_key="mock-key") as provider:
        assert provider.client is not None
        assert not provider.client.is_closed

    assert provider.client.is_closed

    # Explicit close
    p2 = TavilySearchProvider(api_key="mock-key")
    p2.close()
    assert p2.client.is_closed

    # External client ownership
    external_client = httpx.Client()
    p3 = TavilySearchProvider(api_key="mock-key", client=external_client)
    p3.close()
    # External client should NOT be closed because own_client=False
    assert not external_client.is_closed
    external_client.close()
