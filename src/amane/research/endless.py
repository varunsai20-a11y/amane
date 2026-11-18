"""Endless Search API provider implementation."""

from typing import Any
from urllib.parse import urlsplit
import httpx

from amane.config import (
    DEFAULT_MAX_SEARCH_RESULTS,
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
    Settings,
)
from amane.research.base import (
    SearchAuthenticationError,
    SearchConnectionError,
    SearchError,
    SearchRateLimitError,
    SearchTimeoutError,
)
from amane.research.models import SearchResult

ENDLESS_SEARCH_ENDPOINT = "https://search.endless.sbs/api/v1/search"
DEFAULT_USER_AGENT = "Amane/0.1.0 (Windows; Personal Assistant)"


def _is_valid_url(url: str) -> bool:
    """Validate that a URL is an absolute HTTP or HTTPS URL with a valid hostname."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlsplit(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _canonicalize_url(url: str) -> str:
    """Normalize a URL for deterministic duplicate detection without modifying the display URL."""
    try:
        parsed = urlsplit(url.strip())
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        if (scheme == "http" and netloc.endswith(":80")) or (
            scheme == "https" and netloc.endswith(":443")
        ):
            netloc = netloc.rsplit(":", 1)[0]
        path = parsed.path.rstrip("/")
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{scheme}://{netloc}{path}{query}"
    except Exception:
        return url.strip().lower()


def _format_search_http_status_error(
    exc: httpx.HTTPStatusError, secret_to_redact: str | None = None
) -> str:
    """Format a concise, sanitized error message from an HTTPStatusError.

    Extracts error details from response body if structured JSON, capping length,
    collapsing whitespace, ignoring raw HTML, and ensuring secrets are redacted.
    """
    status_code = exc.response.status_code
    detail = ""
    try:
        content_type = exc.response.headers.get("content-type", "")
        if "application/json" in content_type:
            data = exc.response.json()
            if isinstance(data, dict):
                for key in ("message", "description", "error"):
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        detail = val.strip()
                        break
                    elif isinstance(val, dict) and "message" in val and isinstance(val["message"], str):
                        detail = val["message"].strip()
                        break
    except Exception:
        detail = ""

    if detail:
        cleaned = " ".join(detail.split())
        if len(cleaned) > 150:
            cleaned = cleaned[:147] + "..."
        if secret_to_redact and secret_to_redact in cleaned:
            cleaned = cleaned.replace(secret_to_redact, "[REDACTED]")
        return f"Endless Search returned HTTP status {status_code}: {cleaned}"

    return f"Endless Search returned HTTP status {status_code}."


def _categorize_connect_error(exc: httpx.ConnectError) -> str:
    """Classify an httpx.ConnectError into a concise, sanitized diagnostic message."""
    curr: BaseException | None = exc
    visited: set[int] = set()
    is_dns = False
    is_tls = False
    is_refused = False

    while curr and id(curr) not in visited:
        visited.add(id(curr))
        curr_str = str(curr).lower()
        curr_type = type(curr).__name__.lower()
        if (
            "gaierror" in curr_type
            or "getaddrinfo" in curr_str
            or "name or service not known" in curr_str
            or "nodename" in curr_str
            or "11001" in curr_str
        ):
            is_dns = True
            break
        if (
            "ssl" in curr_type
            or "ssl" in curr_str
            or "cert" in curr_type
            or "cert" in curr_str
            or "handshake" in curr_str
        ):
            is_tls = True
            break
        if (
            "connectionrefused" in curr_type
            or "refused" in curr_str
            or "unreachable" in curr_str
            or "10061" in curr_str
        ):
            is_refused = True
            break
        curr = curr.__cause__ or curr.__context__

    if is_dns:
        return "Unable to connect: DNS resolution failed for Endless Search host."
    if is_tls:
        return "Unable to connect: TLS/SSL handshake failed with Endless Search host."
    if is_refused:
        return "Unable to connect: Connection refused or host unreachable."
    return "Unable to connect to Endless Search service."


class EndlessSearchProvider:
    """Search provider communicating with Endless Search API."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float | None = None,
        max_results: int | None = None,
        client: httpx.Client | None = None,
        settings: Settings | None = None,
        endpoint: str = ENDLESS_SEARCH_ENDPOINT,
    ) -> None:
        """Initialize EndlessSearchProvider.

        Args:
            api_key: Optional explicit API key string.
            timeout: Optional explicit search request timeout in seconds.
            max_results: Optional explicit maximum search results limit.
            client: Optional httpx.Client instance (used for dependency injection / mocking).
            settings: Optional Settings instance from which configuration is resolved.
            endpoint: Web search API endpoint URL.
        """
        if settings is not None:
            resolved_key = (
                api_key if api_key is not None else settings.endless_search_key
            )
            resolved_timeout = (
                timeout if timeout is not None else settings.search_timeout_seconds
            )
            resolved_max_results = (
                max_results if max_results is not None else settings.max_search_results
            )
        else:
            resolved_key = api_key
            resolved_timeout = (
                timeout if timeout is not None else DEFAULT_SEARCH_TIMEOUT_SECONDS
            )
            resolved_max_results = (
                max_results if max_results is not None else DEFAULT_MAX_SEARCH_RESULTS
            )

        self.api_key = resolved_key.strip() if resolved_key and resolved_key.strip() else None
        self.timeout = float(resolved_timeout)
        self.max_results = int(resolved_max_results)
        self.endpoint = endpoint
        self._custom_client = client is not None
        self._client = client or httpx.Client(timeout=self.timeout)

    def search(self, query: str, count: int = 5) -> list[SearchResult]:
        """Execute a search query using the Endless Search API.

        Args:
            query: The search query string.
            count: Requested maximum number of search results to return.

        Returns:
            A list of SearchResult domain objects.

        Raises:
            SearchAuthenticationError: If the API key is missing or authentication fails.
            SearchTimeoutError: If the search request times out.
            SearchRateLimitError: If API rate limits are exceeded (HTTP 429).
            SearchConnectionError: If network connectivity fails.
            SearchError: If the response is malformed or an HTTP error occurs.
        """
        if not self.api_key or not self.api_key.strip():
            raise SearchAuthenticationError("Endless Search API key is not configured.")

        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            return []

        bounded_count = min(count, self.max_results)
        if bounded_count <= 0:
            return []

        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
        }
        params = {
            "q": clean_query,
            "type": "web",
        }

        try:
            response = self._client.get(self.endpoint, headers=headers, params=params)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise SearchTimeoutError(
                f"Request to Endless Search timed out after {self.timeout}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise SearchConnectionError(_categorize_connect_error(exc)) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            sanitized_msg = _format_search_http_status_error(exc, secret_to_redact=self.api_key)
            if status_code in (401, 403):
                raise SearchAuthenticationError(sanitized_msg) from exc
            if status_code == 429:
                raise SearchRateLimitError(sanitized_msg) from exc
            raise SearchError(sanitized_msg) from exc
        except httpx.RequestError as exc:
            raise SearchConnectionError(
                "Network request to Endless Search failed."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise SearchError("Endless Search returned malformed non-JSON payload.") from exc

        if not isinstance(data, dict):
            raise SearchError("Endless Search returned an unexpected non-object JSON payload.")

        results_list = data.get("results")
        if results_list is None and "data" in data and isinstance(data["data"], list):
            results_list = data["data"]

        if results_list is None or not isinstance(results_list, list):
            return []

        search_results: list[SearchResult] = []
        seen_canonical_urls: set[str] = set()

        for item in results_list:
            if len(search_results) >= bounded_count:
                break

            if not isinstance(item, dict):
                continue

            raw_url = item.get("url")
            if not isinstance(raw_url, str) or not _is_valid_url(raw_url):
                continue

            canonical = _canonicalize_url(raw_url)
            if canonical in seen_canonical_urls:
                continue

            title = item.get("title")
            if not isinstance(title, str) or not title.strip():
                continue

            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                content = item.get("snippet")
            if not isinstance(content, str) or not content.strip():
                content = item.get("description")

            clean_desc = content.strip() if isinstance(content, str) else ""

            published_date = None
            raw_date = item.get("publishedDate") or item.get("published_date")
            if isinstance(raw_date, str) and raw_date.strip():
                published_date = raw_date.strip()

            extra: dict[str, Any] = {}
            if "category" in item and isinstance(item["category"], str):
                extra["category"] = item["category"]
            if "engine" in item and isinstance(item["engine"], str):
                extra["engine"] = item["engine"]
            if "engines" in item and isinstance(item["engines"], list):
                extra["engines"] = [e for e in item["engines"] if isinstance(e, str)]
            if "score" in item and isinstance(item["score"], (int, float)):
                extra["score"] = float(item["score"])

            try:
                result = SearchResult(
                    title=title.strip(),
                    url=raw_url.strip(),
                    description=clean_desc,
                    published_date=published_date,
                    extra=extra,
                )
                seen_canonical_urls.add(canonical)
                search_results.append(result)
            except ValueError:
                continue

        return search_results

    def close(self) -> None:
        """Release underlying HTTP client resources."""
        self._client.close()

    def __enter__(self) -> "EndlessSearchProvider":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def __repr__(self) -> str:
        has_key = self.api_key is not None
        return (
            f"EndlessSearchProvider(has_api_key={has_key}, "
            f"timeout={self.timeout}, max_results={self.max_results})"
        )
