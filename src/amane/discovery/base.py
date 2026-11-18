"""Base protocols and exception hierarchy for Amane job discovery."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from amane.discovery.models import RawJobRecord, SearchCriteria


class DiscoveryError(Exception):
    """Base exception for all job discovery errors."""


class DiscoverySecurityError(DiscoveryError):
    """Raised when a discovery request violates security constraints (SSRF, bad scheme, etc.)."""


class DiscoveryNetworkError(DiscoveryError):
    """Raised when network transport fails (DNS resolution failure, connection drop)."""


class DiscoveryTimeoutError(DiscoveryNetworkError):
    """Raised when a network operation exceeds configured connection or read timeouts."""


class DiscoveryRateLimitError(DiscoveryError):
    """Raised when an ATS provider throttles discovery requests (HTTP 429)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class DiscoveryHTTPError(DiscoveryError):
    """Raised when an ATS provider returns a non-2xx HTTP status code."""

    def __init__(
        self,
        message: str,
        status_code: int,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class DiscoveryPayloadError(DiscoveryError):
    """Raised when an ATS response is malformed, oversized, or missing expected structure."""


@runtime_checkable
class JobSourceProvider(Protocol):
    """Protocol implemented by public ATS and job board discovery adapters."""

    @property
    def provider_name(self) -> str:
        """Normalized identifier for the ATS provider (e.g. 'greenhouse', 'lever', 'ashby')."""
        ...

    def discover_jobs(
        self,
        board_identifier: str,
        criteria: SearchCriteria | None = None,
    ) -> list[RawJobRecord]:
        """Fetch raw job records from a public board or organization token.

        Args:
            board_identifier: Public token, board slug, or company name.
            criteria: Optional filter criteria for query-time narrowing.

        Returns:
            List of fetched raw job records.

        Raises:
            DiscoverySecurityError: If URL, host, or redirects fail security checks.
            DiscoveryTimeoutError: If connection or read exceeds timeout limits.
            DiscoveryRateLimitError: If provider returns HTTP 429.
            DiscoveryHTTPError: If provider returns other 4xx or 5xx responses.
            DiscoveryPayloadError: If payload exceeds 5 MB or cannot be parsed.
            DiscoveryNetworkError: If transport or DNS resolution fails.
        """
        ...
