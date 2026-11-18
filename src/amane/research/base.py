"""Base abstractions, protocols, and exceptions for search providers."""

from typing import Protocol, runtime_checkable

from amane.research.models import SearchResult


class SearchError(Exception):
    """Base exception for all search provider errors."""


class SearchAuthenticationError(SearchError):
    """Raised when search provider authentication fails (e.g., missing or invalid API key)."""


class SearchTimeoutError(SearchError):
    """Raised when a search request times out."""


class SearchRateLimitError(SearchError):
    """Raised when search provider rate limits are exceeded."""


class SearchConnectionError(SearchError):
    """Raised when the search provider cannot be reached."""


@runtime_checkable
class SearchProvider(Protocol):
    """Protocol defining the interface for web search providers."""

    def search(self, query: str, count: int = 5) -> list[SearchResult]:
        """Execute a search query and return a bounded list of normalized search results.

        Args:
            query: The search query string.
            count: Maximum number of search results to return.

        Returns:
            A list of SearchResult domain objects.

        Raises:
            SearchError: If search execution fails.
        """
        ...
