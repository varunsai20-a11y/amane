"""Web research package for Amane."""

from amane.research.base import (
    SearchAuthenticationError,
    SearchConnectionError,
    SearchError,
    SearchProvider,
    SearchRateLimitError,
    SearchTimeoutError,
)
from amane.research.endless import EndlessSearchProvider
from amane.research.engine import (
    DEFAULT_RESEARCH_SYSTEM_PROMPT,
    ResearchEngine,
    format_research_sources_prompt,
)
from amane.research.models import ResearchResult, SearchResult, format_source_footer
from amane.research.tavily import TavilySearchProvider

__all__ = [
    "DEFAULT_RESEARCH_SYSTEM_PROMPT",
    "EndlessSearchProvider",
    "ResearchEngine",
    "ResearchResult",
    "SearchAuthenticationError",
    "SearchConnectionError",
    "SearchError",
    "SearchProvider",
    "SearchRateLimitError",
    "SearchResult",
    "SearchTimeoutError",
    "TavilySearchProvider",
    "format_research_sources_prompt",
    "format_source_footer",
]
