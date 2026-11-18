"""Amane Job Discovery subsystem.

Provides public ATS adapters (Greenhouse, Lever, Ashby), safe network retrieval,
normalization, deduplication, and career storage persistence.
"""

from amane.discovery.ashby import AshbyJobSourceProvider
from amane.discovery.base import (
    DiscoveryError,
    DiscoveryHTTPError,
    DiscoveryNetworkError,
    DiscoveryPayloadError,
    DiscoveryRateLimitError,
    DiscoverySecurityError,
    DiscoveryTimeoutError,
    JobSourceProvider,
)
from amane.discovery.greenhouse import GreenhouseJobSourceProvider
from amane.discovery.lever import LeverJobSourceProvider
from amane.discovery.models import (
    DiscoverySummary,
    NormalizedJobPosting,
    RawJobRecord,
    SearchCriteria,
    compute_content_hash,
)
from amane.discovery.network import (
    MAX_RESPONSE_BYTES,
    PinnedSyncBackend,
    SafeHttpClient,
    check_ip_safety,
    validate_target_url,
)
from amane.discovery.normalizer import (
    JobNormalizer,
    clean_canonical_url,
    clean_html_text,
    compute_dedup_fingerprint,
    detect_role_type,
    detect_work_mode,
)
from amane.discovery.service import JobDiscoveryService

__all__ = [
    "AshbyJobSourceProvider",
    "DiscoveryError",
    "DiscoveryHTTPError",
    "DiscoveryNetworkError",
    "DiscoveryPayloadError",
    "DiscoveryRateLimitError",
    "DiscoverySecurityError",
    "DiscoverySummary",
    "DiscoveryTimeoutError",
    "GreenhouseJobSourceProvider",
    "JobDiscoveryService",
    "JobNormalizer",
    "JobSourceProvider",
    "LeverJobSourceProvider",
    "MAX_RESPONSE_BYTES",
    "NormalizedJobPosting",
    "PinnedSyncBackend",
    "RawJobRecord",
    "SafeHttpClient",
    "SearchCriteria",
    "check_ip_safety",
    "clean_canonical_url",
    "clean_html_text",
    "compute_content_hash",
    "compute_dedup_fingerprint",
    "detect_role_type",
    "detect_work_mode",
    "validate_target_url",
]
