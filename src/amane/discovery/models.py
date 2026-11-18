"""Domain models for public ATS job discovery and normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any


def compute_content_hash(data: dict[str, Any] | str | bytes) -> str:
    """Compute deterministic SHA-256 hex digest for job content payloads."""
    if isinstance(data, bytes):
        raw_bytes = data
    elif isinstance(data, str):
        raw_bytes = data.encode("utf-8")
    else:
        raw_bytes = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw_bytes).hexdigest()


@dataclass(frozen=True)
class SearchCriteria:
    """Criteria to optionally filter or query jobs during discovery."""

    role_type: str | None = None
    work_mode: str | None = None
    location_query: str | None = None
    keywords: list[str] = field(default_factory=list)
    limit: int | None = None


@dataclass(frozen=True)
class RawJobRecord:
    """Raw snapshot of a job posting fetched directly from an ATS endpoint."""

    source_provider: str
    board_identifier: str
    external_job_id: str
    source_url: str
    raw_payload: dict[str, Any]
    fetched_at: str
    content_hash: str


@dataclass(frozen=True)
class NormalizedJobPosting:
    """Standardized job posting representation ready for career storage and deduplication."""

    external_job_id: str
    ats_provider: str
    title: str
    location: str
    work_mode: str
    role_type: str
    source_url: str
    canonical_url: str
    official_apply_url: str | None
    description_text: str
    stipend_salary: str | None
    posted_at: str | None
    raw_content_hash: str
    dedup_fingerprint: str
    min_cgpa: float | None = None
    eligible_grad_years: str | None = None
    required_skills: str | None = None
    preferred_skills: str | None = None


@dataclass(frozen=True)
class DiscoverySummary:
    """Outcome summary of a job discovery run for a specific board."""

    board_identifier: str
    provider_name: str
    total_fetched: int
    created_count: int
    re_observed_count: int
    updated_count: int
    failed_count: int
    job_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
