"""Greenhouse public job board discovery adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import re

from amane.discovery.base import (
    DiscoveryPayloadError,
    DiscoverySecurityError,
    JobSourceProvider,
)
from amane.discovery.models import RawJobRecord, SearchCriteria, compute_content_hash
from amane.discovery.network import SafeHttpClient

GREENHOUSE_ALLOWED_HOSTS: set[str] = {"boards-api.greenhouse.io"}
SAFE_IDENTIFIER_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_\-]+$")


class GreenhouseJobSourceProvider(JobSourceProvider):
    """Adapter fetching public jobs from the official Greenhouse Job Board REST API."""

    def __init__(
        self,
        http_client: SafeHttpClient | None = None,
        allow_dns_resolution: bool = True,
    ) -> None:
        self._http = http_client or SafeHttpClient()
        self._allow_dns = allow_dns_resolution

    @property
    def provider_name(self) -> str:
        return "greenhouse"

    def discover_jobs(
        self,
        board_identifier: str,
        criteria: SearchCriteria | None = None,
    ) -> list[RawJobRecord]:
        """Fetch jobs for a Greenhouse board token."""
        if not isinstance(board_identifier, str) or not board_identifier.strip():
            raise DiscoverySecurityError("Greenhouse board identifier must be a non-empty string.")

        clean_token = board_identifier.strip()
        if not SAFE_IDENTIFIER_PATTERN.match(clean_token):
            raise DiscoverySecurityError(
                f"Invalid Greenhouse board identifier '{clean_token}'. Allowed: alphanumeric, hyphens, underscores."
            )

        url = f"https://boards-api.greenhouse.io/v1/boards/{clean_token}/jobs?content=true"
        payload = self._http.get_json(
            url,
            allowed_hosts=GREENHOUSE_ALLOWED_HOSTS,
            allow_dns_resolution=self._allow_dns,
        )

        if not isinstance(payload, dict) or "jobs" not in payload:
            raise DiscoveryPayloadError(
                f"Expected JSON object with 'jobs' array from Greenhouse for board '{clean_token}'."
            )

        jobs_data = payload.get("jobs")
        if not isinstance(jobs_data, list):
            raise DiscoveryPayloadError(
                f"Invalid 'jobs' structure in Greenhouse response for board '{clean_token}'."
            )

        fetched_at = datetime.now(timezone.utc).isoformat()
        records: list[RawJobRecord] = []
        seen_ids: set[str] = set()

        for item in jobs_data:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id")
            if raw_id is None:
                continue
            ext_id = str(raw_id).strip()
            if not ext_id or ext_id in seen_ids:
                continue
            seen_ids.add(ext_id)

            item_source_url = item.get("absolute_url") or url
            c_hash = compute_content_hash(item)

            record = RawJobRecord(
                source_provider=self.provider_name,
                board_identifier=clean_token,
                external_job_id=ext_id,
                source_url=item_source_url,
                raw_payload=item,
                fetched_at=fetched_at,
                content_hash=c_hash,
            )
            records.append(record)

            if criteria and criteria.limit and len(records) >= criteria.limit:
                break

        return records
