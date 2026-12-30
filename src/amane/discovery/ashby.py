"""Ashby public job board discovery adapter."""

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

ASHBY_ALLOWED_HOSTS: set[str] = {"api.ashbyhq.com"}
SAFE_IDENTIFIER_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_\-]+$")


class AshbyJobSourceProvider(JobSourceProvider):
    """Adapter fetching public jobs from the official Ashby Posting API."""

    def __init__(
        self,
        http_client: SafeHttpClient | None = None,
        allow_dns_resolution: bool = True,
    ) -> None:
        self._http = http_client or SafeHttpClient()
        self._allow_dns = allow_dns_resolution

    @property
    def provider_name(self) -> str:
        return "ashby"

    def discover_jobs(
        self,
        board_identifier: str,
        criteria: SearchCriteria | None = None,
    ) -> list[RawJobRecord]:
        """Fetch jobs for an Ashby organization name."""
        if not isinstance(board_identifier, str) or not board_identifier.strip():
            raise DiscoverySecurityError("Ashby organization name must be a non-empty string.")

        clean_token = board_identifier.strip()
        if not SAFE_IDENTIFIER_PATTERN.match(clean_token):
            raise DiscoverySecurityError(
                f"Invalid Ashby organization identifier '{clean_token}'. Allowed: alphanumeric, hyphens, underscores."
            )

        url = f"https://api.ashbyhq.com/posting-api/job-board/{clean_token}?includeCompensation=true"

        payload = self._http.get_json(
            url,
            allowed_hosts=ASHBY_ALLOWED_HOSTS,
            allow_dns_resolution=self._allow_dns,
        )

        jobs_data = None
        if isinstance(payload, dict) and "jobs" in payload:
            jobs_data = payload.get("jobs")
        elif isinstance(payload, list):
            jobs_data = payload

        if not isinstance(jobs_data, list):
            raise DiscoveryPayloadError(
                f"Expected JSON object with 'jobs' array or JSON list from Ashby for organization '{clean_token}'."
            )

        fetched_at = datetime.now(timezone.utc).isoformat()
        records: list[RawJobRecord] = []
        seen_ids: set[str] = set()

        for item in jobs_data:
            if not isinstance(item, dict) or item.get("isListed") is False:
                continue
            raw_id = item.get("id")
            if raw_id is None:
                from urllib.parse import urlsplit

                try:
                    link = urlsplit(item.get("jobUrl") or "")
                except ValueError:
                    continue
                parts = link.path.strip("/").split("/")
                if (link.scheme != "https" or link.netloc != "jobs.ashbyhq.com"
                        or len(parts) != 2 or parts[0].casefold() != clean_token.casefold()
                        or not re.fullmatch(r"[0-9a-fA-F-]{36}", parts[1])):
                    continue
                raw_id = parts[1]
            ext_id = str(raw_id).strip()
            if not ext_id or ext_id in seen_ids:
                continue
            seen_ids.add(ext_id)

            job_url = item.get("jobUrl") or item.get("applyUrl") or url
            c_hash = compute_content_hash(item)

            record = RawJobRecord(
                source_provider=self.provider_name,
                board_identifier=clean_token,
                external_job_id=ext_id,
                source_url=job_url,
                raw_payload=item,
                fetched_at=fetched_at,
                content_hash=c_hash,
            )
            records.append(record)

            if criteria and criteria.limit and len(records) >= criteria.limit:
                break

        return records
