"""Lever public postings API discovery adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from urllib.parse import urlencode

from amane.discovery.base import (
    DiscoveryPayloadError,
    DiscoverySecurityError,
    JobSourceProvider,
)
from amane.discovery.models import RawJobRecord, SearchCriteria, compute_content_hash
from amane.discovery.network import SafeHttpClient

LEVER_ALLOWED_HOSTS: set[str] = {"api.lever.co", "api.eu.lever.co"}
SAFE_IDENTIFIER_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_\-]+$")


class LeverJobSourceProvider(JobSourceProvider):
    """Adapter fetching public jobs from the official Lever Postings REST API."""

    def __init__(
        self,
        http_client: SafeHttpClient | None = None,
        use_eu_endpoint: bool = False,
        allow_dns_resolution: bool = True,
    ) -> None:
        self._http = http_client or SafeHttpClient()
        self._use_eu = use_eu_endpoint
        self._allow_dns = allow_dns_resolution

    @property
    def provider_name(self) -> str:
        return "lever"

    def discover_jobs(
        self,
        board_identifier: str,
        criteria: SearchCriteria | None = None,
    ) -> list[RawJobRecord]:
        """Fetch jobs for a Lever company identifier."""
        if not isinstance(board_identifier, str) or not board_identifier.strip():
            raise DiscoverySecurityError("Lever company identifier must be a non-empty string.")

        clean_token = board_identifier.strip()
        if not SAFE_IDENTIFIER_PATTERN.match(clean_token):
            raise DiscoverySecurityError(
                f"Invalid Lever company identifier '{clean_token}'. Allowed: alphanumeric, hyphens, underscores."
            )

        host = "api.eu.lever.co" if self._use_eu else "api.lever.co"
        query = {"mode": "json"}
        if criteria and criteria.limit is not None and criteria.limit > 0:
            query["limit"] = str(criteria.limit)
        url = f"https://{host}/v0/postings/{clean_token}?{urlencode(query)}"

        payload = self._http.get_json(
            url,
            allowed_hosts=LEVER_ALLOWED_HOSTS,
            allow_dns_resolution=self._allow_dns,
        )

        if not isinstance(payload, list):
            raise DiscoveryPayloadError(
                f"Expected top-level JSON array from Lever for company '{clean_token}'."
            )

        fetched_at = datetime.now(timezone.utc).isoformat()
        records: list[RawJobRecord] = []
        seen_ids: set[str] = set()

        for item in payload:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id")
            if raw_id is None:
                continue
            ext_id = str(raw_id).strip()
            if not ext_id or ext_id in seen_ids:
                continue
            seen_ids.add(ext_id)

            hosted_url = item.get("hostedUrl") or url
            c_hash = compute_content_hash(item)

            record = RawJobRecord(
                source_provider=self.provider_name,
                board_identifier=clean_token,
                external_job_id=ext_id,
                source_url=hosted_url,
                raw_payload=item,
                fetched_at=fetched_at,
                content_hash=c_hash,
            )
            records.append(record)

            if criteria and criteria.limit and len(records) >= criteria.limit:
                break

        return records
