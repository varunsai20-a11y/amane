"""Live ATS requisition verifier evaluating active status and identity matches."""

from __future__ import annotations

import re

from amane.discovery.base import (
    DiscoveryHTTPError,
    DiscoveryNetworkError,
    DiscoveryPayloadError,
    DiscoveryRateLimitError,
    DiscoverySecurityError,
    DiscoveryTimeoutError,
)
from amane.discovery.greenhouse import GREENHOUSE_ALLOWED_HOSTS
from amane.discovery.lever import LEVER_ALLOWED_HOSTS
from amane.discovery.ashby import ASHBY_ALLOWED_HOSTS
from amane.discovery.models import compute_content_hash
from amane.discovery.network import SafeHttpClient
from amane.verification.models import RequisitionVerificationResult, get_utc_now_iso

SAFE_ID_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_\-]+$")


class RequisitionVerifier:
    """Verifies live requisition existence, identity, and active status directly against ATS APIs."""

    def __init__(
        self,
        http_client: SafeHttpClient | None = None,
        allow_dns_resolution: bool = True,
    ) -> None:
        self._http = http_client or SafeHttpClient()
        self._allow_dns = allow_dns_resolution

    def verify_requisition(
        self,
        ats_provider: str,
        board_token: str,
        requisition_id: str,
        expected_title: str | None = None,
    ) -> RequisitionVerificationResult:
        """Query ATS endpoint to verify exact vacancy status."""
        prov = ats_provider.lower().strip()
        now = get_utc_now_iso()

        if not SAFE_ID_PATTERN.match(board_token.strip()) or not SAFE_ID_PATTERN.match(requisition_id.strip()):
            return RequisitionVerificationResult(
                status="IDENTITY_MISMATCH",
                ats_provider=prov,
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url="",
                explanation=f"Malformed or unsafe board identifier '{board_token}' or requisition ID '{requisition_id}'.",
                verified_at=now,
            )

        if prov == "greenhouse":
            return self._verify_greenhouse(board_token.strip(), requisition_id.strip(), expected_title, now)
        elif prov == "lever":
            return self._verify_lever(board_token.strip(), requisition_id.strip(), expected_title, now)
        elif prov == "ashby":
            return self._verify_ashby(board_token.strip(), requisition_id.strip(), expected_title, now)
        else:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider=prov,
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url="",
                explanation=f"Direct live verification not supported for ATS provider '{prov}'.",
                verified_at=now,
            )

    def _verify_greenhouse(
        self, board_token: str, requisition_id: str, expected_title: str | None, now: str
    ) -> RequisitionVerificationResult:
        url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs/{requisition_id}"
        try:
            data = self._http.get_json(
                url,
                allowed_hosts=GREENHOUSE_ALLOWED_HOSTS,
                allow_dns_resolution=self._allow_dns,
            )
        except DiscoveryRateLimitError as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=429,
                explanation=f"Greenhouse rate limit encountered (HTTP 429). Cannot determine expiration: {exc}",
                verified_at=now,
            )
        except DiscoveryHTTPError as exc:
            if exc.status_code == 404:
                return RequisitionVerificationResult(
                    status="EXPIRED",
                    ats_provider="greenhouse",
                    board_token=board_token,
                    requisition_id=requisition_id,
                    observed_url=url,
                    http_status=404,
                    explanation="Requisition returned HTTP 404 Not Found on Greenhouse. Vacancy is closed or unlisted.",
                    verified_at=now,
                )
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=exc.status_code,
                explanation=f"Greenhouse returned HTTP {exc.status_code}: {exc.response_body or ''}",
                verified_at=now,
            )
        except (DiscoveryTimeoutError, DiscoveryNetworkError) as exc:
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Network or timeout error contacting Greenhouse endpoint: {exc}",
                verified_at=now,
            )
        except Exception as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Unexpected error querying Greenhouse: {exc}",
                verified_at=now,
            )

        if not isinstance(data, dict):
            return RequisitionVerificationResult(
                status="IDENTITY_MISMATCH",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation="Greenhouse returned unexpected non-dictionary payload.",
                verified_at=now,
            )

        remote_id = str(data.get("id", "")).strip()
        if remote_id != requisition_id:
            return RequisitionVerificationResult(
                status="IDENTITY_MISMATCH",
                ats_provider="greenhouse",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation=f"Requisition ID mismatch: expected '{requisition_id}', got '{remote_id}'.",
                verified_at=now,
            )

        c_hash = compute_content_hash(data)
        remote_title = data.get("title", "")
        return RequisitionVerificationResult(
            status="ACTIVE",
            ats_provider="greenhouse",
            board_token=board_token,
            requisition_id=requisition_id,
            observed_url=url,
            http_status=200,
            content_hash=c_hash,
            explanation=f"Requisition verified active on Greenhouse (title: '{remote_title}').",
            verified_at=now,
        )

    def _verify_lever(
        self, board_token: str, requisition_id: str, expected_title: str | None, now: str
    ) -> RequisitionVerificationResult:
        url = f"https://api.lever.co/v0/postings/{board_token}/{requisition_id}?mode=json"
        try:
            data = self._http.get_json(
                url,
                allowed_hosts=LEVER_ALLOWED_HOSTS,
                allow_dns_resolution=self._allow_dns,
            )
        except DiscoveryRateLimitError as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=429,
                explanation=f"Lever rate limit encountered (HTTP 429). Cannot determine expiration: {exc}",
                verified_at=now,
            )
        except DiscoveryHTTPError as exc:
            if exc.status_code == 404:
                return RequisitionVerificationResult(
                    status="EXPIRED",
                    ats_provider="lever",
                    board_token=board_token,
                    requisition_id=requisition_id,
                    observed_url=url,
                    http_status=404,
                    explanation="Requisition returned HTTP 404 Not Found on Lever. Vacancy is closed or unlisted.",
                    verified_at=now,
                )
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=exc.status_code,
                explanation=f"Lever returned HTTP {exc.status_code}: {exc.response_body or ''}",
                verified_at=now,
            )
        except (DiscoveryTimeoutError, DiscoveryNetworkError) as exc:
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Network or timeout error contacting Lever endpoint: {exc}",
                verified_at=now,
            )
        except Exception as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Unexpected error querying Lever: {exc}",
                verified_at=now,
            )

        if not isinstance(data, dict):
            return RequisitionVerificationResult(
                status="IDENTITY_MISMATCH",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation="Lever returned unexpected non-dictionary payload.",
                verified_at=now,
            )

        remote_id = str(data.get("id", "")).strip()
        if remote_id != requisition_id:
            return RequisitionVerificationResult(
                status="IDENTITY_MISMATCH",
                ats_provider="lever",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation=f"Requisition ID mismatch: expected '{requisition_id}', got '{remote_id}'.",
                verified_at=now,
            )

        c_hash = compute_content_hash(data)
        remote_title = data.get("text", "")
        return RequisitionVerificationResult(
            status="ACTIVE",
            ats_provider="lever",
            board_token=board_token,
            requisition_id=requisition_id,
            observed_url=url,
            http_status=200,
            content_hash=c_hash,
            explanation=f"Requisition verified active on Lever (title: '{remote_title}').",
            verified_at=now,
        )

    def _verify_ashby(
        self, board_token: str, requisition_id: str, expected_title: str | None, now: str
    ) -> RequisitionVerificationResult:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{board_token}?includeCompensation=true"
        try:
            payload = self._http.get_json(
                url,
                allowed_hosts=ASHBY_ALLOWED_HOSTS,
                allow_dns_resolution=self._allow_dns,
            )
        except DiscoveryRateLimitError as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=429,
                explanation=f"Ashby rate limit encountered (HTTP 429). Cannot determine expiration: {exc}",
                verified_at=now,
            )
        except DiscoveryHTTPError as exc:
            if exc.status_code == 404:
                return RequisitionVerificationResult(
                    status="EXPIRED",
                    ats_provider="ashby",
                    board_token=board_token,
                    requisition_id=requisition_id,
                    observed_url=url,
                    http_status=404,
                    explanation="Ashby board returned HTTP 404 Not Found. Organization board is inactive or moved.",
                    verified_at=now,
                )
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=exc.status_code,
                explanation=f"Ashby returned HTTP {exc.status_code}: {exc.response_body or ''}",
                verified_at=now,
            )
        except (DiscoveryTimeoutError, DiscoveryNetworkError) as exc:
            return RequisitionVerificationResult(
                status="UNREACHABLE",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Network or timeout error contacting Ashby endpoint: {exc}",
                verified_at=now,
            )
        except Exception as exc:
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                explanation=f"Unexpected error querying Ashby: {exc}",
                verified_at=now,
            )

        jobs_list = payload.get("jobs") if isinstance(payload, dict) else payload
        if not isinstance(jobs_list, list):
            return RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation="Ashby returned unexpected payload structure without job list.",
                verified_at=now,
            )

        # Search for exact requisition ID
        matched_job = None
        for item in jobs_list:
            if isinstance(item, dict) and str(item.get("id", "")).strip() == requisition_id:
                matched_job = item
                break

        if matched_job is None:
            return RequisitionVerificationResult(
                status="EXPIRED",
                ats_provider="ashby",
                board_token=board_token,
                requisition_id=requisition_id,
                observed_url=url,
                http_status=200,
                explanation="Requisition ID not found in Ashby active jobs list. Vacancy is closed or filled.",
                verified_at=now,
            )

        c_hash = compute_content_hash(matched_job)
        remote_title = matched_job.get("title", "")
        return RequisitionVerificationResult(
            status="ACTIVE",
            ats_provider="ashby",
            board_token=board_token,
            requisition_id=requisition_id,
            observed_url=url,
            http_status=200,
            content_hash=c_hash,
            explanation=f"Requisition verified active on Ashby (title: '{remote_title}').",
            verified_at=now,
        )
