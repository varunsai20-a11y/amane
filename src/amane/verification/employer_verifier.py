"""Deterministic employer identity and Employer-to-ATS relationship verifier."""

from __future__ import annotations

import re
from typing import Any
import urllib.parse

from amane.discovery.base import (
    DiscoveryError,
    DiscoveryHTTPError,
    DiscoveryNetworkError,
    DiscoverySecurityError,
    DiscoveryTimeoutError,
)
from amane.discovery.network import SafeHttpClient
from amane.verification.models import EmployerVerificationResult, get_utc_now_iso

COMMON_FREE_EMAIL_DOMAINS: set[str] = {
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "icloud.com",
    "protonmail.com",
    "zoho.com",
    "rediffmail.com",
}

VALID_DOMAIN_RE: re.Pattern[str] = re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$"
)


class EmployerVerifier:
    """Verifies employer domain legitimacy, careers page availability, and employer-to-ATS relationships."""

    def __init__(
        self,
        http_client: SafeHttpClient | None = None,
        allow_dns_resolution: bool = True,
    ) -> None:
        self._http = http_client or SafeHttpClient()
        self._allow_dns = allow_dns_resolution

    def verify_employer(
        self,
        employer_name: str,
        domain: str | None = None,
        career_url: str | None = None,
        claimed_ats_provider: str | None = None,
        claimed_board_token: str | None = None,
    ) -> EmployerVerificationResult:
        """Evaluate employer domain, website reachability, and official ATS board cross-links."""
        now = get_utc_now_iso()
        positive_findings: list[str] = []
        negative_findings: list[str] = []
        unperformed_checks: list[str] = []
        evidence_urls: list[str] = []
        evidence_data: dict[str, Any] = {}

        clean_name = employer_name.strip() if employer_name else "Unknown Employer"
        clean_domain = domain.strip().lower() if domain else None
        clean_career = career_url.strip() if career_url else None

        # 1. Evaluate Domain Existence & Structure
        if not clean_domain:
            unperformed_checks.append("Official domain verification skipped: no domain provided.")
            return EmployerVerificationResult(
                status="UNKNOWN",
                domain=None,
                career_url=clean_career,
                positive_findings=[],
                negative_findings=["No corporate domain provided for employer."],
                unperformed_checks=unperformed_checks,
                explanation=f"Employer '{clean_name}' has no registered official domain.",
                verified_at=now,
            )

        if not VALID_DOMAIN_RE.match(clean_domain):
            negative_findings.append(f"Domain '{clean_domain}' fails standard FQDN format.")
            return EmployerVerificationResult(
                status="SUSPICIOUS",
                domain=clean_domain,
                career_url=clean_career,
                negative_findings=negative_findings,
                unperformed_checks=unperformed_checks,
                explanation=f"Malformed or suspicious corporate domain format: '{clean_domain}'.",
                verified_at=now,
            )

        # 2. Risk Evaluation: Free-email Domain Warning
        if clean_domain in COMMON_FREE_EMAIL_DOMAINS:
            warning_msg = (
                f"Domain '{clean_domain}' is a generic consumer email service, not an official corporate domain. "
                "Contact address requires independent verification; does not prove fraud on its own."
            )
            negative_findings.append(warning_msg)
            evidence_data["warning_signals"] = ["CONSUMER_EMAIL_DOMAIN"]
            evidence_data["free_email_domain"] = True
            # Consumer email is a warning signal, returning UNVERIFIED rather than branding as fraudulent SUSPICIOUS
            return EmployerVerificationResult(
                status="UNVERIFIED",
                domain=clean_domain,
                career_url=clean_career,
                positive_findings=[],
                negative_findings=negative_findings,
                unperformed_checks=unperformed_checks,
                evidence_data=evidence_data,
                explanation=(
                    f"Employer '{clean_name}' uses consumer email provider '{clean_domain}'. "
                    "Corporate identity cannot be established from a public consumer email domain alone."
                ),
                verified_at=now,
            )

        positive_findings.append(f"Valid corporate domain format: '{clean_domain}'.")

        # 3. Check Website / Career URL Availability & ATS Cross-link
        target_check_url = clean_career or f"https://{clean_domain}"
        evidence_urls.append(target_check_url)

        corroborated_ats_link = False
        site_reachable = False

        try:
            # Safe HTTP fetch with SSRF & DNS pinning
            html_content_bytes = self._http.get_raw(
                target_check_url,
                allow_dns_resolution=self._allow_dns,
            )
            site_reachable = True
            positive_findings.append(f"Official website/career endpoint is reachable at {target_check_url}.")
            evidence_data["http_reachable"] = True

            # Inspect page text for corroborating links to the claimed ATS board
            if claimed_ats_provider and claimed_board_token:
                html_text = html_content_bytes.decode("utf-8", errors="replace").lower()
                token_lower = claimed_board_token.lower()
                prov_lower = claimed_ats_provider.lower()

                # Look for links to Greenhouse, Lever, or Ashby board
                patterns = {
                    "greenhouse": [f"boards.greenhouse.io/{token_lower}", f"boards-api.greenhouse.io/v1/boards/{token_lower}"],
                    "lever": [f"jobs.lever.co/{token_lower}", f"api.lever.co/v0/postings/{token_lower}"],
                    "ashby": [f"jobs.ashbyhq.com/{token_lower}", f"api.ashbyhq.com/posting-api/job-board/{token_lower}"],
                }

                target_patterns = patterns.get(prov_lower, [token_lower])
                if any(p in html_text for p in target_patterns):
                    corroborated_ats_link = True
                    positive_findings.append(
                        f"Official page corroborated link to {prov_lower} board '{claimed_board_token}'."
                    )
                    evidence_data["ats_crosslink_corroborated"] = True
                else:
                    negative_findings.append(
                        f"Official page does not contain corroborating cross-link to claimed {prov_lower} board '{claimed_board_token}'."
                    )
                    evidence_data["ats_crosslink_corroborated"] = False
            else:
                unperformed_checks.append("ATS board relationship verification skipped: no board token claimed.")

        except DiscoverySecurityError as exc:
            negative_findings.append(f"Security validation rejected target URL: {exc}")
            return EmployerVerificationResult(
                status="SUSPICIOUS",
                domain=clean_domain,
                career_url=clean_career,
                positive_findings=positive_findings,
                negative_findings=negative_findings,
                unperformed_checks=unperformed_checks,
                explanation=f"Employer domain access rejected by security policy: {exc}",
                verified_at=now,
            )
        except (DiscoveryHTTPError, DiscoveryNetworkError, DiscoveryTimeoutError) as exc:
            negative_findings.append(f"Official website unreachable: {exc}")
            unperformed_checks.append("Could not inspect website body for ATS board cross-links.")
            evidence_data["http_error"] = str(exc)

        # 4. Synthesize Final Employer Verification State
        if site_reachable and corroborated_ats_link:
            status = "VERIFIED"
            explanation = (
                f"Employer '{clean_name}' verified: corporate domain '{clean_domain}' is active and "
                f"officially corroborates links to {claimed_ats_provider} board '{claimed_board_token}'."
            )
        elif site_reachable and not corroborated_ats_link:
            status = "PARTIALLY_VERIFIED"
            explanation = (
                f"Employer domain '{clean_domain}' is active, but direct corroborating link to "
                f"{claimed_ats_provider or 'ATS'} board was not confirmed automatically on the homepage."
            )
        else:
            status = "UNVERIFIED"
            explanation = (
                f"Employer domain '{clean_domain}' could not be reached or verified. "
                "Unable to establish corporate identity legitimacy."
            )

        return EmployerVerificationResult(
            status=status,
            domain=clean_domain,
            career_url=clean_career,
            evidence_urls=evidence_urls,
            evidence_data=evidence_data,
            positive_findings=positive_findings,
            negative_findings=negative_findings,
            unperformed_checks=unperformed_checks,
            explanation=explanation,
            verified_at=now,
        )
