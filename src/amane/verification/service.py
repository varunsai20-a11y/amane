"""Verification coordination service evaluating employers, requisitions, and fee audits."""

from __future__ import annotations

import json
import re
from typing import Any
import urllib.parse

from amane.discovery.network import SafeHttpClient
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.verification.employer_verifier import EmployerVerifier
from amane.verification.fee_audit import FeeAuditor
from amane.verification.models import (
    EmployerVerificationResult,
    FeeAuditResult,
    JobVerificationResult,
    RequisitionVerificationResult,
    get_utc_now_iso,
)
from amane.verification.requisition_verifier import RequisitionVerifier


def extract_board_token_from_url(url: str | None, ats_provider: str | None) -> str | None:
    """Extract public ATS board token or company slug from standard ATS URLs."""
    if not url or not isinstance(url, str):
        return None
    parsed = urllib.parse.urlparse(url)
    path_parts = [p for p in parsed.path.split("/") if p]
    prov = (ats_provider or "").lower().strip()

    if prov == "greenhouse" or "greenhouse.io" in parsed.netloc:
        # e.g. boards.greenhouse.io/{board_token}/jobs/... or /v1/boards/{board_token}/jobs/...
        if "boards" in path_parts:
            idx = path_parts.index("boards")
            if idx + 1 < len(path_parts):
                return path_parts[idx + 1]
        elif path_parts:
            return path_parts[0]
    elif prov == "lever" or "lever.co" in parsed.netloc:
        # e.g. jobs.lever.co/{company}/... or /v0/postings/{company}/...
        if "postings" in path_parts:
            idx = path_parts.index("postings")
            if idx + 1 < len(path_parts):
                return path_parts[idx + 1]
        elif path_parts:
            return path_parts[0]
    elif prov == "ashby" or "ashbyhq.com" in parsed.netloc:
        # e.g. jobs.ashbyhq.com/{org}/... or /posting-api/job-board/{org}
        if "job-board" in path_parts:
            idx = path_parts.index("job-board")
            if idx + 1 < len(path_parts):
                return path_parts[idx + 1]
        elif path_parts:
            return path_parts[0]

    return None


class VerificationService:
    """Coordinates deterministic, evidence-based employer and job posting verification."""

    def __init__(
        self,
        repository: CareerRepository,
        http_client: SafeHttpClient | None = None,
        requisition_verifier: RequisitionVerifier | None = None,
        fee_auditor: FeeAuditor | None = None,
        employer_verifier: EmployerVerifier | None = None,
    ) -> None:
        self._repo = repository
        client = http_client or SafeHttpClient()
        self._req_verifier = requisition_verifier or RequisitionVerifier(http_client=client)
        self._fee_auditor = fee_auditor or FeeAuditor()
        self._emp_verifier = employer_verifier or EmployerVerifier(http_client=client)

    def verify_job(
        self,
        job_id: str,
        board_token: str | None = None,
    ) -> JobVerificationResult:
        """Execute comprehensive multi-signal verification for a specific job posting.

        Rules:
        - Never infers verification solely from HTTP 200, TLS certificate, or ATS reputation.
        - Fee indicators automatically downgrade to SUSPICIOUS.
        - Incomplete/truncated description results in UNKNOWN fee audit; cannot contribute to VERIFIED.
        - Expired ATS requisition sets status to EXPIRED.
        - Active requisition + verified employer + clean fee audit -> VERIFIED.
        - Active requisition + unverified/partially verified employer -> PARTIALLY_VERIFIED.
        - Requisition unreachable or rate limited retains prior verified status as STALE, or UNKNOWN.
        - Re-verification records new audit records without overwriting historical evidence.
        """
        job = self._repo.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        now = get_utc_now_iso()
        failure_reasons: list[str] = []
        unverified_checks: list[str] = []
        evidence_urls: list[str] = []
        evidence_data: dict[str, Any] = {}

        # 1. Deterministic Fee Audit
        fee_audit = self._fee_auditor.audit(job.description, title=job.title)
        evidence_data["fee_audit"] = {
            "status": fee_audit.status,
            "risk_level": fee_audit.risk_level,
            "flagged_count": len(fee_audit.flagged_phrases),
            "flagged_phrases": fee_audit.flagged_phrases,
        }

        # 2. Determine ATS Board Identifier
        ats_token = board_token or extract_board_token_from_url(job.canonical_url or job.source_url, job.ats_provider)
        if not ats_token:
            # Check observations for board token
            obs = self._repo.list_observations(job_id=job.id, limit=5)
            for o in obs:
                extracted = extract_board_token_from_url(o.source_url, o.source_provider)
                if extracted:
                    ats_token = extracted
                    break

        # 3. Live Requisition Verification
        if job.ats_provider in ("greenhouse", "lever", "ashby") and ats_token and job.external_job_id:
            req_result = self._req_verifier.verify_requisition(
                ats_provider=job.ats_provider,
                board_token=ats_token,
                requisition_id=job.external_job_id,
                expected_title=job.title,
            )
        else:
            unverified_checks.append("Live ATS requisition verification skipped: missing ATS provider, board token, or requisition ID.")
            req_result = RequisitionVerificationResult(
                status="UNKNOWN",
                ats_provider=job.ats_provider,
                board_token=ats_token or "unknown",
                requisition_id=job.external_job_id or "unknown",
                observed_url=job.canonical_url or job.source_url,
                explanation="Incomplete ATS credentials to perform live requisition check.",
                verified_at=now,
            )

        if req_result.observed_url:
            evidence_urls.append(req_result.observed_url)
        evidence_data["requisition_verification"] = {
            "status": req_result.status,
            "http_status": req_result.http_status,
            "content_hash": req_result.content_hash,
            "explanation": req_result.explanation,
        }

        # 4. Employer Identity & Relationship Verification
        emp_result: EmployerVerificationResult | None = None
        if job.employer_id:
            emp = self._repo.get_employer(job.employer_id)
            if emp:
                emp_result = self._emp_verifier.verify_employer(
                    employer_name=emp.name,
                    domain=emp.domain,
                    career_url=emp.career_url,
                    claimed_ats_provider=job.ats_provider,
                    claimed_board_token=ats_token,
                )
                evidence_urls.extend(emp_result.evidence_urls)
                evidence_data["employer_verification"] = {
                    "status": emp_result.status,
                    "domain": emp_result.domain,
                    "positive_findings": emp_result.positive_findings,
                    "negative_findings": emp_result.negative_findings,
                }
                # Update employer verification status in database
                self._repo.update_employer_verification(
                    employer_id=emp.id,
                    status=emp_result.status,
                    evidence=json.dumps(emp_result.evidence_data),
                )
        else:
            unverified_checks.append("Employer relationship verification skipped: posting not linked to an employer record.")

        # 5. Deterministic Synthesis of Posting Verification Status
        if fee_audit.status == "INDICATORS_FOUND":
            final_status = "SUSPICIOUS"
            failure_reasons.append("Recruitment fee or deposit red flags detected in job description.")
            explanation = "Posting flagged as SUSPICIOUS due to recruitment fee or security deposit demands."
        elif req_result.status == "EXPIRED":
            final_status = "EXPIRED"
            failure_reasons.append("Vacancy is closed or unlisted on official ATS endpoint.")
            explanation = "Posting is EXPIRED: official ATS endpoint returned 404 or requisition was not found."
        elif req_result.status == "IDENTITY_MISMATCH":
            final_status = "SUSPICIOUS"
            failure_reasons.append("Requisition identity mismatch between posting and live ATS record.")
            explanation = "Posting flagged as SUSPICIOUS: ATS returned an identity or ID mismatch."
        elif req_result.status == "ACTIVE":
            if fee_audit.status != "NO_INDICATORS_FOUND":
                # Incomplete or truncated description: fee evidence unknown -> cannot be VERIFIED
                final_status = "PARTIALLY_VERIFIED"
                unverified_checks.append(
                    f"Fee audit inconclusive ({fee_audit.status}): description cannot verify absence of recruitment fees."
                )
                explanation = (
                    "Posting is PARTIALLY_VERIFIED: active on official ATS, "
                    "but fee audit is inconclusive due to incomplete or unverified description."
                )
            elif emp_result and emp_result.status == "VERIFIED":
                final_status = "VERIFIED"
                explanation = "Posting is fully VERIFIED: active on official ATS, corporate employer relationship corroborated, and fee audit clean."
            elif emp_result and emp_result.status == "SUSPICIOUS":
                final_status = "SUSPICIOUS"
                failure_reasons.append(f"Linked employer '{emp_result.domain}' failed verification: {emp_result.explanation}")
                explanation = "Posting is SUSPICIOUS due to fraudulent or suspicious employer domain indicators."
            else:
                final_status = "PARTIALLY_VERIFIED"
                if emp_result and "CONSUMER_EMAIL_DOMAIN" in emp_result.evidence_data.get("warning_signals", []):
                    unverified_checks.append(
                        f"Employer contact uses a consumer email domain ({emp_result.domain}); warning signal noted."
                    )
                explanation = (
                    "Posting is PARTIALLY_VERIFIED: requisition is confirmed active on ATS, "
                    "but official employer domain cross-links require further corroboration."
                )
        elif req_result.status == "NOT_FOUND":
            final_status = "UNVERIFIED"
            failure_reasons.append("Requisition not found on ATS board.")
            explanation = "Posting is UNVERIFIED: ATS board did not contain this vacancy."
        elif req_result.status in ("UNREACHABLE", "UNKNOWN"):
            # If previously verified or partially verified, retain status as STALE
            prior_ver = self._repo.get_latest_verification(job.id)
            if prior_ver and prior_ver.verification_status in ("VERIFIED", "PARTIALLY_VERIFIED"):
                final_status = prior_ver.verification_status
                evidence_data["retained_stale_status"] = True
                evidence_data["prior_verified_at"] = prior_ver.verified_at
                unverified_checks.append(
                    f"Requisition unreachable during check ({req_result.status}: {req_result.explanation}); "
                    f"retaining last known status [{final_status}] as STALE (originally verified at {prior_ver.verified_at})."
                )
                explanation = (
                    f"Posting retains prior [{final_status}] status as STALE: ATS requisition was unreachable "
                    f"during latest check ({req_result.explanation}) and could not be reconfirmed."
                )
            else:
                final_status = "UNKNOWN"
                explanation = f"Verification inconclusive ({req_result.explanation})."
        else:
            final_status = "UNKNOWN"
            explanation = f"Verification inconclusive ({req_result.explanation})."

        # 6. Persist Verification Record in Career Repository
        self._repo.record_verification(
            job_id=job.id,
            verification_status=final_status,
            requisition_active_status=req_result.status,
            fee_audit_status=fee_audit.status,
            evidence_urls=evidence_urls,
            evidence_data=evidence_data,
            failure_reasons=failure_reasons if failure_reasons else None,
        )

        return JobVerificationResult(
            job_id=job.id,
            verification_status=final_status,
            requisition_status=req_result.status,
            fee_audit_status=fee_audit.status,
            employer_verification=emp_result,
            requisition_verification=req_result,
            fee_audit=fee_audit,
            evidence_urls=evidence_urls,
            evidence_data=evidence_data,
            failure_reasons=failure_reasons,
            explanation=explanation,
            unverified_checks=unverified_checks,
            verified_at=now,
        )
