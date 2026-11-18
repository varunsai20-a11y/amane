"""Domain models for deterministic employer and job posting verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class EmployerVerificationResult:
    """Structured evidence and outcome of employer identity verification."""

    status: str  # UNKNOWN, VERIFIED, PARTIALLY_VERIFIED, UNVERIFIED, SUSPICIOUS
    domain: str | None
    career_url: str | None
    evidence_urls: list[str] = field(default_factory=list)
    evidence_data: dict[str, Any] = field(default_factory=dict)
    positive_findings: list[str] = field(default_factory=list)
    negative_findings: list[str] = field(default_factory=list)
    unperformed_checks: list[str] = field(default_factory=list)
    explanation: str = ""
    verified_at: str = field(default_factory=get_utc_now_iso)


@dataclass(frozen=True)
class RequisitionVerificationResult:
    """Outcome of live ATS requisition verification."""

    status: str  # ACTIVE, EXPIRED, UNKNOWN, UNREACHABLE, IDENTITY_MISMATCH
    ats_provider: str
    board_token: str
    requisition_id: str
    observed_url: str
    http_status: int | None = None
    content_hash: str | None = None
    explanation: str = ""
    verified_at: str = field(default_factory=get_utc_now_iso)


@dataclass(frozen=True)
class FeeAuditResult:
    """Outcome of deterministic recruitment fee and deposit audit."""

    status: str  # NO_INDICATORS_FOUND, INDICATORS_FOUND, UNKNOWN, NOT_INSPECTED
    flagged_phrases: list[dict[str, str]] = field(default_factory=list)
    risk_level: str = "NONE"  # NONE, LOW, MEDIUM, HIGH
    explanation: str = ""
    audited_at: str = field(default_factory=get_utc_now_iso)


@dataclass(frozen=True)
class JobVerificationResult:
    """Comprehensive multi-signal verification evaluation for a job posting."""

    job_id: str
    verification_status: str  # UNKNOWN, VERIFIED, PARTIALLY_VERIFIED, EXPIRED, UNVERIFIED, SUSPICIOUS
    requisition_status: str  # ACTIVE, EXPIRED, UNKNOWN, UNREACHABLE, IDENTITY_MISMATCH
    fee_audit_status: str  # NO_INDICATORS_FOUND, INDICATORS_FOUND, UNKNOWN, NOT_INSPECTED
    employer_verification: EmployerVerificationResult | None
    requisition_verification: RequisitionVerificationResult
    fee_audit: FeeAuditResult
    evidence_urls: list[str] = field(default_factory=list)
    evidence_data: dict[str, Any] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)
    explanation: str = ""
    unverified_checks: list[str] = field(default_factory=list)
    verified_at: str = field(default_factory=get_utc_now_iso)
