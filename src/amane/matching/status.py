"""Canonical Job Status Model and Evidence Precedence Engine (Checkpoint 2B.8.4).

Supported Canonical Values:
- ACTIVE: Verified active opportunity, eligible for actionable recommendation.
- EXPIRED: Past closing date or confirmed expired/inactive requisition; excluded from actionable.
- CLOSED: Position filled, cancelled, or not found on source ATS; excluded from actionable.
- PAUSED: Requisition paused/on-hold; excluded until confirmed active again.
- UNKNOWN: Status cannot be verified with reliable evidence; not actionable.

Status Precedence:
1. An explicitly expired or closed source posting must not be considered active.
2. A verified active source posting may be marked ACTIVE.
3. A stale database status must not override newer reliable source evidence.
4. If current status cannot be established, use UNKNOWN.
5. Never convert missing status information into ACTIVE.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class CanonicalJobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    CLOSED = "CLOSED"
    PAUSED = "PAUSED"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_str(cls, val: str | None) -> CanonicalJobStatus:
        if not val:
            return cls.UNKNOWN
        cleaned = str(val).strip().upper()
        if cleaned in cls.__members__:
            return cls[cleaned]
        if cleaned in ("INACTIVE", "REMOVED", "CANCELLED"):
            return cls.CLOSED
        if cleaned in ("ON_HOLD", "HOLD"):
            return cls.PAUSED
        return cls.UNKNOWN


def resolve_canonical_job_status(
    job: Any,
    verification: Any | None = None,
    source_observation: Any | None = None,
) -> CanonicalJobStatus:
    """Resolve single authoritative canonical status following evidence precedence."""
    # 1. Explicit source verification evidence has highest precedence
    if verification is not None:
        v_stat = (getattr(verification, "verification_status", "") or "").upper().strip()
        r_stat = (
            getattr(verification, "requisition_active_status", None)
            or getattr(verification, "requisition_status", "")
            or ""
        ).upper().strip()

        # Rule 1: Explicitly expired or closed source posting must not be considered active
        if v_stat == "EXPIRED" or r_stat in ("EXPIRED", "INACTIVE"):
            return CanonicalJobStatus.EXPIRED

        if v_stat in ("CLOSED", "SUSPICIOUS") or r_stat in ("CLOSED", "NOT_FOUND", "IDENTITY_MISMATCH"):
            return CanonicalJobStatus.CLOSED

        if v_stat == "PAUSED" or r_stat == "PAUSED":
            return CanonicalJobStatus.PAUSED

        # Rule 2: A verified active source posting may be marked ACTIVE
        if r_stat == "ACTIVE" and v_stat in ("VERIFIED", "PARTIALLY_VERIFIED", ""):
            return CanonicalJobStatus.ACTIVE

        if v_stat == "VERIFIED":
            return CanonicalJobStatus.ACTIVE

        # If verification is UNVERIFIED or UNKNOWN with unreachable/unknown requisition
        if v_stat in ("UNVERIFIED", "UNKNOWN") or r_stat in ("UNKNOWN", "UNREACHABLE", ""):
            if getattr(job, "is_active", True) is False:
                return CanonicalJobStatus.CLOSED
            return CanonicalJobStatus.UNKNOWN

    # 2. Source observation evidence (e.g. crawler results)
    if source_observation is not None:
        outcome = (getattr(source_observation, "observation_outcome", "") or "").upper().strip()
        if outcome in ("REJECTED", "EXPIRED", "CLOSED"):
            return CanonicalJobStatus.EXPIRED if outcome == "EXPIRED" else CanonicalJobStatus.CLOSED

    # 3. Check description for explicit closure phrases
    desc = (getattr(job, "description", "") or "").lower()
    if any(p in desc for p in (
        "no longer accepting applications",
        "job has expired",
        "position has been closed",
        "posting is expired",
        "job is closed",
    )):
        return CanonicalJobStatus.EXPIRED

    # 4. Check if the job object itself carries an explicit canonical_status attribute
    explicit_status = getattr(job, "canonical_status", None)
    if explicit_status:
        canon = CanonicalJobStatus.from_str(explicit_status)
        if canon != CanonicalJobStatus.UNKNOWN:
            return canon

    # 5. Database is_active field
    is_active = getattr(job, "is_active", None)
    if is_active is False:
        return CanonicalJobStatus.CLOSED
    if is_active is True:
        return CanonicalJobStatus.ACTIVE

    return CanonicalJobStatus.UNKNOWN
