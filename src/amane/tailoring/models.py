"""Typed domain models for CV tailoring, claim-level provenance, and audit diffs (Milestone 5B.1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


VALID_VERDICTS: set[str] = {
    "SUPPORTED",
    "REPHRASED",
    "NEEDS_REVIEW",
    "REJECTED",
}

VALID_DIFF_TYPES: set[str] = {
    "UNCHANGED",
    "REPHRASED",
    "REORDERED",
    "OMITTED",
    "MODIFIED",
}

VALID_GENERATION_STATUSES: set[str] = {
    "SUCCESS",
    "NO_GENERATION",
}

VALID_ERROR_CATEGORIES: set[str] = {
    "CONNECTION_ERROR",
    "TIMEOUT_ERROR",
    "RESPONSE_ERROR",
    "MALFORMED_OUTPUT",
    "GENERATION_ERROR",
}


class TailoringGenerationError(Exception):
    """Raised when Ollama LLM generation fails and cannot produce a tailored profile."""

    def __init__(self, message: str, error_category: str = "GENERATION_ERROR") -> None:
        super().__init__(message)
        self.error_category = error_category


@dataclass
class ClaimProvenance:
    """Granular audit provenance tracking for an individual tailored claim or bullet point."""

    claim_id: str
    section: str
    item_index: int
    tailored_text: str
    source_text: str | None = None
    source_field: str | None = None
    verdict: str = "SUPPORTED"  # SUPPORTED, REPHRASED, NEEDS_REVIEW, REJECTED
    rationale: str = ""
    rule_triggered: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaimProvenance:
        return cls(
            claim_id=data.get("claim_id", ""),
            section=data.get("section", ""),
            item_index=int(data.get("item_index", 0)),
            tailored_text=data.get("tailored_text", ""),
            source_text=data.get("source_text"),
            source_field=data.get("source_field"),
            verdict=data.get("verdict", "SUPPORTED"),
            rationale=data.get("rationale", ""),
            rule_triggered=data.get("rule_triggered"),
        )


@dataclass
class FieldDiff:
    """Represents a comparative difference between a master profile field and its tailored version."""

    field_name: str
    diff_type: str  # UNCHANGED, REPHRASED, REORDERED, OMITTED, MODIFIED
    original_value: Any
    tailored_value: Any
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldDiff:
        return cls(
            field_name=data.get("field_name", ""),
            diff_type=data.get("diff_type", "UNCHANGED"),
            original_value=data.get("original_value"),
            tailored_value=data.get("tailored_value"),
            explanation=data.get("explanation", ""),
        )


@dataclass
class TailoredProfile:
    """Structured tailored candidate profile grounded in master CV facts.

    In accordance with Milestone 5B.1:
    - Usable draft sections (skills, summary, work_experience, internships, projects,
      education, certifications, achievements) strictly contain ONLY SUPPORTED and REPHRASED claims.
    - NEEDS_REVIEW claims are quarantined into the separate `pending_review` collection.
    - REJECTED claims are purged completely.
    """

    cv_id: str
    name: str = ""
    email: str = ""
    phone: str = ""
    summary: str | None = None
    skills: list[str] = field(default_factory=list)
    work_experience: list[dict[str, Any]] = field(default_factory=list)
    internships: list[dict[str, Any]] = field(default_factory=list)
    projects: list[dict[str, Any]] = field(default_factory=list)
    education: list[dict[str, Any]] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    pending_review: list[ClaimProvenance] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cv_id": self.cv_id,
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "summary": self.summary,
            "skills": list(self.skills),
            "work_experience": self.work_experience,
            "internships": self.internships,
            "projects": self.projects,
            "education": self.education,
            "certifications": list(self.certifications),
            "achievements": list(self.achievements),
            "pending_review": [p.to_dict() if hasattr(p, "to_dict") else p for p in self.pending_review],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TailoredProfile:
        pending_raw = data.get("pending_review", [])
        pending = [
            ClaimProvenance.from_dict(p) if isinstance(p, dict) else p
            for p in pending_raw
        ]
        return cls(
            cv_id=data.get("cv_id", ""),
            name=data.get("name", ""),
            email=data.get("email", ""),
            phone=data.get("phone", ""),
            summary=data.get("summary"),
            skills=list(data.get("skills", [])),
            work_experience=list(data.get("work_experience", [])),
            internships=list(data.get("internships", [])),
            projects=list(data.get("projects", [])),
            education=list(data.get("education", [])),
            certifications=list(data.get("certifications", [])),
            achievements=list(data.get("achievements", [])),
            pending_review=pending,
        )


@dataclass
class TailoringResult:
    """Complete result of an evidence-grounded CV tailoring run or generation failure (Milestone 5B.1)."""

    job_id: str
    job_content_hash: str
    master_cv_id: str
    master_cv_version: int
    tailored_profile: TailoredProfile | None = None
    claims: list[ClaimProvenance] = field(default_factory=list)
    diffs: list[FieldDiff] = field(default_factory=list)
    model_used: str = "qwen2.5:3b"
    created_at: str = field(default_factory=get_utc_now_iso)
    generation_summary: str = ""
    generation_status: str = "SUCCESS"  # "SUCCESS", "NO_GENERATION"
    error_category: str | None = None   # "CONNECTION_ERROR", "TIMEOUT_ERROR", "RESPONSE_ERROR", "MALFORMED_OUTPUT", "GENERATION_ERROR"
    tailored_cv_id: str | None = None

    @property
    def is_success(self) -> bool:
        return self.generation_status == "SUCCESS" and self.tailored_profile is not None

    @property
    def supported_claims(self) -> list[ClaimProvenance]:
        return [c for c in self.claims if c.verdict == "SUPPORTED"]

    @property
    def rephrased_claims(self) -> list[ClaimProvenance]:
        return [c for c in self.claims if c.verdict == "REPHRASED"]

    @property
    def pending_review_claims(self) -> list[ClaimProvenance]:
        return [c for c in self.claims if c.verdict == "NEEDS_REVIEW"]

    @property
    def review_required_claims(self) -> list[ClaimProvenance]:
        return self.pending_review_claims

    @property
    def rejected_claims(self) -> list[ClaimProvenance]:
        return [c for c in self.claims if c.verdict == "REJECTED"]

    @property
    def is_grounded(self) -> bool:
        """True if generation succeeded, there are zero rejected claims, and zero pending review claims."""
        return self.is_success and len(self.rejected_claims) == 0 and len(self.pending_review_claims) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_content_hash": self.job_content_hash,
            "master_cv_id": self.master_cv_id,
            "master_cv_version": self.master_cv_version,
            "tailored_profile": self.tailored_profile.to_dict() if self.tailored_profile else None,
            "claims": [c.to_dict() for c in self.claims],
            "diffs": [d.to_dict() for d in self.diffs],
            "model_used": self.model_used,
            "created_at": self.created_at,
            "generation_summary": self.generation_summary,
            "generation_status": self.generation_status,
            "error_category": self.error_category,
            "tailored_cv_id": self.tailored_cv_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TailoringResult:
        prof_data = data.get("tailored_profile")
        prof = TailoredProfile.from_dict(prof_data) if prof_data else None
        return cls(
            job_id=data.get("job_id", ""),
            job_content_hash=data.get("job_content_hash", ""),
            master_cv_id=data.get("master_cv_id", ""),
            master_cv_version=int(data.get("master_cv_version", 1)),
            tailored_profile=prof,
            claims=[ClaimProvenance.from_dict(c) for c in data.get("claims", [])],
            diffs=[FieldDiff.from_dict(d) for d in data.get("diffs", [])],
            model_used=data.get("model_used", "qwen2.5:3b"),
            created_at=data.get("created_at", get_utc_now_iso()),
            generation_summary=data.get("generation_summary", ""),
            generation_status=data.get("generation_status", "SUCCESS"),
            error_category=data.get("error_category"),
            tailored_cv_id=data.get("tailored_cv_id"),
        )
