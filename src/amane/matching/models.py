"""Domain models for explainable job-to-CV matching engine (Milestone 4A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


VALID_REQUIREMENT_CATEGORIES: set[str] = {
    "REQUIRED",
    "PREFERRED",
    "RESPONSIBILITY",
    "ELIGIBILITY",
}

VALID_MATCH_STATUSES: set[str] = {
    "MATCH",
    "PARTIAL_MATCH",
    "MISSING",
    "UNKNOWN",
    "NOT_APPLICABLE",
}

VALID_ELIGIBILITY_VERDICTS: set[str] = {
    "ELIGIBLE",
    "INELIGIBLE",
    "UNCERTAIN",
}

VALID_SENIORITY_LEVELS: set[str] = {
    "INTERNSHIP",
    "ENTRY_LEVEL",
    "MID_LEVEL",
    "SENIOR",
    "LEAD_STAFF",
    "UNKNOWN",
}

VALID_CANDIDATE_SENIORITY: set[str] = {
    "DOCUMENTED_FRESHER",
    "ENTRY_LEVEL_CANDIDATE",
    "EXPERIENCED_CANDIDATE",
    "EXPERIENCE_UNKNOWN",
}

VALID_SENIORITY_VERDICTS: set[str] = {
    "COMPATIBLE",
    "STRETCH",
    "MISMATCH",
    "UNCERTAIN",
}


@dataclass
class SeniorityEvaluation:
    """Evaluation of role seniority and candidate experience compatibility."""

    role_seniority: str
    candidate_seniority: str
    verdict: str  # COMPATIBLE, STRETCH, MISMATCH, UNCERTAIN
    min_years_required: float | None = None
    max_years_required: float | None = None
    candidate_years_experience: float | None = None
    title_seniority: str | None = None
    experience_seniority: str | None = None
    has_conflict: bool = False
    conflict_explanation: str | None = None
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeniorityEvaluation:
        return cls(
            role_seniority=data["role_seniority"],
            candidate_seniority=data["candidate_seniority"],
            verdict=data["verdict"],
            min_years_required=data.get("min_years_required"),
            max_years_required=data.get("max_years_required"),
            candidate_years_experience=data.get("candidate_years_experience"),
            title_seniority=data.get("title_seniority"),
            experience_seniority=data.get("experience_seniority"),
            has_conflict=bool(data.get("has_conflict", False)),
            conflict_explanation=data.get("conflict_explanation"),
            explanation=data.get("explanation", ""),
        )



@dataclass
class ExtractedRequirement:
    """A single requirement or responsibility extracted from a job posting."""

    id: str
    name: str
    category: str  # REQUIRED, PREFERRED, RESPONSIBILITY, ELIGIBILITY
    raw_text: str
    source_snippet: str | None = None
    is_mandatory: bool = True
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExtractedRequirement:
        return cls(
            id=data["id"],
            name=data["name"],
            category=data["category"],
            raw_text=data["raw_text"],
            source_snippet=data.get("source_snippet"),
            is_mandatory=bool(data.get("is_mandatory", True)),
            weight=float(data.get("weight", 1.0)),
        )


@dataclass
class RequirementMatch:
    """The deterministic matching result for a single requirement."""

    requirement: ExtractedRequirement
    status: str  # MATCH, PARTIAL_MATCH, MISSING, UNKNOWN, NOT_APPLICABLE
    candidate_evidence: str | None = None
    evidence_source: str | None = None
    confidence: float = 0.0
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirement": self.requirement.to_dict(),
            "status": self.status,
            "candidate_evidence": self.candidate_evidence,
            "evidence_source": self.evidence_source,
            "confidence": self.confidence,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequirementMatch:
        return cls(
            requirement=ExtractedRequirement.from_dict(data["requirement"]),
            status=data["status"],
            candidate_evidence=data.get("candidate_evidence"),
            evidence_source=data.get("evidence_source"),
            confidence=float(data.get("confidence", 0.0)),
            explanation=data.get("explanation", ""),
        )


@dataclass
class EligibilityEvaluation:
    """Evaluation of hard eligibility criteria (degree, grad year, CGPA, etc.)."""

    verdict: str  # ELIGIBLE, INELIGIBLE, UNCERTAIN
    checks: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EligibilityEvaluation:
        return cls(
            verdict=data.get("verdict", "UNCERTAIN"),
            checks=data.get("checks", []),
            explanation=data.get("explanation", ""),
        )


@dataclass
class MatchScoreBreakdown:
    """Transparent score breakdown for evidence coverage and missing skills (v2.0.0)."""

    overall_score: int | None  # None if insufficient evidence
    required_coverage: float | None  # 0.0 to 1.0
    preferred_coverage: float | None  # 0.0 to 1.0
    eligibility_verdict: str
    evidence_completeness: float
    scoring_version: str = "2.0.0"
    matched_skills: list[str] = field(default_factory=list)
    partial_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    unknown_requirements: list[str] = field(default_factory=list)
    strongest_evidence: list[str] = field(default_factory=list)
    explanation: str = ""
    posting_evidence_sufficiency: float = 1.0  # S(N) sparsity dampener
    candidate_evidence_completeness: float = 1.0  # ratio of evaluated to total criteria
    unique_technical_requirements_count: int = 0
    seniority: SeniorityEvaluation | None = None
    responsibility_alignment: float = 1.0

    @property
    def is_insufficient_evidence(self) -> bool:
        """True if the match score could not be reliably calculated due to sparse evidence."""
        return self.overall_score is None

    @property
    def score_status(self) -> str:
        """Return 'SCORED' or 'INSUFFICIENT_EVIDENCE'."""
        return "SCORED" if self.overall_score is not None else "INSUFFICIENT_EVIDENCE"

    def to_dict(self) -> dict[str, Any]:
        res = asdict(self)
        if self.seniority:
            res["seniority"] = self.seniority.to_dict()
        return res

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatchScoreBreakdown:
        sen_data = data.get("seniority")
        sen = SeniorityEvaluation.from_dict(sen_data) if sen_data and isinstance(sen_data, dict) else None
        return cls(
            overall_score=data.get("overall_score"),
            required_coverage=data.get("required_coverage"),
            preferred_coverage=data.get("preferred_coverage"),
            eligibility_verdict=data.get("eligibility_verdict", "UNCERTAIN"),
            evidence_completeness=float(data.get("evidence_completeness", 0.0)),
            scoring_version=data.get("scoring_version", "2.0.0"),
            matched_skills=data.get("matched_skills", []),
            partial_skills=data.get("partial_skills", []),
            missing_skills=data.get("missing_skills", []),
            unknown_requirements=data.get("unknown_requirements", []),
            strongest_evidence=data.get("strongest_evidence", []),
            explanation=data.get("explanation", ""),
            posting_evidence_sufficiency=float(data.get("posting_evidence_sufficiency", 1.0)),
            candidate_evidence_completeness=float(data.get("candidate_evidence_completeness", 1.0)),
            unique_technical_requirements_count=int(data.get("unique_technical_requirements_count", 0)),
            seniority=sen,
            responsibility_alignment=float(data.get("responsibility_alignment", 1.0)),
        )


@dataclass
class JobMatchResult:
    """Complete result of a deterministic job-to-CV match analysis (v2.0.0)."""

    job_id: str
    cv_id: str
    cv_version_number: int
    job_content_hash: str
    scoring_version: str
    score_breakdown: MatchScoreBreakdown
    requirement_matches: list[RequirementMatch]
    responsibility_matches: list[RequirementMatch]
    eligibility: EligibilityEvaluation
    verification_status: str
    is_stale_verification: bool
    created_at: str
    seniority: SeniorityEvaluation | None = None
    posting_evidence_sufficiency: float = 1.0
    candidate_evidence_completeness: float = 1.0
    responsibility_alignment: float = 1.0

    @property
    def is_insufficient_evidence(self) -> bool:
        """True if the match score could not be reliably calculated due to sparse evidence."""
        return self.score_breakdown.overall_score is None

    @property
    def match_classification(self) -> str:
        """Return 'SCORED' or 'INSUFFICIENT_EVIDENCE'."""
        return "SCORED" if self.score_breakdown.overall_score is not None else "INSUFFICIENT_EVIDENCE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "cv_id": self.cv_id,
            "cv_version_number": self.cv_version_number,
            "job_content_hash": self.job_content_hash,
            "scoring_version": self.scoring_version,
            "score_breakdown": self.score_breakdown.to_dict(),
            "requirement_matches": [m.to_dict() for m in self.requirement_matches],
            "responsibility_matches": [m.to_dict() for m in self.responsibility_matches],
            "eligibility": self.eligibility.to_dict(),
            "verification_status": self.verification_status,
            "is_stale_verification": self.is_stale_verification,
            "created_at": self.created_at,
            "seniority": self.seniority.to_dict() if self.seniority else None,
            "posting_evidence_sufficiency": self.posting_evidence_sufficiency,
            "candidate_evidence_completeness": self.candidate_evidence_completeness,
            "responsibility_alignment": self.responsibility_alignment,
        }
