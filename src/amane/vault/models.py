"""Candidate profile domain models with granular provenance tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, TypeVar

T = TypeVar("T")


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FieldProvenance:
    """Audit provenance attached to every individual extracted profile field."""

    source_cv_id: str
    extraction_source: str = "heuristic_parser"  # 'heuristic_parser', 'user_correction', 'user_verified', 'explicit_input'
    confidence: float = 0.0  # 0.0 (unknown / not detected) to 1.0 (verified / exact)
    user_verified: bool = False
    last_updated: str = field(default_factory=get_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_cv_id": self.source_cv_id,
            "extraction_source": self.extraction_source,
            "confidence": self.confidence,
            "user_verified": self.user_verified,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldProvenance:
        return cls(
            source_cv_id=data.get("source_cv_id", ""),
            extraction_source=data.get("extraction_source", "heuristic_parser"),
            confidence=float(data.get("confidence", 0.0)),
            user_verified=bool(data.get("user_verified", False)),
            last_updated=data.get("last_updated", get_utc_now_iso()),
        )


@dataclass
class ProfileField(Generic[T]):
    """Container holding a value alongside its granular provenance."""

    value: T | None
    provenance: FieldProvenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileField[T]:
        prov_data = data.get("provenance", {})
        prov = FieldProvenance.from_dict(prov_data) if prov_data else FieldProvenance(source_cv_id="")
        return cls(
            value=data.get("value"),
            provenance=prov,
        )


@dataclass
class CandidateProfile:
    """Structured candidate profile extracted from CV documents with full provenance.

    Missing fields remain None or empty list with 0.0 confidence.
    No fields are ever hallucinated or fabricated.
    """

    cv_id: str
    name: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    email: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    phone: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    education: ProfileField[list[dict[str, Any]]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    degree: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    branch: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    graduation_year: ProfileField[int] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    cgpa: ProfileField[float] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    skills: ProfileField[list[str]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    work_experience: ProfileField[list[dict[str, Any]]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    internships: ProfileField[list[dict[str, Any]]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    projects: ProfileField[list[dict[str, Any]]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    certifications: ProfileField[list[str]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    achievements: ProfileField[list[str]] = field(default_factory=lambda: ProfileField([], FieldProvenance("")))
    github_url: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    linkedin_url: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    portfolio_url: ProfileField[str] = field(default_factory=lambda: ProfileField(None, FieldProvenance("")))
    target_job_preferences: ProfileField[dict[str, Any]] = field(default_factory=lambda: ProfileField({}, FieldProvenance("")))

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate profile to dictionary format."""
        return {
            "cv_id": self.cv_id,
            "name": self.name.to_dict(),
            "email": self.email.to_dict(),
            "phone": self.phone.to_dict(),
            "education": self.education.to_dict(),
            "degree": self.degree.to_dict(),
            "branch": self.branch.to_dict(),
            "graduation_year": self.graduation_year.to_dict(),
            "cgpa": self.cgpa.to_dict(),
            "skills": self.skills.to_dict(),
            "work_experience": self.work_experience.to_dict(),
            "internships": self.internships.to_dict(),
            "projects": self.projects.to_dict(),
            "certifications": self.certifications.to_dict(),
            "achievements": self.achievements.to_dict(),
            "github_url": self.github_url.to_dict(),
            "linkedin_url": self.linkedin_url.to_dict(),
            "portfolio_url": self.portfolio_url.to_dict(),
            "target_job_preferences": self.target_job_preferences.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateProfile:
        """Deserialize candidate profile from dictionary format."""
        cv_id = data.get("cv_id", "")
        profile = cls(cv_id=cv_id)

        field_names = [
            "name", "email", "phone", "education", "degree", "branch",
            "graduation_year", "cgpa", "skills", "work_experience",
            "internships", "projects", "certifications", "achievements",
            "github_url", "linkedin_url", "portfolio_url", "target_job_preferences",
        ]
        for name in field_names:
            if name in data and isinstance(data[name], dict):
                setattr(profile, name, ProfileField.from_dict(data[name]))

        return profile

    def update_field(
        self,
        field_name: str,
        value: Any,
        source: str = "user_correction",
        confidence: float = 1.0,
        user_verified: bool = True,
    ) -> None:
        """Update a specific profile field and record new provenance."""
        if not hasattr(self, field_name):
            raise KeyError(f"Unknown profile field: '{field_name}'.")

        current_field: ProfileField[Any] = getattr(self, field_name)
        new_provenance = FieldProvenance(
            source_cv_id=self.cv_id,
            extraction_source=source,
            confidence=confidence,
            user_verified=user_verified,
            last_updated=get_utc_now_iso(),
        )
        setattr(self, field_name, ProfileField(value=value, provenance=new_provenance))

    def mark_verified(self, field_name: str | None = None) -> None:
        """Mark a specific field or all non-empty fields as user-verified."""
        if field_name:
            if not hasattr(self, field_name):
                raise KeyError(f"Unknown profile field: '{field_name}'.")
            f: ProfileField[Any] = getattr(self, field_name)
            f.provenance.user_verified = True
            f.provenance.last_updated = get_utc_now_iso()
        else:
            # Mark all present fields as user verified
            for attr in [
                "name", "email", "phone", "education", "degree", "branch",
                "graduation_year", "cgpa", "skills", "work_experience",
                "internships", "projects", "certifications", "achievements",
                "github_url", "linkedin_url", "portfolio_url", "target_job_preferences",
            ]:
                f = getattr(self, attr)
                if f.value is not None and f.value != [] and f.value != {}:
                    f.provenance.user_verified = True
                    f.provenance.last_updated = get_utc_now_iso()
