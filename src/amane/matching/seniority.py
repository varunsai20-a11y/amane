"""Seniority awareness and candidate experience evaluation subsystem (Milestone 4C)."""

from __future__ import annotations

import re
from typing import Any

from amane.matching.models import SeniorityEvaluation
from amane.storage.career_repository import JobPosting
from amane.vault.models import CandidateProfile

# Experience Year Thresholds
# Entry-level: 0–2 years.
# Mid-level: more than 2 and fewer than 5 years.
# Senior: 5–7 years.
# Lead/Staff: 8+ years.
ENTRY_MAX_YEARS: float = 2.0
MID_MAX_YEARS: float = 5.0
SENIOR_MAX_YEARS: float = 8.0

# Regex patterns for years of experience
YEARS_EXP_RANGE_PATTERN = re.compile(
    r"\b(\d+)\s*(?:-|to)\s*(\d+)\s*\+?\s*years?(?:\s*(?:of)?\s*(?:relevant|hands-on|industry|software|professional)?\s*experience)?\b",
    re.IGNORECASE,
)
YEARS_EXP_MIN_PATTERN = re.compile(
    r"\b(?:at\s+least|minimum\s+(?:of\s+)?|\+?\b)(\d+)\s*\+?\s*years?(?:\s*(?:of)?\s*(?:relevant|hands-on|industry|software|professional)?\s*experience)?\b",
    re.IGNORECASE,
)
FRESHER_PATTERN = re.compile(
    r"\b(?:freshers?(?:\s+welcome|\s+can\s+apply)?|0\s*(?:-|to)\s*(?:1|2)\s*years?|entry\s*level|college\s*graduates?|campus|new\s*grad(?:uate)?s?)\b",
    re.IGNORECASE,
)

# Title patterns
TITLE_LEAD_STAFF_PATTERN = re.compile(
    r"\b(?:lead|staff|principal|director|head\s+of|architect|vp|distinguished)\b",
    re.IGNORECASE,
)
TITLE_SENIOR_PATTERN = re.compile(
    r"\b(?:senior|sr\.?|iii|iv|v|expert)\b",
    re.IGNORECASE,
)
TITLE_MID_PATTERN = re.compile(
    r"\b(?:ii|mid(?:-|\s*)level)\b",
    re.IGNORECASE,
)
TITLE_INTERN_PATTERN = re.compile(
    r"\b(?:intern(?:ship)?|trainee|industrial\s+trainee|co-op)\b",
    re.IGNORECASE,
)
TITLE_ENTRY_PATTERN = re.compile(
    r"\b(?:junior|jr\.?|associate|entry(?:-|\s*)level|graduate|fresher|i\b|level\s*1)\b",
    re.IGNORECASE,
)


class SeniorityClassifier:
    """Classifies job requisition seniority and evaluates candidate experience compatibility."""

    @staticmethod
    def classify_job(job: JobPosting) -> tuple[str, str | None, str | None, bool, str | None, float | None, float | None]:
        """Classify job seniority from title and description.

        Returns:
            tuple of (resolved_seniority, title_seniority, experience_seniority, has_conflict, conflict_explanation, min_years, max_years)
        """
        title = (job.title or "").strip()
        description = (job.description or "").strip()

        # 1. Title classification
        title_seniority: str | None = None
        if TITLE_INTERN_PATTERN.search(title):
            title_seniority = "INTERNSHIP"
        elif TITLE_LEAD_STAFF_PATTERN.search(title):
            title_seniority = "LEAD_STAFF"
        elif TITLE_SENIOR_PATTERN.search(title):
            title_seniority = "SENIOR"
        elif TITLE_MID_PATTERN.search(title):
            title_seniority = "MID_LEVEL"
        elif TITLE_ENTRY_PATTERN.search(title):
            title_seniority = "ENTRY_LEVEL"

        # 2. Experience years extraction from description
        min_years: float | None = None
        max_years: float | None = None
        experience_seniority: str | None = None

        range_match = YEARS_EXP_RANGE_PATTERN.search(description)
        if range_match:
            min_years = float(range_match.group(1))
            max_years = float(range_match.group(2))
        else:
            min_match = YEARS_EXP_MIN_PATTERN.search(description)
            if min_match:
                min_years = float(min_match.group(1))

        if min_years is not None:
            if min_years >= SENIOR_MAX_YEARS:
                experience_seniority = "LEAD_STAFF"
            elif min_years >= 5.0:
                experience_seniority = "SENIOR"
            elif min_years > ENTRY_MAX_YEARS:
                experience_seniority = "MID_LEVEL"
            else:
                experience_seniority = "ENTRY_LEVEL"
        elif FRESHER_PATTERN.search(description):
            min_years = 0.0
            max_years = 1.0
            experience_seniority = "ENTRY_LEVEL"

        # Check job.role_type from schema
        if not experience_seniority and job.role_type:
            rt = job.role_type.lower()
            if rt in ("graduate", "entry_level"):
                experience_seniority = "ENTRY_LEVEL"
            elif rt == "internship":
                experience_seniority = "INTERNSHIP"

        # 3. Conflict Detection between Title and Experience Requirements
        has_conflict = False
        conflict_explanation: str | None = None

        seniority_order = {"INTERNSHIP": 0, "ENTRY_LEVEL": 1, "MID_LEVEL": 2, "SENIOR": 3, "LEAD_STAFF": 4}

        if title_seniority and experience_seniority and title_seniority != experience_seniority:
            t_rank = seniority_order.get(title_seniority, 0)
            e_rank = seniority_order.get(experience_seniority, 0)
            # Significant difference between title and text experience
            if abs(t_rank - e_rank) >= 1:
                has_conflict = True
                conflict_explanation = (
                    f"Conflict detected: Job title implies '{title_seniority}' but experience requirements "
                    f"specify '{experience_seniority}' ({min_years or 'unspecified'} YOE)."
                )

        # 4. Resolve Final Seniority
        # When a conflict exists, use the higher/more conservative requirement tier to protect the user
        if title_seniority and experience_seniority:
            t_rank = seniority_order.get(title_seniority, 0)
            e_rank = seniority_order.get(experience_seniority, 0)
            resolved = title_seniority if t_rank >= e_rank else experience_seniority
        elif title_seniority:
            resolved = title_seniority
        elif experience_seniority:
            resolved = experience_seniority
        else:
            resolved = "UNKNOWN"

        return (
            resolved,
            title_seniority,
            experience_seniority,
            has_conflict,
            conflict_explanation,
            min_years,
            max_years,
        )

    @staticmethod
    def classify_candidate(profile: CandidateProfile) -> tuple[str, float | None]:
        """Classify candidate experience status strictly from documented employment entries and education.

        Rules:
        - Candidate classifications: DOCUMENTED_FRESHER, ENTRY_LEVEL_CANDIDATE, EXPERIENCED_CANDIDATE, EXPERIENCE_UNKNOWN.
        - Do not infer zero professional experience merely because an employment section is absent.
        - Derive professional experience only from documented employment entries and defensible date information.
        - Academic and personal projects must remain separate from professional employment.

        Returns:
            tuple of (candidate_seniority, candidate_years_experience)
        """
        # Look for employment entries in raw/extended dict or profile fields if present
        employment_entries: list[dict[str, Any]] = []
        if hasattr(profile, "experience") and profile.experience and isinstance(profile.experience.value, list):
            employment_entries = profile.experience.value

        # Calculate documented professional experience years
        if employment_entries:
            total_years = 0.0
            has_internship = False
            has_full_time = False

            for entry in employment_entries:
                if not isinstance(entry, dict):
                    continue
                role_type = (entry.get("type") or entry.get("role_type") or "").lower()
                dur_years = float(entry.get("duration_years") or entry.get("years") or 0.0)
                total_years += dur_years
                if "intern" in role_type:
                    has_internship = True
                else:
                    has_full_time = True

            if total_years > ENTRY_MAX_YEARS and has_full_time:
                return "EXPERIENCED_CANDIDATE", total_years
            else:
                return "ENTRY_LEVEL_CANDIDATE", total_years

        # No professional employment entries found.
        # Check education / graduation date information
        grad_year = profile.graduation_year.value if profile.graduation_year else None
        degree = profile.degree.value if profile.degree else None

        if grad_year is not None or degree is not None:
            # Documented student or recent graduate without employment entries -> DOCUMENTED_FRESHER
            return "DOCUMENTED_FRESHER", 0.0

        # Absence of employment section AND absence of education/grad dates -> EXPERIENCE_UNKNOWN
        return "EXPERIENCE_UNKNOWN", None

    @classmethod
    def evaluate(cls, job: JobPosting, profile: CandidateProfile) -> SeniorityEvaluation:
        """Evaluate seniority compatibility between job and candidate."""
        (
            role_seniority,
            title_seniority,
            exp_seniority,
            has_conflict,
            conflict_expl,
            min_years,
            max_years,
        ) = cls.classify_job(job)

        cand_seniority, cand_years = cls.classify_candidate(profile)

        # Compatibility Verdict Rules
        if cand_seniority == "EXPERIENCE_UNKNOWN":
            verdict = "UNCERTAIN"
            explanation = "Candidate employment history is unstated in CV; experience compatibility cannot be determined."
        elif cand_seniority in ("DOCUMENTED_FRESHER", "ENTRY_LEVEL_CANDIDATE"):
            if role_seniority in ("INTERNSHIP", "ENTRY_LEVEL"):
                verdict = "COMPATIBLE"
                explanation = f"Candidate ({cand_seniority}) is well-suited for {role_seniority} opportunities."
            elif role_seniority == "MID_LEVEL":
                verdict = "STRETCH"
                explanation = f"Stretch role: Job targets Mid-Level ({min_years or '2-5'} YOE) while candidate is {cand_seniority}."
            elif role_seniority in ("SENIOR", "LEAD_STAFF"):
                verdict = "MISMATCH"
                explanation = (
                    f"Seniority mismatch: Job requires {role_seniority} ({min_years or '5+'} YOE), "
                    f"exceeding candidate's documented experience ({cand_seniority})."
                )
            else:  # UNKNOWN
                verdict = "COMPATIBLE"
                explanation = "Job seniority requirements are unspecified; assuming baseline entry compatibility."
        else:  # EXPERIENCED_CANDIDATE
            cand_y = cand_years or 0.0
            if min_years is not None:
                if cand_y >= min_years:
                    verdict = "COMPATIBLE"
                    explanation = f"Candidate documented experience ({cand_y:.1f} YOE) satisfies requirement ({min_years:.1f}+ YOE)."
                elif cand_y >= min_years - 1.0:
                    verdict = "STRETCH"
                    explanation = f"Stretch role: Candidate experience ({cand_y:.1f} YOE) is slightly below required ({min_years:.1f}+ YOE)."
                else:
                    verdict = "MISMATCH"
                    explanation = f"Seniority mismatch: Job requires {min_years:.1f}+ YOE, candidate has {cand_y:.1f} YOE."
            else:
                verdict = "COMPATIBLE"
                explanation = f"Candidate ({cand_seniority}) meets general requirements for {role_seniority}."

        if has_conflict and conflict_expl:
            explanation = f"{explanation} [{conflict_expl}]"

        return SeniorityEvaluation(
            role_seniority=role_seniority,
            candidate_seniority=cand_seniority,
            verdict=verdict,
            min_years_required=min_years,
            max_years_required=max_years,
            candidate_years_experience=cand_years,
            title_seniority=title_seniority,
            experience_seniority=exp_seniority,
            has_conflict=has_conflict,
            conflict_explanation=conflict_expl,
            explanation=explanation,
        )
