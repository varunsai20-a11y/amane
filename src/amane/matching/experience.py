"""Experience Requirement Extraction and Classification Engine (Checkpoint 2B.8.4).

Extracts and preserves actual experience requirements from the original posting text.
Distinguishes:
- Fresher, Graduate, New Grad, Entry-level, Junior, Intern, 0-2 years -> ELIGIBLE
- Missing requirements with non-senior title -> POSSIBLY_ELIGIBLE or UNKNOWN (never automatically ELIGIBLE)
- Mid-level (3-4 years) and Senior (5+ years) -> NOT_ELIGIBLE for entry-level searches.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass
class ExperienceVerdict:
    status: str             # "ELIGIBLE", "POSSIBLY_ELIGIBLE", "NOT_ELIGIBLE", "UNKNOWN"
    raw_text: str | None    # Original preserved requirement snippet
    min_years: float | None
    max_years: float | None
    is_hard_pass: bool
    explanation: str


_SENIOR_TITLE_PATTERN = re.compile(
    r"\b(?:senior|sr\.?|lead|staff|principal|architect|director|vp|head\s+of)\b",
    re.IGNORECASE,
)

_ENTRY_TITLE_PATTERN = re.compile(
    r"\b(?:junior|jr\.?|intern|internship|trainee|graduate|new\s*grad(?:uate)?|fresher|entry[\s-]level|associate)\b",
    re.IGNORECASE,
)

_YEARS_RANGE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*years?(?:\s+(?:of\s+)?(?:experience|exp))?\b",
    re.IGNORECASE,
)

_MIN_YEARS_PATTERN = re.compile(
    r"\b(?:minimum\s+(?:of\s+)?|at\s+least\s+|(\d+(?:\.\d+)?)\s*\+?\s*years?(?:\s+(?:of\s+)?(?:experience|exp)))\b",
    re.IGNORECASE,
)

_EXPLICIT_FRESHER_PATTERN = re.compile(
    r"\b(?:fresher|freshers|fresh\s+graduate|new\s+graduate|new\s+grad|campus\s+recruit|college\s+student|0\s*years?)\b",
    re.IGNORECASE,
)


def extract_experience_requirements(
    text: str,
    title: str = "",
    role_type: str = "",
    target_seniority: str = "entry_level",
) -> ExperienceVerdict:
    """Extract experience snippet and evaluate eligibility against target seniority."""
    clean_text = text or ""
    clean_title = title or ""
    clean_role_type = (role_type or "").lower().strip()

    is_senior_title = bool(_SENIOR_TITLE_PATTERN.search(clean_title))
    is_entry_title = bool(_ENTRY_TITLE_PATTERN.search(clean_title))

    raw_snippet: str | None = None
    min_years: float | None = None
    max_years: float | None = None

    # 1. Search for range expressions (e.g. "0-2 years", "1-3 years")
    range_match = _YEARS_RANGE_PATTERN.search(clean_text)
    if range_match:
        min_years = float(range_match.group(1))
        max_years = float(range_match.group(2))
        start_idx = max(0, range_match.start() - 20)
        end_idx = min(len(clean_text), range_match.end() + 30)
        raw_snippet = clean_text[start_idx:end_idx].replace("\n", " ").strip()
    else:
        # 2. Search for minimum years expressions (e.g. "5+ years", "at least 3 years")
        min_match = _MIN_YEARS_PATTERN.search(clean_text)
        if min_match and min_match.group(1):
            min_years = float(min_match.group(1))
            start_idx = max(0, min_match.start() - 20)
            end_idx = min(len(clean_text), min_match.end() + 30)
            raw_snippet = clean_text[start_idx:end_idx].replace("\n", " ").strip()
        elif _EXPLICIT_FRESHER_PATTERN.search(clean_text):
            f_match = _EXPLICIT_FRESHER_PATTERN.search(clean_text)
            min_years = 0.0
            max_years = 1.0
            start_idx = max(0, f_match.start() - 15)
            end_idx = min(len(clean_text), f_match.end() + 25)
            raw_snippet = clean_text[start_idx:end_idx].replace("\n", " ").strip()
        elif re.search(r"\b(?:enrolled|pursuing|current\s+student|degree\s+program)\b", clean_text, re.IGNORECASE):
            s_match = re.search(r"\b(?:enrolled|pursuing|current\s+student|degree\s+program)\b", clean_text, re.IGNORECASE)
            min_years = 0.0
            max_years = 0.0
            start_idx = max(0, s_match.start() - 20)
            end_idx = min(len(clean_text), s_match.end() + 50)
            raw_snippet = clean_text[start_idx:end_idx].replace("\n", " ").strip()

    # 3. Classify resolved level
    if is_senior_title or (min_years is not None and min_years >= 5.0):
        resolved_level = "SENIOR"
    elif min_years is not None and min_years >= 3.0:
        resolved_level = "MID_LEVEL"
    elif is_entry_title or clean_role_type in ("internship", "graduate", "entry_level") or (min_years is not None and min_years <= 2.0):
        resolved_level = "ENTRY_LEVEL"
    elif min_years is not None:
        resolved_level = "MID_LEVEL"
    else:
        resolved_level = "UNKNOWN"

    # 4. Evaluate against entry_level target
    if target_seniority == "entry_level":
        if resolved_level == "ENTRY_LEVEL":
            expl = "Confirmed entry-level requirement"
            if raw_snippet:
                expl += f": '{raw_snippet}'"
            elif is_entry_title:
                expl += f" from title '{clean_title}'"
            return ExperienceVerdict(
                status="ELIGIBLE",
                raw_text=raw_snippet or ("Entry-level title" if is_entry_title else None),
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=True,
                explanation=expl,
            )
        elif resolved_level == "SENIOR":
            return ExperienceVerdict(
                status="NOT_ELIGIBLE",
                raw_text=raw_snippet or ("Senior title" if is_senior_title else None),
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=False,
                explanation=f"Senior position requiring experienced engineers ({min_years or '5+'} YOE).",
            )
        elif resolved_level == "MID_LEVEL":
            return ExperienceVerdict(
                status="NOT_ELIGIBLE",
                raw_text=raw_snippet,
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=False,
                explanation=f"Requires mid-level experience ({min_years or '3+'} YOE), exceeding entry-level.",
            )
        else:
            # Unstated experience: Rule 4: A missing experience requirement must not automatically become ELIGIBLE.
            if len(clean_text) > 40:
                return ExperienceVerdict(
                    status="POSSIBLY_ELIGIBLE",
                    raw_text=None,
                    min_years=None,
                    max_years=None,
                    is_hard_pass=True,
                    explanation="Experience requirements unstated in posting with non-senior title; possibly entry-level eligible.",
                )
            return ExperienceVerdict(
                status="UNKNOWN",
                raw_text=None,
                min_years=None,
                max_years=None,
                is_hard_pass=False,
                explanation="Experience requirements are missing or unstated.",
            )

    return ExperienceVerdict(
        status="ELIGIBLE",
        raw_text=raw_snippet,
        min_years=min_years,
        max_years=max_years,
        is_hard_pass=True,
        explanation=f"Level: {resolved_level}",
    )
