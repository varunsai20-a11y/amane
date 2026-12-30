"""Role Classification Engine for Amane Career Assistant (Checkpoint 2B.8.4).

Classifies job postings into distinct role families:
- Software Engineering & Backend Development
- Software Engineering Internships
- Data & Machine Learning Engineering
- Project & Program Management (TPM, PM, Scrum Master, Project Intern)
- Operations & Business Roles
- Unknown / Insufficient Evidence

Strictly prevents project/program management positions from being classified
as software engineering merely because their title contains 'Engineer' or 'Intern'.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class RoleFamily(str, Enum):
    SOFTWARE_ENGINEERING = "SOFTWARE_ENGINEERING"
    SOFTWARE_INTERNSHIP = "SOFTWARE_INTERNSHIP"
    DATA_ML = "DATA_ML"
    PROJECT_PROGRAM_MANAGEMENT = "PROJECT_PROGRAM_MANAGEMENT"
    OPERATIONS_BUSINESS = "OPERATIONS_BUSINESS"
    UNKNOWN = "UNKNOWN"


@dataclass
class RoleVerdict:
    role_family: str
    is_software_engineering: bool
    is_match: bool
    explanation: str


# Regex patterns for role detection
_PROJECT_PROGRAM_PATTERN = re.compile(
    r"\b(?:project[/ ]*program|program\s+manager|project\s+manager|technical\s+program\s+manager|"
    r"tpm\b|project\s+coordinator|scrum\s+master|agile\s+coach|product\s+manager|"
    r"project[/ ]*program\s*-\s*intern|program\s+intern|project\s+intern)\b",
    re.IGNORECASE,
)

_OPERATIONS_BUSINESS_PATTERN = re.compile(
    r"\b(?:operations|business\s+development|sales|marketing|recruiter|recruiting|hr|human\s+resources|"
    r"talent\s+acquisition|account\s+executive|finance|legal)\b",
    re.IGNORECASE,
)

_SWE_INTERN_PATTERN = re.compile(
    r"\b(?:software\s+(?:engineer|engineering|developer)\s*(?:[-–]\s*)?(?:winter\s+|summer\s+)?intern(?:ship)?|"
    r"backend\s+(?:engineer|engineering|developer)\s*(?:[-–]\s*)?intern(?:ship)?|"
    r"swe\s+intern(?:ship)?|developer\s+intern(?:ship)?|sde\s+intern(?:ship)?)\b",
    re.IGNORECASE,
)

_SWE_FULL_PATTERN = re.compile(
    r"\b(?:software\s+(?:engineer|developer)|backend\s+(?:engineer|developer)|"
    r"python\s+(?:backend\s+)?(?:engineer|developer)|full\s*stack\s+(?:engineer|developer)|"
    r"frontend\s+(?:engineer|developer)|systems?\s+(?:engineer|developer)|"
    r"database\s+(?:reliability\s+)?engineer|cloud\s+engineer|platform\s+engineer|"
    r"agent\s+engineer|sde\b|swe\b|site\s+reliability\s+engineer|sre\b)\b",
    re.IGNORECASE,
)

_DATA_ML_PATTERN = re.compile(
    r"\b(?:data\s+scientist|data\s+engineer|(?:machine\s+learning|ml|ai|gen\s?ai|generative ai|agentic ai|artificial intelligence)\s+(?:engineer\w*|developer|intern))\b",
    re.IGNORECASE,
)

# Textual responsibility signals
_SWE_RESPONSIBILITY_KEYWORDS = {
    "code", "coding", "software", "programming", "algorithm", "algorithms",
    "apis", "api", "backend", "python", "java", "c++", "debugging", "git",
    "microservices", "unit tests", "testing", "architecture", "database",
}

_PM_RESPONSIBILITY_KEYWORDS = {
    "project plan", "project plans", "stakeholders", "agile", "sprint", "ceremonies",
    "status reports", "milestones", "coordination", "cross-functional",
    "jira", "confluence", "scrum", "budget", "program management", "governance",
}


def classify_job_role(
    title: str,
    description: str = "",
    responsibilities: list[str] | None = None,
    required_skills: str | None = "",
    target_role_family: str | None = None,
) -> RoleVerdict:
    """Classify job posting role family and evaluate match against user target roles."""
    clean_title = (title or "").strip()
    title_lower = clean_title.lower()
    desc_lower = (description or "").lower()
    resps_text = " ".join(responsibilities or []).lower()
    clean_req = (required_skills or "").lower()
    combined_body = f"{desc_lower} {resps_text} {clean_req}"

    # 1. Project / Program Management check (highest priority negative check)
    if _PROJECT_PROGRAM_PATTERN.search(title_lower):
        return RoleVerdict(
            role_family=RoleFamily.PROJECT_PROGRAM_MANAGEMENT.value,
            is_software_engineering=False,
            is_match=False,
            explanation=f"Role '{clean_title}' is in project/program management, not software engineering.",
        )

    # 2. Operations / Business check
    if _OPERATIONS_BUSINESS_PATTERN.search(title_lower) and not _SWE_FULL_PATTERN.search(title_lower):
        return RoleVerdict(
            role_family=RoleFamily.OPERATIONS_BUSINESS.value,
            is_software_engineering=False,
            is_match=False,
            explanation=f"Role '{clean_title}' is in operations/business, not software engineering.",
        )

    # 3. Software Engineering Internship
    if _SWE_INTERN_PATTERN.search(title_lower):
        return RoleVerdict(
            role_family=RoleFamily.SOFTWARE_INTERNSHIP.value,
            is_software_engineering=True,
            is_match=True,
            explanation=f"Role '{clean_title}' is a verified software engineering internship.",
        )

    # 4. General Software Engineering / Backend
    if _SWE_FULL_PATTERN.search(title_lower):
        return RoleVerdict(
            role_family=RoleFamily.SOFTWARE_ENGINEERING.value,
            is_software_engineering=True,
            is_match=True,
            explanation=f"Role '{clean_title}' is a software engineering / developer position.",
        )

    # 5. Data / ML Roles
    if _DATA_ML_PATTERN.search(title_lower):
        is_match = bool(target_role_family in ("data", "ml", "all"))
        return RoleVerdict(
            role_family=RoleFamily.DATA_ML.value,
            is_software_engineering=False,
            is_match=is_match,
            explanation=f"Role '{clean_title}' is in Data Science / ML Engineering.",
        )

    # 6. Ambiguous titles: Inspect description & responsibilities
    if "intern" in title_lower or "engineer" in title_lower or "associate" in title_lower or "trainee" in title_lower:
        if len(combined_body) > 40:
            pm_signals = sum(1 for kw in _PM_RESPONSIBILITY_KEYWORDS if kw in combined_body)
            swe_signals = sum(1 for kw in _SWE_RESPONSIBILITY_KEYWORDS if kw in combined_body)

            if pm_signals > swe_signals and pm_signals >= 2:
                return RoleVerdict(
                    role_family=RoleFamily.PROJECT_PROGRAM_MANAGEMENT.value,
                    is_software_engineering=False,
                    is_match=False,
                    explanation=f"Role '{clean_title}' duties indicate project/program management.",
                )
            elif swe_signals >= 2:
                family = RoleFamily.SOFTWARE_INTERNSHIP.value if "intern" in title_lower else RoleFamily.SOFTWARE_ENGINEERING.value
                return RoleVerdict(
                    role_family=family,
                    is_software_engineering=True,
                    is_match=True,
                    explanation=f"Role '{clean_title}' responsibilities confirm software development duties.",
                )

        # Insufficient description evidence
        return RoleVerdict(
            role_family=RoleFamily.UNKNOWN.value,
            is_software_engineering=False,
            is_match=False,
            explanation=f"Role '{clean_title}' has insufficient description evidence to confirm software engineering duties.",
        )

    # 7. Unrecognized role with empty or insufficient description
    if len(combined_body) < 30:
        return RoleVerdict(
            role_family=RoleFamily.UNKNOWN.value,
            is_software_engineering=False,
            is_match=False,
            explanation=f"Role '{clean_title}' description is missing or insufficient for classification.",
        )

    return RoleVerdict(
        role_family=RoleFamily.UNKNOWN.value,
        is_software_engineering=False,
        is_match=False,
        explanation=f"Role '{clean_title}' is not a software engineering or backend development position.",
    )
