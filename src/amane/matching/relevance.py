"""Career Search Relevance, Location, Seniority, and Technology Evaluation Engine (Checkpoint 2B.8.3 / 2B.8.4).

Provides rigorous, explainable, and multi-dimensional evaluation of job opportunities:
- Query parsing into structured constraints (Target City, Country, Seniority, Primary Tech, Role Family, Limit)
- Strict location classification (Confirmed City Match, Other Indian City Mismatch, India Unconfirmed, International, Remote)
- Experience level & Seniority classification (ELIGIBLE, POSSIBLY_ELIGIBLE, NOT_ELIGIBLE, UNKNOWN)
- Canonical status resolution (ACTIVE, EXPIRED, CLOSED, PAUSED, UNKNOWN)
- Distinct role family classification (Software Engineering vs Project/Program Management)
- Primary vs Incidental Technology prioritization (e.g. Python backend > Node.js backend when Python requested)
- Separate scoring of required vs preferred skills
- Hard eligibility exclusions that cannot be overridden by skill overlap
- Honest metrics reporting (Requested, Discovered, Qualifying, Excluded, Near Matches, Historical)
- Posting deduplication across employer, title, and normalized location
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import re
from typing import Any

from amane.discovery.normalizer import clean_canonical_url
from amane.matching.experience import ExperienceVerdict, extract_experience_requirements
from amane.matching.roles import RoleFamily, RoleVerdict, classify_job_role
from amane.matching.status import CanonicalJobStatus, resolve_canonical_job_status
from amane.storage.career_repository import JobPosting
from amane.vault.models import CandidateProfile


# -----------------------------------------------------------------------------
# 1. Career Search Constraints
# -----------------------------------------------------------------------------

@dataclass
class CareerSearchConstraints:
    raw_query: str
    target_city: str | None = None
    target_cities: list[str] = field(default_factory=list)
    target_country: str | None = None
    target_seniority: str | None = None    # "entry_level", "internship", "experienced", "senior"
    primary_technology: str | None = None  # "python", "node.js", "react", "java", etc.
    target_role_family: str | None = None  # "backend", "frontend", "fullstack", "data", "ml"
    requested_limit: int = 5
    allow_remote_india: bool = True

    def __post_init__(self) -> None:
        if not self.target_cities and self.target_city:
            self.target_cities = [c.strip().lower() for c in re.split(r"[,/|]|or|and", self.target_city) if c.strip()]
        elif self.target_cities and not self.target_city:
            self.target_city = self.target_cities[0] if len(self.target_cities) == 1 else ", ".join(self.target_cities)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_INDIAN_CITIES = {
    "hyderabad", "bengaluru", "bangalore", "delhi", "new delhi",
    "mumbai", "pune", "chennai", "kolkata", "noida", "gurugram", "gurgaon",
}

_INTERNATIONAL_COUNTRIES = {
    "united states", "usa", "us", "norway", "malaysia", "germany", "uk", "united kingdom", "canada",
}

_INTERNATIONAL_CITIES = {
    "oslo", "san francisco", "new york", "seattle", "london", "berlin", "kuala lumpur",
}


def parse_career_constraints(
    query: str,
    arguments: dict[str, Any] | None = None,
) -> CareerSearchConstraints:
    """Parse a free-text user query and/or explicit tool arguments into structured search constraints."""
    args = arguments or {}
    raw_query = str(query or args.get("query", "")).strip()
    q_lower = raw_query.lower()

    # 1. Limit parsing
    limit = int(args.get("limit", 0))
    if limit <= 0:
        limit_match = re.search(r"\b(?:find|search|get|show|for)?\s*(\d+)\s*(?:entry|junior|python|backend|developer|job|role|posting)", q_lower)
        if limit_match:
            limit = int(limit_match.group(1))
        else:
            for word, val in _NUMBER_WORDS.items():
                if re.search(rf"\b{word}\b", q_lower):
                    limit = val
                    break
        if limit <= 0:
            limit = 5

    # 2. Location parsing
    target_cities: list[str] = []
    if isinstance(args.get("locations"), list):
        for loc_item in args["locations"]:
            if isinstance(loc_item, str) and loc_item.strip():
                c_clean = loc_item.strip().lower()
                c_norm = "bengaluru" if c_clean in ("bangalore", "bengaluru") else ("gurugram" if c_clean in ("gurgaon", "gurugram") else c_clean)
                if c_norm not in target_cities:
                    target_cities.append(c_norm)
    elif isinstance(args.get("cities"), list):
        for loc_item in args["cities"]:
            if isinstance(loc_item, str) and loc_item.strip():
                c_clean = loc_item.strip().lower()
                c_norm = "bengaluru" if c_clean in ("bangalore", "bengaluru") else ("gurugram" if c_clean in ("gurgaon", "gurugram") else c_clean)
                if c_norm not in target_cities:
                    target_cities.append(c_norm)
    elif isinstance(args.get("location"), str) and args["location"].strip():
        for part in re.split(r"[,/|]|or|and", args["location"]):
            part_clean = part.strip().lower()
            if part_clean:
                c_norm = "bengaluru" if part_clean in ("bangalore", "bengaluru") else ("gurugram" if part_clean in ("gurgaon", "gurugram") else part_clean)
                if c_norm not in target_cities:
                    target_cities.append(c_norm)

    target_country: str | None = args.get("country")

    if not target_cities:
        found_cities: list[tuple[int, str, str]] = []
        for c in _INDIAN_CITIES:
            for m in re.finditer(rf"\b{re.escape(c)}\b", q_lower):
                canon = "bengaluru" if c == "bangalore" else ("gurugram" if c == "gurgaon" else c)
                found_cities.append((m.start(), canon, "india"))
        for ic in _INTERNATIONAL_CITIES:
            for m in re.finditer(rf"\b{re.escape(ic)}\b", q_lower):
                found_cities.append((m.start(), ic, "international"))

        found_cities.sort(key=lambda x: x[0])
        seen_cities = set()
        for _, canon_city, c_country in found_cities:
            if canon_city not in seen_cities:
                seen_cities.add(canon_city)
                target_cities.append(canon_city)
                if not target_country and c_country == "india":
                    target_country = "india"

    target_city = target_cities[0] if len(target_cities) == 1 else (", ".join(target_cities) if target_cities else None)

    if not target_country:
        if re.search(r"\bindia\b", q_lower):
            target_country = "india"
        elif re.search(r"\b(?:us|usa|united\s+states)\b", q_lower):
            target_country = "united states"
        elif re.search(r"\bnorway\b", q_lower):
            target_country = "norway"

    # 3. Seniority parsing
    target_seniority: str | None = args.get("experience_level") or args.get("seniority")
    if not target_seniority:
        if re.search(r"\b(?:entry[\s-]level|junior|jr\.?|fresher|graduate|new\s*grad(?:uate)?|0[\s-]2\s*years?)\b", q_lower):
            target_seniority = "entry_level"
        elif re.search(r"\b(?:intern|internship|trainee|co-op)\b", q_lower):
            target_seniority = "entry_level"
        elif re.search(r"\b(?:senior|sr\.?|lead|staff|principal|architect)\b", q_lower):
            target_seniority = "senior"

    # 4. Primary Technology parsing
    primary_tech: str | None = args.get("primary_technology") or args.get("technology")
    if not primary_tech:
        if re.search(r"\bpython\b", q_lower):
            primary_tech = "python"
        elif re.search(r"\bnode(?:\.js)?\b", q_lower):
            primary_tech = "node.js"
        elif re.search(r"\breact(?:\.js)?\b", q_lower):
            primary_tech = "react"
        elif re.search(r"\bjava\b", q_lower) and not re.search(r"\bjavascript\b", q_lower):
            primary_tech = "java"
        elif re.search(r"\bc\+\+\b", q_lower):
            primary_tech = "c++"
        elif re.search(r"\bgolang|go\b", q_lower):
            primary_tech = "go"

    # 5. Target Role Family parsing
    role_family: str | None = args.get("role_family") or args.get("role")
    if not role_family:
        if re.search(r"\bbackend\b", q_lower):
            role_family = "backend"
        elif re.search(r"\bfrontend\b", q_lower):
            role_family = "frontend"
        elif re.search(r"\bfull[\s-]?stack\b", q_lower):
            role_family = "fullstack"
        elif re.search(r"\b(?:data\s+engineer|data\s+science|data\s+scientist)\b", q_lower):
            role_family = "data"
        elif re.search(r"\b(?:machine\s+learning|ml\s+engineer|(?:ai|gen\s?ai|generative ai|agentic ai|artificial intelligence)\s+(?:engineer\w*|developer|intern))\b", q_lower):
            role_family = "ml"

    allow_remote_india = True
    if args.get("allow_remote") is not None:
        allow_remote_india = bool(args["allow_remote"])
    elif args.get("allow_remote_india") is not None:
        allow_remote_india = bool(args["allow_remote_india"])

    return CareerSearchConstraints(
        raw_query=raw_query,
        target_city=target_city,
        target_cities=target_cities,
        target_country=target_country,
        target_seniority=target_seniority,
        primary_technology=primary_tech,
        target_role_family=role_family,
        requested_limit=limit,
        allow_remote_india=allow_remote_india,
    )


# -----------------------------------------------------------------------------
# 2. Strict Location Evaluation
# -----------------------------------------------------------------------------

@dataclass
class LocationVerdict:
    status: str       # "CONFIRMED_MATCH", "REMOTE_CONFIRMED", "LOCATION_UNCONFIRMED", "CITY_MISMATCH", "INTERNATIONAL_MISMATCH", "UNKNOWN"
    normalized_city: str | None
    normalized_country: str | None
    is_hard_pass: bool
    explanation: str


def evaluate_job_location(
    location_raw: str | None,
    constraints: CareerSearchConstraints,
    work_mode: str | None = None,
    description: str | None = None,
) -> LocationVerdict:
    """Strictly evaluate a job's location against user search constraints."""
    loc = (location_raw or "").strip()
    loc_lower = loc.lower()
    desc_lower = (description or "").lower()
    mode_lower = (work_mode or "").lower()

    if not loc or loc_lower in ("unknown", "n/a", "none"):
        return LocationVerdict(
            status="UNKNOWN",
            normalized_city=None,
            normalized_country=None,
            is_hard_pass=False,
            explanation="Location could not be established from posting.",
        )

    # Detect normalized city
    norm_city = None
    for c in _INDIAN_CITIES:
        if re.search(rf"\b{re.escape(c)}\b", loc_lower):
            norm_city = "bengaluru" if c == "bangalore" else c
            break
    if not norm_city:
        for ic in _INTERNATIONAL_CITIES:
            if re.search(rf"\b{re.escape(ic)}\b", loc_lower):
                norm_city = ic
                break

    # Detect normalized country
    norm_country = None
    if "india" in loc_lower or norm_city in _INDIAN_CITIES:
        norm_country = "india"
    elif any(nc in loc_lower for nc in ("united states", "usa", "us")) or norm_city in ("san francisco", "new york", "seattle"):
        norm_country = "united states"
    elif "norway" in loc_lower or norm_city == "oslo":
        norm_country = "norway"
    elif "malaysia" in loc_lower:
        norm_country = "malaysia"

    # Check Remote eligibility
    is_remote = mode_lower == "remote" or "remote" in loc_lower or re.search(r"\b(?:remote|work\s+from\s+home)\b", desc_lower[:300])

    # If the user specifically asked for one or more cities (e.g. Hyderabad, or Bengaluru + Hyderabad)
    target_cities: list[str] = []
    if getattr(constraints, "target_cities", None):
        target_cities = [c.strip().lower() for c in constraints.target_cities if c.strip()]
    elif getattr(constraints, "target_city", None):
        target_cities = [c.strip().lower() for c in re.split(r"[,/|]|\bor\b|\band\b", constraints.target_city) if c.strip()]

    if target_cities:
        # 1. Confirmed city match
        if norm_city and norm_city in target_cities:
            return LocationVerdict(
                status="CONFIRMED_MATCH",
                normalized_city=norm_city,
                normalized_country=norm_country or "india",
                is_hard_pass=True,
                explanation=f"Confirmed {norm_city.title()} location.",
            )

        # 2. Remote check: must explicitly confirm India eligibility
        if is_remote:
            has_india_remote = (
                "india" in loc_lower
                or (re.search(r"\bremote\b", desc_lower) and re.search(r"\b(?:india|" + "|".join(re.escape(c) for c in target_cities) + r")\b", desc_lower))
                or (norm_country == "india")
            )
            has_explicit_intl_restriction = (
                re.search(r"\b(?:us\s+only|united\s+states\s+only|must\s+reside\s+in\s+the\s+us|north\s+america\s+only|canada\s+only|uk\s+only|europe\s+only)\b", desc_lower)
                or (norm_country and norm_country != "india")
            )
            if has_india_remote and not has_explicit_intl_restriction and getattr(constraints, "allow_remote_india", True):
                return LocationVerdict(
                    status="REMOTE_CONFIRMED",
                    normalized_city="remote",
                    normalized_country="india",
                    is_hard_pass=True,
                    explanation="Confirmed India-eligible remote position.",
                )
            else:
                return LocationVerdict(
                    status="INTERNATIONAL_MISMATCH",
                    normalized_city=norm_city,
                    normalized_country=norm_country,
                    is_hard_pass=False,
                    explanation="International remote listing without confirmed India eligibility.",
                )

        # 3. Country-only India listing (no confirmed city)
        if loc_lower == "india" or (norm_country == "india" and not norm_city):
            return LocationVerdict(
                status="LOCATION_UNCONFIRMED",
                normalized_city=None,
                normalized_country="india",
                is_hard_pass=False,
                explanation="India-wide listing without confirmed city.",
            )

        # 4. Other city in India
        if norm_country == "india" and norm_city and norm_city not in target_cities:
            cities_disp = " or ".join(c.title() for c in target_cities) if len(target_cities) > 1 else target_cities[0].title()
            return LocationVerdict(
                status="CITY_MISMATCH",
                normalized_city=norm_city,
                normalized_country="india",
                is_hard_pass=False,
                explanation=f"Located in {norm_city.title()}, not {cities_disp}.",
            )

        # 5. International listing
        return LocationVerdict(
            status="INTERNATIONAL_MISMATCH",
            normalized_city=norm_city,
            normalized_country=norm_country or "international",
            is_hard_pass=False,
            explanation=f"International location ({loc}).",
        )

    # If the user only specified a country (e.g. India)
    target_country = constraints.target_country
    if target_country:
        if norm_country == target_country:
            return LocationVerdict(
                status="CONFIRMED_MATCH",
                normalized_city=norm_city,
                normalized_country=norm_country,
                is_hard_pass=True,
                explanation=f"Confirmed {target_country.title()} location.",
            )
        else:
            return LocationVerdict(
                status="INTERNATIONAL_MISMATCH",
                normalized_city=norm_city,
                normalized_country=norm_country,
                is_hard_pass=False,
                explanation=f"Location ({loc}) does not match requested country ({target_country.title()}).",
            )

    # No specific location filter requested
    return LocationVerdict(
        status="CONFIRMED_MATCH",
        normalized_city=norm_city,
        normalized_country=norm_country,
        is_hard_pass=True,
        explanation=f"Location: {loc}",
    )


# -----------------------------------------------------------------------------
# 3. Entry-Level Experience & Seniority Evaluation
# -----------------------------------------------------------------------------

@dataclass
class SeniorityVerdict:
    status: str       # "ELIGIBLE", "POSSIBLY_ELIGIBLE", "NOT_ELIGIBLE", "UNKNOWN"
    level: str        # "ENTRY_LEVEL", "MID_LEVEL", "SENIOR", "LEAD_STAFF", "INTERNSHIP", "UNKNOWN"
    min_years: float | None
    max_years: float | None
    is_hard_pass: bool
    explanation: str


_SENIOR_TITLE_PATTERN = re.compile(
    r"\b(?:senior|sr\.?|lead|staff|principal|architect|director|head\s+of|manager|vp|ii\b|iii\b|iv\b|v\b)\b",
    re.IGNORECASE,
)
_ENTRY_TITLE_PATTERN = re.compile(
    r"\b(?:junior|jr\.?|associate|entry[\s-]level|graduate|fresher|intern(?:ship)?|trainee|co-op|summer\s+intern)\b",
    re.IGNORECASE,
)
_YEARS_EXP_PATTERN = re.compile(
    r"\b(?:at\s+least|minimum\s+(?:of\s+)?|(\d+)\s*\+?\s*-\s*(\d+)\s*\+?|(\d+)\s*\+?)\s*years?(?:\s*of\s*(?:relevant|software|professional)?\s*experience)?\b",
    re.IGNORECASE,
)


def evaluate_job_seniority(
    job: JobPosting,
    constraints: CareerSearchConstraints,
) -> SeniorityVerdict:
    """Evaluate role seniority and entry-level eligibility strictly."""
    title = (job.title or "").strip()
    desc = (job.description or "").strip()
    role_type = (getattr(job, "role_type", "") or "").lower()

    # 1. Title analysis
    is_senior_title = bool(_SENIOR_TITLE_PATTERN.search(title))
    is_entry_title = bool(_ENTRY_TITLE_PATTERN.search(title))

    # 2. Years extraction
    min_years: float | None = None
    max_years: float | None = None

    range_match = re.search(r"\b(\d+)\s*(?:-|to)\s*(\d+)\s*\+?\s*years?\b", desc, re.IGNORECASE)
    if range_match:
        min_years = float(range_match.group(1))
        max_years = float(range_match.group(2))
    else:
        min_match = re.search(r"\b(?:minimum\s+of\s+|at\s+least\s+|(\d+)\s*\+?\s*years?\s+(?:of\s+)?(?:experience|exp))\b", desc, re.IGNORECASE)
        if min_match and min_match.group(1):
            min_years = float(min_match.group(1))

    # 3. Classify resolved level
    if is_senior_title or (min_years is not None and min_years >= 5.0):
        resolved_level = "SENIOR"
    elif min_years is not None and min_years >= 3.0:
        resolved_level = "MID_LEVEL"
    elif is_entry_title or role_type in ("internship", "graduate", "entry_level") or (min_years is not None and min_years <= 2.0):
        resolved_level = "ENTRY_LEVEL"
    elif min_years is not None:
        resolved_level = "MID_LEVEL"
    else:
        resolved_level = "UNKNOWN"

    # If the user specifically asked for entry-level
    if constraints.target_seniority == "entry_level":
        if resolved_level in ("ENTRY_LEVEL", "INTERNSHIP") or role_type in ("internship", "graduate", "entry_level"):
            return SeniorityVerdict(
                status="ELIGIBLE",
                level=resolved_level,
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=True,
                explanation="Confirmed entry-level / early-career position.",
            )
        elif resolved_level in ("SENIOR", "LEAD_STAFF"):
            return SeniorityVerdict(
                status="NOT_ELIGIBLE",
                level=resolved_level,
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=False,
                explanation=f"Senior position requiring experienced engineers ({min_years or '5+'} YOE).",
            )
        elif resolved_level == "MID_LEVEL":
            return SeniorityVerdict(
                status="NOT_ELIGIBLE",
                level=resolved_level,
                min_years=min_years,
                max_years=max_years,
                is_hard_pass=False,
                explanation=f"Requires mid-level experience ({min_years or '3+'} YOE), exceeding entry-level.",
            )
        else:
            # Unstated experience with non-senior title -> POSSIBLY_ELIGIBLE
            if desc and len(desc) > 30:
                return SeniorityVerdict(
                    status="POSSIBLY_ELIGIBLE",
                    level="UNKNOWN",
                    min_years=None,
                    max_years=None,
                    is_hard_pass=True,
                    explanation="Experience requirements unstated in posting with non-senior title; possibly entry-level eligible.",
                )
            else:
                return SeniorityVerdict(
                    status="UNKNOWN",
                    level="UNKNOWN",
                    min_years=None,
                    max_years=None,
                    is_hard_pass=False,
                    explanation="Experience requirements are missing or unstated.",
                )

    return SeniorityVerdict(
        status="ELIGIBLE",
        level=resolved_level,
        min_years=min_years,
        max_years=max_years,
        is_hard_pass=True,
        explanation=f"Level: {resolved_level}",
    )


# -----------------------------------------------------------------------------
# 4. Role & Technology Relevance Evaluation
# -----------------------------------------------------------------------------

@dataclass
class TechnologyVerdict:
    relevance_score: float   # 0.0 to 1.0
    category: str           # "PRIMARY_MATCH", "SECONDARY_MATCH", "DIFFERENT_PRIMARY", "INCIDENTAL_MATCH", "ROLE_MISMATCH"
    is_hard_pass: bool
    explanation: str


def evaluate_job_technology(
    job: JobPosting,
    constraints: CareerSearchConstraints,
) -> TechnologyVerdict:
    """Evaluate role and programming language relevance strictly."""
    title = (job.title or "").strip()
    title_lower = title.lower()
    req_skills = (getattr(job, "required_skills", "") or "").lower()
    desc = (getattr(job, "description", "") or "").lower()

    target_tech = constraints.primary_technology
    target_role = constraints.target_role_family

    # If user asked for Python backend
    if target_tech == "python" and target_role == "backend":
        has_python_in_title = "python" in title_lower
        has_backend_in_title = "backend" in title_lower or "software engineer" in title_lower
        has_python_required = "python" in req_skills

        # 1. Primary Python Backend
        if has_python_in_title and has_backend_in_title:
            return TechnologyVerdict(
                relevance_score=1.0,
                category="PRIMARY_MATCH",
                is_hard_pass=True,
                explanation="Primary Python backend engineering position.",
            )
        elif has_backend_in_title and has_python_required:
            return TechnologyVerdict(
                relevance_score=0.9,
                category="PRIMARY_MATCH",
                is_hard_pass=True,
                explanation="Backend engineering position requiring Python as core skill.",
            )

        # 2. Different Primary Technology (e.g. Node.js backend)
        if re.search(r"\bnode(?:\.js)?\b", title_lower) or re.search(r"\bnode(?:\.js)?\b", req_skills):
            return TechnologyVerdict(
                relevance_score=0.2,
                category="DIFFERENT_PRIMARY",
                is_hard_pass=False,
                explanation="Backend role targeting Node.js/TypeScript as primary technology rather than Python.",
            )

        # 3. Role Mismatch (e.g. Frontend React)
        if re.search(r"\b(?:frontend|react)\b", title_lower):
            return TechnologyVerdict(
                relevance_score=0.0,
                category="ROLE_MISMATCH",
                is_hard_pass=False,
                explanation="Frontend role; not a backend engineering position.",
            )

        # 4. Incidental Python mention
        if "python" in desc:
            return TechnologyVerdict(
                relevance_score=0.3,
                category="INCIDENTAL_MATCH",
                is_hard_pass=False,
                explanation="Python appears only incidentally in technology list; not a primary Python backend role.",
            )

        return TechnologyVerdict(
            relevance_score=0.1,
            category="ROLE_MISMATCH",
            is_hard_pass=False,
            explanation="Position does not require Python backend development.",
        )

    # General / unconstrained tech matching
    return TechnologyVerdict(
        relevance_score=1.0,
        category="PRIMARY_MATCH",
        is_hard_pass=True,
        explanation="General role match.",
    )


# -----------------------------------------------------------------------------
# 5. Composite Scoring & Deduplication
# -----------------------------------------------------------------------------

def deduplicate_job_postings(jobs: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate postings using normalized employer, title, location, and canonical URL."""
    seen_fingerprints: set[str] = set()
    unique_jobs: list[JobPosting] = []

    for j in jobs:
        emp = getattr(j, "employer_name", "") or str(j.employer_id or "")
        title_norm = re.sub(r"[^a-z0-9]", "", j.title.lower())
        loc_norm = re.sub(r"[^a-z0-9]", "", j.location.lower())
        raw_url = j.canonical_url or j.source_url or ""
        url_norm = clean_canonical_url(raw_url).split("?")[0].split("#")[0].rstrip("/").lower()

        # Combined fingerprint preserving unique country/city variants
        fp = hashlib.sha256(f"{emp}:{title_norm}:{loc_norm}:{url_norm}".encode("utf-8")).hexdigest()
        if fp not in seen_fingerprints:
            seen_fingerprints.add(fp)
            unique_jobs.append(j)

    return unique_jobs


def score_job_relevance(
    job: JobPosting,
    constraints: CareerSearchConstraints,
    cv_skills: set[str] | None = None,
    verification: Any = None,
) -> dict[str, Any]:
    """Calculate transparent multi-factor scoring breakdown for a job posting."""
    canon_status = resolve_canonical_job_status(job, verification)
    role_v = classify_job_role(job.title, job.description, required_skills=job.required_skills, target_role_family=constraints.target_role_family)
    loc_v = evaluate_job_location(job.location, constraints, work_mode=job.work_mode, description=job.description)
    exp_v = extract_experience_requirements(job.description, title=job.title, role_type=getattr(job, "role_type", None), target_seniority=constraints.target_seniority)
    tech_v = evaluate_job_technology(job, constraints)

    # 1. Role & Technology Alignment (0 to 30)
    if not role_v.is_match:
        role_tech_pts = 0.0
    else:
        role_tech_pts = round(tech_v.relevance_score * 30.0, 1)

    # 2. Location Compatibility (0 to 20)
    if loc_v.status == "CONFIRMED_MATCH":
        loc_pts = 20.0
    elif loc_v.status == "REMOTE_CONFIRMED":
        loc_pts = 16.0
    elif loc_v.status == "LOCATION_UNCONFIRMED":
        loc_pts = 6.0
    else:
        loc_pts = 0.0

    # 3. Experience Compatibility (0 to 15)
    if exp_v.status == 'ELIGIBLE':
        sen_pts = 15.0
    elif exp_v.status == 'POSSIBLY_ELIGIBLE':
        sen_pts = 10.0
    elif exp_v.status == 'UNKNOWN':
        sen_pts = 5.0
    else:
        sen_pts = 0.0

    # 4. Required & Preferred Skills Overlap (0 to 35 total: 25 req, 10 pref)
    user_skills = {s.lower() for s in (cv_skills or set())}
    req_skills_raw = [s.strip().lower() for s in (job.required_skills or "").split(",") if s.strip()]
    pref_skills_raw = [s.strip().lower() for s in (job.preferred_skills or "").split(",") if s.strip()]

    matched_req = [s for s in req_skills_raw if s in user_skills]
    matched_pref = [s for s in pref_skills_raw if s in user_skills]

    req_coverage = (len(matched_req) / len(req_skills_raw)) if req_skills_raw else 1.0
    pref_coverage = (len(matched_pref) / len(pref_skills_raw)) if pref_skills_raw else 0.5

    req_pts = round(req_coverage * 25.0, 1)
    pref_pts = round(pref_coverage * 10.0, 1)

    overall_score = round(role_tech_pts + loc_pts + sen_pts + req_pts + pref_pts, 1)

    # Hard eligibility check:
    # Must be ACTIVE canonical status, location match, role match, experience match, tech match
    is_active = (canon_status == CanonicalJobStatus.ACTIVE)
    is_hard_pass = (
        is_active
        and loc_v.is_hard_pass
        and role_v.is_match
        and exp_v.is_hard_pass
        and tech_v.is_hard_pass
    )

    exclusion_reasons: list[str] = []
    if not is_active:
        exclusion_reasons.append(f"Position is not active (status: {canon_status.value}).")
    if not role_v.is_match:
        exclusion_reasons.append(role_v.explanation)
    if not loc_v.is_hard_pass:
        exclusion_reasons.append(loc_v.explanation)
    if not exp_v.is_hard_pass:
        exclusion_reasons.append(exp_v.explanation)
    if not tech_v.is_hard_pass:
        exclusion_reasons.append(tech_v.explanation)

    return {
        "overall_score": overall_score,
        "preliminary_relevance_score": overall_score,
        "is_hard_pass": is_hard_pass,
        "canonical_status": canon_status.value,
        "role_family": role_v.role_family,
        "role_is_match": role_v.is_match,
        "role_explanation": role_v.explanation,
        "location_verdict": loc_v.status,
        "seniority_verdict": exp_v.status,
        "experience_verdict": exp_v.status,
        "experience_snippet": exp_v.raw_text,
        "technology_category": tech_v.category,
        "role_tech_score": role_tech_pts,
        "location_score": loc_pts,
        "seniority_score": sen_pts,
        "required_skills_score": req_pts,
        "preferred_skills_score": pref_pts,
        "required_coverage": round(req_coverage, 2),
        "preferred_coverage": round(pref_coverage, 2),
        "matched_required_skills": matched_req,
        "matched_preferred_skills": matched_pref,
        "exclusion_reasons": exclusion_reasons,
    }


# -----------------------------------------------------------------------------
# 6. SearchResultList (Subclass of list with transparent search metadata)
# -----------------------------------------------------------------------------

class SearchResultList(list):
    """Subclass of list containing qualifying jobs along with transparent search audit metadata."""

    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        super().__init__(items or [])
        self.total_discovered: int = 0
        self.records_analyzed: int = 0
        self.matching_discovered: int = 0
        self.total_qualifying: int = len(items or [])
        self.qualifying_count: int = len(items or [])
        self.total_excluded: int = 0
        self.exclusion_reasons: dict[str, int] = {}
        self.near_matches: list[dict[str, Any]] = []
        self.historical_postings: list[dict[str, Any]] = []
        self.search_criteria: dict[str, Any] = {}
