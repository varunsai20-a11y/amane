"""Deterministic job posting requirement extractor and content hasher (Milestone 4A)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from amane.matching.models import ExtractedRequirement
from amane.storage.career_repository import JobPosting


def compute_job_matching_content_hash(job: JobPosting) -> str:
    """Compute a deterministic cryptographic hash of all matching-relevant job posting inputs.

    Covers:
    - title
    - description
    - required_skills (normalized)
    - preferred_skills (normalized)
    - min_cgpa
    - eligible_grad_years (normalized)
    - role_type
    - work_mode
    - location
    """
    def _parse_list(val: Any) -> list[str]:
        if isinstance(val, list):
            return sorted(str(x).strip().lower() for x in val if str(x).strip())
        if isinstance(val, str) and val.strip():
            try:
                parsed = json.loads(val)
                if isinstance(parsed, list):
                    return sorted(str(x).strip().lower() for x in parsed if str(x).strip())
            except Exception:
                pass
            return sorted(x.strip().lower() for x in val.split(",") if x.strip())
        return []

    data = {
        "title": (job.title or "").strip().lower(),
        "description": (job.description or "").strip(),
        "required_skills": _parse_list(job.required_skills),
        "preferred_skills": _parse_list(job.preferred_skills),
        "min_cgpa": float(job.min_cgpa) if job.min_cgpa is not None else None,
        "eligible_grad_years": _parse_list(job.eligible_grad_years),
        "role_type": (job.role_type or "").strip().lower(),
        "work_mode": (job.work_mode or "").strip().lower(),
        "location": (job.location or "").strip().lower(),
    }

    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# Common tech skill aliases & recognition patterns
COMMON_TECH_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(r"\bpython(?:3)?\b", re.IGNORECASE),
    "java": re.compile(r"\bjava\b(?!script)", re.IGNORECASE),
    "javascript": re.compile(r"\b(?:javascript|js|es6)\b", re.IGNORECASE),
    "typescript": re.compile(r"\btypescript|ts\b", re.IGNORECASE),
    "react": re.compile(r"\breact(?:\.?js)?\b", re.IGNORECASE),
    "node.js": re.compile(r"\bnode(?:\.?js)?\b", re.IGNORECASE),
    "sql": re.compile(r"\bsql\b", re.IGNORECASE),
    "postgresql": re.compile(r"\bpostgre(?:sql)?\b", re.IGNORECASE),
    "mongodb": re.compile(r"\bmongo(?:db)?\b", re.IGNORECASE),
    "flask": re.compile(r"\bflask\b", re.IGNORECASE),
    "fastapi": re.compile(r"\bfastapi\b", re.IGNORECASE),
    "django": re.compile(r"\bdjango\b", re.IGNORECASE),
    "rest apis": re.compile(r"\b(?:rest(?:ful)?\s*apis?|rest\s*services?)\b", re.IGNORECASE),
    "docker": re.compile(r"\bdocker\b", re.IGNORECASE),
    "kubernetes": re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),
    "git": re.compile(r"\bgit(?:hub)?\b", re.IGNORECASE),
    "linux": re.compile(r"\blinux|unix\b", re.IGNORECASE),
    "machine learning": re.compile(r"\b(?:machine\s*learning|ml)\b", re.IGNORECASE),
    "deep learning": re.compile(r"\b(?:deep\s*learning|dl)\b", re.IGNORECASE),
    "data engineering": re.compile(r"\bdata\s*engineering\b", re.IGNORECASE),
    "c++": re.compile(r"\bc\+\+\b", re.IGNORECASE),
    "c": re.compile(
        r"\b(?:c\s+programming|c\s+language|ansi\s+c|c\s*/\s*c\+\+|c\+\+\s*/\s*c)\b|"
        r"(?:\b(?:c\+\+|java|python|rust|golang|go|c#)\s*(?:/|,|\band\b|\bor\b)\s*C\b)|"
        r"\bC\b(?=\s*(?:/|,|\band\b|\bor\b)\s*(?:c\+\+|java|python|rust|golang|go|c#))",
        re.IGNORECASE,
    ),
    "go": re.compile(
        r"\b(?:golang|go\s+programming|go\s+language)\b|"
        r"(?:\b(?:c\+\+|java|python|rust|c)\s*(?:/|,|\band\b|\bor\b)\s*Go\b)|"
        r"\bGo\b(?=\s*(?:/|,|\band\b|\bor\b)\s*(?:c\+\+|java|python|rust|c\b))",
        re.IGNORECASE,
    ),
    "aws": re.compile(r"\baws|amazon\s*web\s*services\b", re.IGNORECASE),
}

DEGREE_PATTERN = re.compile(
    r"\b(B\.?Tech|B\.?E\.?|M\.?Tech|B\.?S\.?|M\.?S\.?|B\.?Sc|M\.?Sc|BCA|MCA)\b",
    re.IGNORECASE,
)
GRAD_YEAR_PATTERN = re.compile(r"\b(202[0-9])\b")
CGPA_PATTERN = re.compile(r"\b([0-9]\.[0-9]+)\s*(?:cgpa|gpa|\/10)", re.IGNORECASE)


class RequirementExtractor:
    """Deterministically extracts structured requirements and responsibilities from a JobPosting."""

    def extract(self, job: JobPosting) -> tuple[list[ExtractedRequirement], list[ExtractedRequirement]]:
        """Extract requirements and responsibilities.

        Returns:
            tuple of (technical_and_eligibility_requirements, role_responsibilities)
        """
        requirements: list[ExtractedRequirement] = []
        responsibilities: list[ExtractedRequirement] = []
        seen_names: set[str] = set()

        # Helper to parse list safely
        def _get_list(raw: Any) -> list[str]:
            if isinstance(raw, list):
                return [str(x).strip() for x in raw if str(x).strip()]
            if isinstance(raw, str) and raw.strip():
                try:
                    p = json.loads(raw)
                    if isinstance(p, list):
                        return [str(x).strip() for x in p if str(x).strip()]
                except Exception:
                    pass
                return [x.strip() for x in raw.split(",") if x.strip()]
            return []

        # 1. Hard Eligibility from structured fields
        if job.min_cgpa is not None:
            requirements.append(
                ExtractedRequirement(
                    id="elig_cgpa",
                    name="Minimum CGPA",
                    category="ELIGIBILITY",
                    raw_text=f"Minimum CGPA: {job.min_cgpa}",
                    source_snippet=f"CGPA Cutoff: {job.min_cgpa}",
                    is_mandatory=True,
                    weight=1.5,
                )
            )

        grad_years = _get_list(job.eligible_grad_years)
        if grad_years:
            requirements.append(
                ExtractedRequirement(
                    id="elig_grad_year",
                    name="Eligible Graduation Year",
                    category="ELIGIBILITY",
                    raw_text=f"Graduation Year: {', '.join(grad_years)}",
                    source_snippet=f"Eligible batches: {', '.join(grad_years)}",
                    is_mandatory=True,
                    weight=1.5,
                )
            )

        # 2. Structured Skills with Canonical Deduplication (v2.0.0)
        from amane.matching.matcher import SKILL_CANONICAL_ALIASES
        alias_to_canon = {}
        for canon, aliases in SKILL_CANONICAL_ALIASES.items():
            for al in aliases:
                alias_to_canon[al.lower()] = canon

        def _to_canonical(name: str) -> str:
            n = name.strip().lower()
            return alias_to_canon.get(n, n)

        seen_canonicals: set[str] = set()

        req_skills = _get_list(job.required_skills)
        for s in req_skills:
            norm_name = s.strip().title()
            canon = _to_canonical(norm_name)
            if canon not in seen_canonicals:
                seen_canonicals.add(canon)
                seen_names.add(norm_name.lower())
                requirements.append(
                    ExtractedRequirement(
                        id=f"req_skill_{len(requirements)+1}",
                        name=norm_name,
                        category="REQUIRED",
                        raw_text=s,
                        source_snippet=f"Required skill: {s}",
                        is_mandatory=True,
                        weight=1.0,
                    )
                )

        pref_skills = _get_list(job.preferred_skills)
        for s in pref_skills:
            norm_name = s.strip().title()
            canon = _to_canonical(norm_name)
            if canon not in seen_canonicals:
                seen_canonicals.add(canon)
                seen_names.add(norm_name.lower())
                requirements.append(
                    ExtractedRequirement(
                        id=f"pref_skill_{len(requirements)+1}",
                        name=norm_name,
                        category="PREFERRED",
                        raw_text=s,
                        source_snippet=f"Preferred skill: {s}",
                        is_mandatory=False,
                        weight=0.5,
                    )
                )

        # 3. Parse Description Text for additional requirements and responsibilities
        desc = (job.description or "").strip()
        if desc:
            lines = desc.splitlines()
            current_section = "GENERAL"  # GENERAL, REQUIREMENTS, PREFERRED, RESPONSIBILITIES
            line_records: list[tuple[str, str]] = []

            for line in lines:
                clean_line = line.strip()
                if not clean_line:
                    continue

                line_lower = clean_line.lower()
                # Section heading detection
                if any(h in line_lower for h in ("requirements", "must have", "qualifications", "what you need", "what we look for", "minimum qualifications", "basic qualifications")):
                    current_section = "REQUIREMENTS"
                    continue
                elif any(h in line_lower for h in ("preferred", "nice to have", "bonus", "plus", "desired qualifications", "preferred qualifications")):
                    current_section = "PREFERRED"
                    continue
                elif any(h in line_lower for h in ("responsibilities", "what you will do", "duties", "day to day", "role overview", "about the role")):
                    current_section = "RESPONSIBILITIES"
                    continue

                line_records.append((clean_line, current_section))

                # Bullet points / responsibility lines
                if current_section == "RESPONSIBILITIES" and (clean_line.startswith(("-", "•", "*", "1.", "2.", "3.", "4.", "5.")) or len(clean_line) > 30):
                    resp_text = clean_line.lstrip("-•* 0123456789.").strip()
                    if len(resp_text) >= 15:
                        responsibilities.append(
                            ExtractedRequirement(
                                id=f"resp_{len(responsibilities)+1}",
                                name=resp_text[:50] + ("..." if len(resp_text) > 50 else ""),
                                category="RESPONSIBILITY",
                                raw_text=resp_text,
                                source_snippet=resp_text[:100],
                                is_mandatory=False,
                                weight=0.0,  # Excluded from numerical score
                            )
                        )

            # Look for common tech skills in description if not already added
            for skill_key, pattern in COMMON_TECH_PATTERNS.items():
                canon_k = _to_canonical(skill_key)
                if skill_key not in seen_names and canon_k not in seen_canonicals:
                    found_sec: str | None = None
                    best_match_snippet: str | None = None
                    best_raw: str | None = None

                    # Check line records to determine section context
                    for cl, sec in line_records:
                        m = pattern.search(cl)
                        if m:
                            if sec == "REQUIREMENTS":
                                found_sec = "REQUIREMENTS"
                                best_match_snippet = cl
                                best_raw = m.group(0)
                                break
                            elif sec == "PREFERRED" and found_sec != "REQUIREMENTS":
                                found_sec = "PREFERRED"
                                best_match_snippet = cl
                                best_raw = m.group(0)
                            elif found_sec is None:
                                found_sec = sec
                                best_match_snippet = cl
                                best_raw = m.group(0)

                    # Fallback search across full description if not captured in line loop
                    if not found_sec:
                        m_desc = pattern.search(desc)
                        if m_desc:
                            found_sec = "GENERAL"
                            best_raw = m_desc.group(0)
                            start = max(0, m_desc.start() - 25)
                            end = min(len(desc), m_desc.end() + 25)
                            best_match_snippet = desc[start:end].replace("\n", " ").strip()

                    if found_sec and best_raw and best_match_snippet:
                        seen_names.add(skill_key)
                        seen_canonicals.add(canon_k)
                        if found_sec == "REQUIREMENTS":
                            cat = "REQUIRED"
                            is_mand = True
                            w = 1.0
                        else:  # PREFERRED or GENERAL/INCIDENTAL
                            cat = "PREFERRED"
                            is_mand = False
                            w = 0.5

                        requirements.append(
                            ExtractedRequirement(
                                id=f"text_skill_{len(requirements)+1}",
                                name=skill_key.title(),
                                category=cat,
                                raw_text=best_raw,
                                source_snippet=f"...{best_match_snippet}...",
                                is_mandatory=is_mand,
                                weight=w,
                            )
                        )

            # Degree check in description if not in eligibility
            if not any(r.id == "elig_degree" for r in requirements):
                deg_match = DEGREE_PATTERN.search(desc)
                if deg_match:
                    requirements.append(
                        ExtractedRequirement(
                            id="elig_degree",
                            name=f"Degree ({deg_match.group(0).upper()})",
                            category="ELIGIBILITY",
                            raw_text=deg_match.group(0),
                            source_snippet=f"Degree requirement: {deg_match.group(0)}",
                            is_mandatory=True,
                            weight=1.5,
                        )
                    )

        return requirements, responsibilities
