"""Deterministic regex and heuristic profile extractor for candidate resumes.

Extracts core candidate facts from resume text and attaches granular provenance.
Unknown fields remain None or empty list with confidence 0.0. Never fabricates facts.
"""

from __future__ import annotations

import re
from typing import Any

from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField, get_utc_now_iso

# Common tech skills taxonomy for deterministic matching
TECH_SKILLS = [
    # Languages
    "Python", "Java", "C++", "C#", "C", "Go", "Golang", "Rust", "JavaScript",
    "TypeScript", "Kotlin", "Swift", "PHP", "Ruby", "R", "SQL", "HTML", "CSS", "Bash",
    # Frameworks & Libraries
    "React", "React Native", "Node.js", "Node", "Express", "Flask", "Django",
    "FastAPI", "Spring Boot", "Spring", "Next.js", "Vue.js", "Angular", "Tailwind CSS",
    "Pandas", "NumPy", "Scikit-Learn", "PyTorch", "TensorFlow", "Keras",
    # Databases & Storage
    "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "Elasticsearch", "DynamoDB",
    # Tools & Platforms
    "Git", "GitHub", "GitLab", "Docker", "Kubernetes", "Linux", "AWS", "Azure",
    "GCP", "REST APIs", "GraphQL", "CI/CD", "Jira", "Postman",
]

# Section header detection patterns
SECTION_PATTERNS = {
    "education": re.compile(r"^(?:education|academic qualifications|academics)\b", re.IGNORECASE),
    "experience": re.compile(r"^(?:work experience|professional experience|experience|employment history)\b", re.IGNORECASE),
    "internships": re.compile(r"^(?:internships|internship experience)\b", re.IGNORECASE),
    "projects": re.compile(r"^(?:projects|academic projects|key projects|personal projects)\b", re.IGNORECASE),
    "certifications": re.compile(r"^(?:certifications|licenses & certifications|certificates)\b", re.IGNORECASE),
    "achievements": re.compile(r"^(?:achievements|honors & awards|awards|accomplishments)\b", re.IGNORECASE),
    "skills": re.compile(r"^(?:technical skills|skills|technologies|core competencies)\b", re.IGNORECASE),
}

# Regex patterns for contact and academic metrics
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}\b|\b[6789]\d{9}\b")
LINKEDIN_REGEX = re.compile(r"https?://(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+", re.IGNORECASE)
GITHUB_REGEX = re.compile(r"https?://(?:www\.)?github\.com/[A-Za-z0-9_-]+", re.IGNORECASE)
PORTFOLIO_REGEX = re.compile(r"https?://(?:www\.)?[A-Za-z0-9.-]+\.(?:io|dev|me|tech|app|in|com)(?:/[^\s]*)?", re.IGNORECASE)

CGPA_REGEX = re.compile(
    r"(?:cgpa|gpa|cpi)[:\s]*([0-9]\.[0-9]{1,2}(?:\s*/\s*10)?|[0-9]\.[0-9]{1,2})|\b([0-9]\.[0-9]{1,2})\s*/\s*10\b",
    re.IGNORECASE,
)
GRAD_YEAR_REGEX = re.compile(r"\b(202[0-9]|2030)\b")

DEGREE_PATTERNS = [
    (re.compile(r"\bB\.?Tech\b|\bBachelor of Technology\b", re.IGNORECASE), "B.Tech"),
    (re.compile(r"\bB\.?E\.?\b|\bBachelor of Engineering\b", re.IGNORECASE), "B.E."),
    (re.compile(r"\bM\.?Tech\b|\bMaster of Technology\b", re.IGNORECASE), "M.Tech"),
    (re.compile(r"\bB\.?S\.?\b|\bBachelor of Science\b|\bB\.?Sc\b", re.IGNORECASE), "B.S."),
    (re.compile(r"\bM\.?S\.?\b|\bMaster of Science\b|\bM\.?Sc\b", re.IGNORECASE), "M.S."),
    (re.compile(r"\bBCA\b|\bBachelor of Computer Applications\b", re.IGNORECASE), "BCA"),
    (re.compile(r"\bMCA\b|\bMaster of Computer Applications\b", re.IGNORECASE), "MCA"),
]

BRANCH_PATTERNS = [
    (re.compile(r"\b(?:AI\s*(?:and|&)\s*Data Engineering|Artificial Intelligence\s*(?:and|&)\s*Data Engineering)\b", re.IGNORECASE), "AI and Data Engineering"),
    (re.compile(r"\b(?:Computer Science\s*(?:and|&)\s*Engineering|CSE|Computer Science)\b", re.IGNORECASE), "Computer Science and Engineering"),
    (re.compile(r"\b(?:Artificial Intelligence|AI)\b", re.IGNORECASE), "Artificial Intelligence"),
    (re.compile(r"\b(?:Data Science|Data Engineering)\b", re.IGNORECASE), "Data Science"),
    (re.compile(r"\b(?:Information Technology|IT)\b", re.IGNORECASE), "Information Technology"),
    (re.compile(r"\b(?:Electronics\s*(?:and|&)\s*Communication|ECE)\b", re.IGNORECASE), "Electronics and Communication Engineering"),
]


def _extract_sections(text: str) -> dict[str, list[str]]:
    """Segment resume lines into detected functional sections."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sections: dict[str, list[str]] = {"header": []}
    current_section = "header"

    for line in lines:
        matched_section: str | None = None
        for sec_name, pattern in SECTION_PATTERNS.items():
            if pattern.match(line):
                matched_section = sec_name
                break

        if matched_section is not None:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(line)

    return sections


def extract_candidate_profile(text: str, cv_id: str) -> CandidateProfile:
    """Extract structured candidate profile fields from plain resume text.

    Attaches provenance to every field. Never fabricates missing values.
    """
    profile = CandidateProfile(cv_id=cv_id)
    sections = _extract_sections(text)
    header_lines = sections.get("header", [])

    # 1. Name detection (top of document, before any section headers)
    name_val: str | None = None
    for line in header_lines[:5]:
        clean = line.strip()
        # Avoid lines with email, phone, or generic words
        if "@" in clean or any(c.isdigit() for c in clean):
            continue
        if clean.upper() in ("CURRICULUM VITAE", "RESUME", "CV", "BIO-DATA"):
            continue
        words = clean.split()
        if 2 <= len(words) <= 4 and all(w.isalpha() or "." in w for w in words):
            name_val = clean
            break

    if name_val:
        profile.name = ProfileField(
            value=name_val,
            provenance=FieldProvenance(
                source_cv_id=cv_id,
                extraction_source="heuristic_parser",
                confidence=0.85,
                user_verified=False,
            ),
        )

    # 2. Email detection
    email_match = EMAIL_REGEX.search(text)
    if email_match:
        profile.email = ProfileField(
            value=email_match.group(0),
            provenance=FieldProvenance(
                source_cv_id=cv_id,
                extraction_source="heuristic_parser",
                confidence=0.98,
                user_verified=False,
            ),
        )

    # 3. Phone detection
    phone_match = PHONE_REGEX.search(text)
    if phone_match:
        raw_phone = phone_match.group(0).strip()
        profile.phone = ProfileField(
            value=raw_phone,
            provenance=FieldProvenance(
                source_cv_id=cv_id,
                extraction_source="heuristic_parser",
                confidence=0.90,
                user_verified=False,
            ),
        )

    # 4. URLs
    github_match = GITHUB_REGEX.search(text)
    if github_match:
        profile.github_url = ProfileField(
            value=github_match.group(0),
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.98),
        )

    linkedin_match = LINKEDIN_REGEX.search(text)
    if linkedin_match:
        profile.linkedin_url = ProfileField(
            value=linkedin_match.group(0),
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.98),
        )

    # Portfolio URL (excluding linkedin and github)
    all_urls = PORTFOLIO_REGEX.findall(text)
    for u in all_urls:
        if "linkedin.com" not in u.lower() and "github.com" not in u.lower():
            profile.portfolio_url = ProfileField(
                value=u,
                provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.85),
            )
            break

    # 5. Degree & Branch
    for deg_pat, deg_name in DEGREE_PATTERNS:
        if deg_pat.search(text):
            profile.degree = ProfileField(
                value=deg_name,
                provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.90),
            )
            break

    for branch_pat, branch_name in BRANCH_PATTERNS:
        if branch_pat.search(text):
            profile.branch = ProfileField(
                value=branch_name,
                provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.90),
            )
            break

    # 6. Graduation Year
    edu_text = " ".join(sections.get("education", []) + header_lines)
    grad_matches = GRAD_YEAR_REGEX.findall(edu_text)
    if grad_matches:
        # Choose the latest year found in education context (e.g. 2027)
        years = sorted([int(y) for y in grad_matches])
        profile.graduation_year = ProfileField(
            value=years[-1],
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.85),
        )

    # 7. CGPA
    cgpa_match = CGPA_REGEX.search(text)
    if cgpa_match:
        raw_val = cgpa_match.group(1) or cgpa_match.group(2)
        if raw_val:
            clean_cgpa = raw_val.split("/")[0].strip()
            try:
                cgpa_float = float(clean_cgpa)
                if 0.0 <= cgpa_float <= 10.0:
                    profile.cgpa = ProfileField(
                        value=cgpa_float,
                        provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.95),
                    )
            except ValueError:
                pass

    # 8. Skills
    detected_skills: list[str] = []
    text_lower = text.lower()
    for skill in TECH_SKILLS:
        # Word boundary match
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text_lower):
            detected_skills.append(skill)

    if detected_skills:
        profile.skills = ProfileField(
            value=sorted(list(set(detected_skills))),
            provenance=FieldProvenance(
                source_cv_id=cv_id,
                confidence=0.92,
            ),
        )

    # 9. Structured sections (Education, Projects, Experience, Internships, Certifications, Achievements)
    if "education" in sections and sections["education"]:
        edu_entries = [{"entry": line} for line in sections["education"]]
        profile.education = ProfileField(
            value=edu_entries,
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    if "projects" in sections and sections["projects"]:
        proj_entries = [{"entry": line} for line in sections["projects"]]
        profile.projects = ProfileField(
            value=proj_entries,
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    if "experience" in sections and sections["experience"]:
        exp_entries = [{"entry": line} for line in sections["experience"]]
        profile.work_experience = ProfileField(
            value=exp_entries,
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    if "internships" in sections and sections["internships"]:
        intern_entries = [{"entry": line} for line in sections["internships"]]
        profile.internships = ProfileField(
            value=intern_entries,
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    if "certifications" in sections and sections["certifications"]:
        profile.certifications = ProfileField(
            value=sections["certifications"],
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    if "achievements" in sections and sections["achievements"]:
        profile.achievements = ProfileField(
            value=sections["achievements"],
            provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.80),
        )

    # Target job preferences only when explicitly supplied (remains empty)
    profile.target_job_preferences = ProfileField(
        value={},
        provenance=FieldProvenance(source_cv_id=cv_id, confidence=0.0),
    )

    return profile
