"""Deterministic matcher evaluating requirements against decrypted candidate profiles (Milestone 4A)."""

from __future__ import annotations

import re
from typing import Any

from amane.matching.models import (
    EligibilityEvaluation,
    ExtractedRequirement,
    RequirementMatch,
    SeniorityEvaluation,
)
from amane.matching.seniority import SeniorityClassifier
from amane.vault.models import CandidateProfile

# Normalized exact aliases (canonical form -> set of equivalent spellings)
SKILL_CANONICAL_ALIASES: dict[str, set[str]] = {
    "python": {"python", "python3", "python 3", "py"},
    "java": {"java", "core java"},
    "javascript": {"javascript", "js", "ecmascript", "es6"},
    "typescript": {"typescript", "ts"},
    "react": {"react", "react.js", "reactjs"},
    "node.js": {"node.js", "nodejs", "node"},
    "sql": {"sql", "structured query language"},
    "postgresql": {"postgresql", "postgres", "psql"},
    "mongodb": {"mongodb", "mongo"},
    "flask": {"flask"},
    "fastapi": {"fastapi"},
    "django": {"django"},
    "rest apis": {"rest apis", "rest api", "restful apis", "restful api", "rest", "web apis"},
    "docker": {"docker"},
    "kubernetes": {"kubernetes", "k8s"},
    "git": {"git", "github", "git/github"},
    "linux": {"linux", "unix", "ubuntu"},
    "machine learning": {"machine learning", "ml"},
    "deep learning": {"deep learning", "dl"},
    "data engineering": {"data engineering", "data pipelines"},
    "c++": {"c++", "cpp"},
    "c": {"c"},
    "aws": {"aws", "amazon web services"},
}

# Explicit, defensible partial skill mappings
# (Candidate Skill -> Requirement Target, Rationale, Score Multiplier)
DEFENSIBLE_PARTIAL_MAPPINGS: dict[str, list[tuple[str, str, float]]] = {
    "typescript": [
        ("javascript", "TypeScript is a strict syntactical superset of JavaScript, demonstrating core JS competency.", 0.5),
    ],
    "c++": [
        ("c", "C++ is largely backwards-compatible with C, demonstrating low-level systems programming and memory management principles.", 0.5),
    ],
    "flask": [
        ("rest apis", "Flask micro-framework demonstrates HTTP REST API route architecture and request serialization.", 0.5),
    ],
    "fastapi": [
        ("rest apis", "FastAPI framework demonstrates modern async OpenAPI/REST specification and serialization.", 0.5),
    ],
    "pytorch": [
        ("machine learning", "PyTorch deep learning framework demonstrates core ML tensors, modeling, and gradient training.", 0.5),
    ],
    "tensorflow": [
        ("machine learning", "TensorFlow framework demonstrates core ML modeling, loss functions, and optimization.", 0.5),
    ],
    "docker": [
        ("containerization", "Docker is the industry reference standard container engine and image format.", 0.5),
    ],
    "postgresql": [
        ("sql", "PostgreSQL demonstrates relational SQL schema design and query optimization.", 0.5),
    ],
}



# Contextual Evidence Inspection Patterns (Milestone 4C)
API_CONTEXT_PATTERN = re.compile(
    r"\b(?:apis?|endpoints?|routes?|routing|http|crud|restful|requests?|microservices?|fastapi|flask)\b",
    re.IGNORECASE,
)
DATA_PIPELINE_CONTEXT_PATTERN = re.compile(
    r"\b(?:pipelines?|etl|time-series|streaming|batch|warehouse|datasets?|analytics|data\s+processing)\b",
    re.IGNORECASE,
)
ML_CONTEXT_PATTERN = re.compile(
    r"\b(?:predictive|nlp|lstm|xgboost|models?|modeling|inference|training|features?|deep\s+learning)\b",
    re.IGNORECASE,
)

class DeterministicMatcher:
    """Deterministically compares extracted job requirements against candidate facts."""

    def __init__(self) -> None:
        # Build inverted lookup for canonical aliases
        self._alias_to_canonical: dict[str, str] = {}
        for canonical, aliases in SKILL_CANONICAL_ALIASES.items():
            for alias in aliases:
                self._alias_to_canonical[alias.lower()] = canonical

    def _inspect_projects_for_context(
        self, projects: list[Any], pattern: re.Pattern[str]
    ) -> tuple[bool, str | None]:
        """Scan candidate project entries, technologies, and descriptions for contextual terms."""
        for p in projects:
            if not p:
                continue
            if isinstance(p, dict):
                p_title = p.get("title") or "Personal Project"
                desc = p.get("description", "")
                entry = p.get("entry", "")
                techs = " ".join(str(t) for t in p.get("technologies", []))
                text_to_scan = f"{desc} {entry} {techs}"
                if pattern.search(text_to_scan):
                    return True, p_title
            elif isinstance(p, str):
                if pattern.search(p):
                    return True, "Personal Project"
        return False, None

    def _canonicalize_skill(self, skill_name: str) -> str:
        s = skill_name.strip().lower()
        return self._alias_to_canonical.get(s, s)

    def match_all(
        self,
        requirements: list[ExtractedRequirement],
        responsibilities: list[ExtractedRequirement],
        profile: CandidateProfile,
        job: JobPosting | None = None,
    ) -> tuple[list[RequirementMatch], list[RequirementMatch], EligibilityEvaluation, SeniorityEvaluation]:
        """Evaluate technical requirements, responsibilities, and eligibility."""
        req_matches: list[RequirementMatch] = []
        elig_checks: list[dict[str, Any]] = []

        # 1. Match technical and eligibility requirements
        for req in requirements:
            if req.category == "ELIGIBILITY":
                match_res, check_data = self._match_eligibility_requirement(req, profile)
                req_matches.append(match_res)
                if check_data:
                    elig_checks.append(check_data)
            else:
                match_res = self._match_skill_requirement(req, profile)
                req_matches.append(match_res)

        # 2. Evaluate overall eligibility verdict
        eligibility = self._synthesize_eligibility(elig_checks)

        # 3. Match responsibilities separately (excluded from numerical score)
        resp_matches: list[RequirementMatch] = []
        for resp in responsibilities:
            resp_match = self._match_responsibility(resp, profile)
            resp_matches.append(resp_match)

        # 4. Seniority Evaluation (Milestone 4C)
        if job is not None:
            seniority = SeniorityClassifier.evaluate(job, profile)
        else:
            seniority = SeniorityClassifier.evaluate(
                JobPosting(
                    id="mock",
                    title="Software Engineer",
                    location="Remote",
                    source_platform="none",
                    source_url="http://mock",
                    discovered_at="",
                ),
                profile,
            )

        return req_matches, resp_matches, eligibility, seniority

    def _match_skill_requirement(
        self, req: ExtractedRequirement, profile: CandidateProfile
    ) -> RequirementMatch:
        """Evaluate a required or preferred skill requirement against candidate facts."""
        target_canonical = self._canonicalize_skill(req.name)
        candidate_skills = profile.skills.value or []
        prov = profile.skills.provenance
        is_user_verified = prov.user_verified or (prov.extraction_source == "user_correction")

        # Normalize candidate skills
        candidate_canonical_map: dict[str, str] = {}
        for s in candidate_skills:
            clean_s = s.strip()
            if clean_s:
                candidate_canonical_map[self._canonicalize_skill(clean_s)] = clean_s

        # 1. Exact match via canonical aliases
        if target_canonical in candidate_canonical_map:
            original_cand_skill = candidate_canonical_map[target_canonical]
            conf = 1.0 if is_user_verified else max(prov.confidence, 0.9)
            return RequirementMatch(
                requirement=req,
                status="MATCH",
                candidate_evidence=f"Skill: {original_cand_skill}",
                evidence_source=prov.extraction_source,
                confidence=conf,
                explanation=f"Exact match on CV skill '{original_cand_skill}'.",
            )

        # Also check project technologies
        cand_projects = profile.projects.value or []
        for p in cand_projects:
            p_techs = p.get("technologies", []) if isinstance(p, dict) else []
            for t in p_techs:
                if self._canonicalize_skill(str(t)) == target_canonical:
                    p_title = p.get("title", "Project")
                    return RequirementMatch(
                        requirement=req,
                        status="MATCH",
                        candidate_evidence=f"Project '{p_title}' uses {t}",
                        evidence_source="projects",
                        confidence=0.85,
                        explanation=f"Demonstrated in CV project '{p_title}'.",
                    )

        # 2. Contextual & Defensible Partial Matches (Milestone 4C)
        cand_projects = profile.projects.value or []

        # A. Contextual REST APIs
        if target_canonical == "rest apis":
            if "flask" in candidate_canonical_map or "fastapi" in candidate_canonical_map:
                source_framework = candidate_canonical_map.get("fastapi") or candidate_canonical_map.get("flask")
                has_api_ctx, p_title = self._inspect_projects_for_context(cand_projects, API_CONTEXT_PATTERN)
                if has_api_ctx:
                    return RequirementMatch(
                        requirement=req,
                        status="PARTIAL_MATCH",
                        candidate_evidence=f"Personal Project '{p_title}' implements REST APIs using {source_framework}",
                        evidence_source="academic_or_personal_project",
                        confidence=0.7,
                        explanation=f"Contextual partial match: Candidate implemented API routes/endpoints in project '{p_title}' using {source_framework}.",
                    )
                else:
                    return RequirementMatch(
                        requirement=req,
                        status="MISSING",
                        candidate_evidence=None,
                        evidence_source=None,
                        confidence=0.0,
                        explanation=f"Skill '{source_framework}' is listed in CV, but projects lack corroborating REST API implementation evidence (routes, endpoints, CRUD).",
                    )

        # B. Contextual Data Engineering
        if target_canonical == "data engineering":
            core_data_skills = {"python", "sql", "postgresql", "mysql", "mongodb", "pandas", "spark", "hadoop", "kafka"}
            matched_data = [s for s in core_data_skills if s in candidate_canonical_map]
            if len(matched_data) >= 2:
                has_pipe_ctx, p_title = self._inspect_projects_for_context(cand_projects, DATA_PIPELINE_CONTEXT_PATTERN)
                if has_pipe_ctx:
                    tech_labels = [candidate_canonical_map[k] for k in matched_data[:3]]
                    return RequirementMatch(
                        requirement=req,
                        status="PARTIAL_MATCH",
                        candidate_evidence=f"Personal Project '{p_title}' demonstrates data engineering pipelines combining {', '.join(tech_labels)}",
                        evidence_source="academic_or_personal_project",
                        confidence=0.7,
                        explanation=f"Contextual partial match: Candidate built data pipelines in project '{p_title}' combining {', '.join(tech_labels)}.",
                    )
                else:
                    tech_labels = [candidate_canonical_map[k] for k in matched_data[:3]]
                    return RequirementMatch(
                        requirement=req,
                        status="MISSING",
                        candidate_evidence=None,
                        evidence_source=None,
                        confidence=0.0,
                        explanation=f"Candidate lists data tools ({', '.join(tech_labels)}), but projects lack corroborating data pipeline/ETL context.",
                    )

        # C. Defensible Partial Mappings (TypeScript -> JS, C++ -> C, etc.)
        for cand_canonical, orig_cand_skill in candidate_canonical_map.items():
            mappings = DEFENSIBLE_PARTIAL_MAPPINGS.get(cand_canonical, [])
            for target_skill, rationale, mult in mappings:
                if target_skill == target_canonical:
                    # Ignore Flask/FastAPI -> REST APIs here because it was handled contextually above
                    if target_skill == "rest apis" and cand_canonical in ("flask", "fastapi"):
                        continue
                    return RequirementMatch(
                        requirement=req,
                        status="PARTIAL_MATCH",
                        candidate_evidence=f"Partial competency from skill: {orig_cand_skill}",
                        evidence_source="cv_skill_tag",
                        confidence=0.7,
                        explanation=f"Defensible partial match: {rationale}",
                    )

        # 3. Missing vs Unknown
        # If candidate has an active skill list, it is confirmed MISSING from CV
        if candidate_skills:
            return RequirementMatch(
                requirement=req,
                status="MISSING",
                candidate_evidence=None,
                evidence_source=None,
                confidence=0.0,
                explanation=f"Skill '{req.name}' is unmentioned in CV; missing from documented profile.",
            )
        else:
            # If candidate skills list is empty / unextracted, it's UNKNOWN
            return RequirementMatch(
                requirement=req,
                status="UNKNOWN",
                candidate_evidence=None,
                evidence_source=None,
                confidence=0.0,
                explanation="Candidate skills list is empty or unstated; requirement cannot be evaluated.",
            )

    def _match_eligibility_requirement(
        self, req: ExtractedRequirement, profile: CandidateProfile
    ) -> tuple[RequirementMatch, dict[str, Any] | None]:
        """Evaluate hard eligibility criteria with strict UNCERTAIN handling for unknown facts."""
        req_id = req.id.lower()

        # A. Minimum CGPA
        if "cgpa" in req_id:
            cand_cgpa = profile.cgpa.value
            # Extract cutoff from requirement text
            cgpa_match = re.search(r"(\d+\.\d+)", req.raw_text)
            cutoff = float(cgpa_match.group(1)) if cgpa_match else None

            if cutoff is None:
                match_res = RequirementMatch(
                    requirement=req,
                    status="UNKNOWN",
                    explanation="Cutoff threshold unspecified in job posting.",
                )
                check = {"criterion": "CGPA", "status": "UNCERTAIN", "explanation": "Cutoff threshold unspecified in posting."}
                return match_res, check

            if cand_cgpa is None:
                # Refinement 4: Unknown candidate fact must produce UNCERTAIN, never an assumed pass or failure
                match_res = RequirementMatch(
                    requirement=req,
                    status="UNKNOWN",
                    candidate_evidence=None,
                    explanation="Candidate CGPA is unstated in CV; eligibility cannot be confirmed or rejected.",
                )
                check = {
                    "criterion": "CGPA",
                    "required_value": cutoff,
                    "candidate_value": None,
                    "status": "UNCERTAIN",
                    "explanation": f"Candidate CGPA is unstated; required cutoff is {cutoff}.",
                }
                return match_res, check

            if cand_cgpa >= cutoff:
                match_res = RequirementMatch(
                    requirement=req,
                    status="MATCH",
                    candidate_evidence=f"CGPA: {cand_cgpa}",
                    confidence=profile.cgpa.provenance.confidence or 1.0,
                    explanation=f"Candidate CGPA ({cand_cgpa}) meets or exceeds required cutoff ({cutoff}).",
                )
                check = {
                    "criterion": "CGPA",
                    "required_value": cutoff,
                    "candidate_value": cand_cgpa,
                    "status": "ELIGIBLE",
                    "explanation": f"Candidate CGPA ({cand_cgpa}) meets or exceeds cutoff ({cutoff}).",
                }
                return match_res, check
            else:
                match_res = RequirementMatch(
                    requirement=req,
                    status="MISSING",
                    candidate_evidence=f"CGPA: {cand_cgpa}",
                    explanation=f"Candidate CGPA ({cand_cgpa}) is below required cutoff ({cutoff}).",
                )
                check = {
                    "criterion": "CGPA",
                    "required_value": cutoff,
                    "candidate_value": cand_cgpa,
                    "status": "INELIGIBLE",
                    "explanation": f"Candidate CGPA ({cand_cgpa}) fails cutoff ({cutoff}).",
                }
                return match_res, check

        # B. Graduation Year
        if "grad_year" in req_id:
            cand_year = profile.graduation_year.value
            years = [int(y) for y in re.findall(r"\b(202[0-9])\b", req.raw_text)]

            if not years:
                return RequirementMatch(requirement=req, status="UNKNOWN", explanation="Target graduation batches unspecified."), {
                    "criterion": "Graduation Year",
                    "status": "UNCERTAIN",
                    "explanation": "Target batches unspecified in posting.",
                }

            if cand_year is None:
                # Refinement 4: Unknown graduation year -> UNCERTAIN
                return RequirementMatch(
                    requirement=req,
                    status="UNKNOWN",
                    explanation="Candidate graduation year is unstated in CV; batch eligibility cannot be evaluated.",
                ), {
                    "criterion": "Graduation Year",
                    "required_value": years,
                    "candidate_value": None,
                    "status": "UNCERTAIN",
                    "explanation": f"Candidate graduation year is unstated; required batches: {years}.",
                }

            if cand_year in years:
                return RequirementMatch(
                    requirement=req,
                    status="MATCH",
                    candidate_evidence=f"Graduation Year: {cand_year}",
                    confidence=profile.graduation_year.provenance.confidence or 1.0,
                    explanation=f"Candidate graduation year ({cand_year}) matches eligible batch ({years}).",
                ), {
                    "criterion": "Graduation Year",
                    "required_value": years,
                    "candidate_value": cand_year,
                    "status": "ELIGIBLE",
                    "explanation": f"Graduation year ({cand_year}) matches eligible batch ({years}).",
                }
            else:
                return RequirementMatch(
                    requirement=req,
                    status="MISSING",
                    candidate_evidence=f"Graduation Year: {cand_year}",
                    explanation=f"Candidate graduation year ({cand_year}) does not match eligible batch ({years}).",
                ), {
                    "criterion": "Graduation Year",
                    "required_value": years,
                    "candidate_value": cand_year,
                    "status": "INELIGIBLE",
                    "explanation": f"Graduation year ({cand_year}) does not match required batch ({years}).",
                }

        # C. Degree
        if "degree" in req_id:
            cand_degree = (profile.degree.value or "").strip().lower()
            if not cand_degree:
                return RequirementMatch(
                    requirement=req,
                    status="UNKNOWN",
                    explanation="Candidate degree is unstated in CV.",
                ), {
                    "criterion": "Degree",
                    "required_value": req.raw_text,
                    "candidate_value": None,
                    "status": "UNCERTAIN",
                    "explanation": "Candidate degree is unstated in CV.",
                }

            req_deg = req.raw_text.lower().replace(".", "")
            clean_cand_deg = cand_degree.replace(".", "")
            if clean_cand_deg in req_deg or any(d in clean_cand_deg for d in ("btech", "be", "bs", "bsc")):
                return RequirementMatch(
                    requirement=req,
                    status="MATCH",
                    candidate_evidence=f"Degree: {profile.degree.value}",
                    confidence=profile.degree.provenance.confidence or 1.0,
                    explanation=f"Candidate degree ({profile.degree.value}) satisfies requirement.",
                ), {
                    "criterion": "Degree",
                    "required_value": req.raw_text,
                    "candidate_value": profile.degree.value,
                    "status": "ELIGIBLE",
                    "explanation": f"Candidate degree satisfies {req.raw_text}.",
                }
            else:
                return RequirementMatch(
                    requirement=req,
                    status="MISSING",
                    candidate_evidence=f"Degree: {profile.degree.value}",
                    explanation=f"Candidate degree ({profile.degree.value}) does not match required {req.raw_text}.",
                ), {
                    "criterion": "Degree",
                    "required_value": req.raw_text,
                    "candidate_value": profile.degree.value,
                    "status": "INELIGIBLE",
                    "explanation": f"Degree mismatch: {profile.degree.value} vs {req.raw_text}.",
                }

        return RequirementMatch(requirement=req, status="UNKNOWN", explanation="Generic eligibility criteria."), None

    def _synthesize_eligibility(self, checks: list[dict[str, Any]]) -> EligibilityEvaluation:
        """Synthesize overall eligibility verdict from individual checks."""
        if not checks:
            return EligibilityEvaluation(
                verdict="ELIGIBLE",
                checks=[],
                explanation="No explicit mandatory eligibility constraints specified in job posting.",
            )

        has_ineligible = any(c.get("status") == "INELIGIBLE" for c in checks)
        has_uncertain = any(c.get("status") == "UNCERTAIN" for c in checks)

        if has_ineligible:
            failures = [c.get("explanation", "") for c in checks if c.get("status") == "INELIGIBLE"]
            return EligibilityEvaluation(
                verdict="INELIGIBLE",
                checks=checks,
                explanation=f"Candidate fails mandatory eligibility criteria: {'; '.join(failures)}",
            )
        elif has_uncertain:
            uncertains = [c.get("explanation", "") for c in checks if c.get("status") == "UNCERTAIN"]
            return EligibilityEvaluation(
                verdict="UNCERTAIN",
                checks=checks,
                explanation=f"Candidate eligibility cannot be fully confirmed: {'; '.join(uncertains)}",
            )
        else:
            return EligibilityEvaluation(
                verdict="ELIGIBLE",
                checks=checks,
                explanation="Candidate satisfies all evaluated mandatory eligibility criteria.",
            )

    def _match_responsibility(
        self, resp: ExtractedRequirement, profile: CandidateProfile
    ) -> RequirementMatch:
        """Match a job responsibility against candidate experience and projects."""
        cand_projects = profile.projects.value or []
        cand_exp = profile.work_experience.value or []
        cand_internships = profile.internships.value or []

        resp_text_lower = resp.raw_text.lower()
        matched_context: str | None = None

        # Check projects for relevant keywords
        for p in cand_projects:
            p_desc = (p.get("description", "") if isinstance(p, dict) else "").lower()
            p_title = p.get("title", "Project") if isinstance(p, dict) else "Project"
            for word in resp_text_lower.split():
                if len(word) > 4 and word in p_desc:
                    matched_context = f"Project '{p_title}'"
                    break
            if matched_context:
                break

        if matched_context:
            return RequirementMatch(
                requirement=resp,
                status="MATCH",
                candidate_evidence=matched_context,
                confidence=0.75,
                explanation=f"Candidate demonstrated related activities in {matched_context}.",
            )
        elif cand_projects or cand_exp or cand_internships:
            return RequirementMatch(
                requirement=resp,
                status="MISSING",
                candidate_evidence=None,
                confidence=0.0,
                explanation="No direct project or work experience alignment documented on CV.",
            )
        else:
            return RequirementMatch(
                requirement=resp,
                status="UNKNOWN",
                candidate_evidence=None,
                confidence=0.0,
                explanation="Candidate projects and work experience unstated in CV.",
            )
