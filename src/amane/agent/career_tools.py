"""Career and Job Automation Tools for Amane Agent (Milestone 6.1 & Checkpoints 2B.6 / 2B.8.1 / 2B.8.2 / 2B.8.3 / 2B.8.4).

Exposes Amane's career subsystem:
- Job discovery and multi-parameter search (JobSearchTool)
- Job posting inspection and verification (JobDetailTool, JobVerifyTool)
- Job matching, multi-job comparison, ranking, and recommendations against Master CV (JobMatchTool)
- CV tailoring and draft generation (CVTailorTool)
- Application package preparation and management (ApplicationPackageTool)
- Full CLI command execution bridge (JobsExecuteTool)
"""

from __future__ import annotations

import io
import re
from typing import Any, Callable

from amane.agent.permissions import ToolCategory
from amane.agent.tools import BaseTool, ToolError, ToolValidationError
from amane.matching.relevance import (
    CareerSearchConstraints,
    SearchResultList,
    deduplicate_job_postings,
    evaluate_job_location,
    evaluate_job_seniority,
    evaluate_job_technology,
    parse_career_constraints,
    score_job_relevance,
)
from amane.matching.status import CanonicalJobStatus, resolve_canonical_job_status
from amane.storage.career_repository import CareerRepository, JobNotFoundError, JobPosting
from amane.storage.db import connect_db
from amane.vault.encryption import WindowsDPAPIEncryptionService


def _get_career_repo(conn: Any = None) -> CareerRepository:
    """Resolve or construct CareerRepository with DPAPI encryption."""
    c = conn or connect_db()
    enc = WindowsDPAPIEncryptionService()
    return CareerRepository(c, encryption_service=enc)


_STOP_WORDS = {
    "a", "an", "the", "and", "or", "in", "at", "for", "with", "of", "to", "from",
    "by", "on", "search", "find", "five", "5", "ten", "10", "entry", "level",
    "entry-level", "junior", "job", "jobs", "posting", "postings", "position",
    "positions", "role", "roles", "opening", "openings", "developer", "developers",
    "engineer", "engineers",
}


def _tokenize_query(query: str) -> list[str]:
    """Tokenize user search query, stripping common noise words while retaining core skills and titles."""
    tokens = [w for w in re.split(r"[\s,;/\\-_]+", query.lower()) if w]
    meaningful = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
    return meaningful or tokens


def _extract_rich_job_details(job: JobPosting, ver: Any = None) -> dict[str, Any]:
    """Extract structured qualifications, responsibilities, languages, and technologies."""
    from amane.matching.extractor import RequirementExtractor
    from amane.matching.experience import extract_experience_requirements

    canon_status = resolve_canonical_job_status(job, ver).value
    desc = (job.description or "").strip()

    sentences = re.split(r"(?<=[.!?])\s+", desc)
    summary = " ".join(sentences[:3]).strip() if sentences else ""

    extractor = RequirementExtractor()
    requirements, responsibilities = extractor.extract(job)

    resp_bullets = [r.raw_text for r in responsibilities]
    req_quals = [r.raw_text for r in requirements if r.category == "REQUIRED"]
    pref_quals = [r.raw_text for r in requirements if r.category == "PREFERRED"]

    known_langs = {"python", "java", "javascript", "typescript", "c++", "c", "go", "rust", "c#", "ruby", "php", "scala", "kotlin", "swift"}
    req_langs: list[str] = []
    req_techs: list[str] = []

    for r in requirements:
        low = r.name.lower()
        if low in known_langs:
            req_langs.append(r.name)
        elif r.category in ("REQUIRED", "PREFERRED"):
            req_techs.append(r.name)

    exp_v = extract_experience_requirements(desc, title=job.title, role_type=getattr(job, "role_type", None))

    return {
        "canonical_status": canon_status,
        "description_summary": summary,
        "responsibilities": resp_bullets,
        "required_qualifications": req_quals,
        "preferred_qualifications": pref_quals,
        "required_languages": list(dict.fromkeys(req_langs)),
        "required_technologies": list(dict.fromkeys(req_techs)),
        "experience_requirement": {
            "status": exp_v.status,
            "verdict": exp_v.status,
            "raw_text": exp_v.raw_text,
            "raw_snippet": exp_v.raw_text,
            "explanation": exp_v.explanation,
        },
    }


class JobSearchTool(BaseTool):
    """Search for jobs stored in Amane's local career database."""

    name = "job_search"
    description = (
        "Searches for active and available job postings in Amane's local career database "
        "by title, skills, technologies, and location."
    )
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords, title, skills, or location to search for (e.g. 'Python backend developer in Hyderabad').",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of jobs to return (default 10).",
            },
        },
        "required": [],
    }

    def __init__(self, repository: CareerRepository | None = None) -> None:
        self._repo = repository

    def execute(self, arguments: dict[str, Any]) -> SearchResultList:
        repo = self._repo or _get_career_repo()
        raw_query = str(arguments.get("query", "")).strip()
        limit = int(arguments.get("limit", 10))

        constraints = parse_career_constraints(raw_query, arguments)
        if limit > 0:
            constraints.requested_limit = limit

        active_jobs = repo.list_active_jobs() if hasattr(repo, "list_active_jobs") else []
        unique_jobs = deduplicate_job_postings(active_jobs)

        qualifying: list[dict[str, Any]] = []
        near_matches: list[dict[str, Any]] = []
        historical_postings: list[dict[str, Any]] = []
        exclusion_counts: dict[str, int] = {}

        for j in unique_jobs:
            ver = repo.get_latest_verification(j.id) if hasattr(repo, "get_latest_verification") else None
            score_info = score_job_relevance(j, constraints, verification=ver)
            emp = repo.get_employer(j.employer_id) if getattr(j, "employer_id", None) and hasattr(repo, "get_employer") else None
            emp_name = getattr(emp, "name", None) or getattr(emp, "employer_name", None) or "Unknown Employer"
            canon_status = score_info.get("canonical_status") or "ACTIVE"

            url = getattr(j, "canonical_url", "") or getattr(j, "source_url", "") or ""

            item = {
                "job_id": getattr(j, "id", ""),
                "title": getattr(j, "title", ""),
                "employer": emp_name,
                "location": getattr(j, "location", "") or "Not specified",
                "is_active": (canon_status == "ACTIVE"),
                "canonical_status": canon_status,
                "url": url,
                "canonical_url": url,
                "overall_score": score_info["overall_score"],
                "preliminary_discovery_score": score_info["overall_score"],
                "score_breakdown": {
                    "role_tech_score": score_info["role_tech_score"],
                    "location_score": score_info["location_score"],
                    "seniority_score": score_info["seniority_score"],
                    "required_skills_score": score_info["required_skills_score"],
                    "preferred_skills_score": score_info["preferred_skills_score"],
                },
                "location_verdict": score_info["location_verdict"],
                "seniority_verdict": score_info["seniority_verdict"],
                "experience_verdict": score_info.get("experience_verdict"),
                "experience_snippet": score_info.get("experience_snippet"),
                "role_family": score_info.get("role_family"),
                "technology_category": score_info["technology_category"],
                "verification_status": canon_status,
                "recency": getattr(j, "discovered_at", "") or "",
            }

            if score_info["is_hard_pass"]:
                qualifying.append(item)
            else:
                for r in score_info["exclusion_reasons"]:
                    exclusion_counts[r] = exclusion_counts.get(r, 0) + 1
                if canon_status == "ACTIVE":
                    if score_info["role_tech_score"] >= 10 or score_info["overall_score"] >= 20:
                        near_item = dict(item)
                        near_item["rejection_reasons"] = score_info["exclusion_reasons"]
                        near_matches.append(near_item)
                else:
                    hist_item = dict(item)
                    hist_item["rejection_reasons"] = score_info["exclusion_reasons"]
                    historical_postings.append(hist_item)

        qualifying.sort(
            key=lambda x: (
                x.get("overall_score", 0.0),
                x.get("recency", ""),
                x.get("job_id", ""),
            ),
            reverse=True,
        )

        qualifying_slice = qualifying[:constraints.requested_limit]
        res_list = SearchResultList(qualifying_slice)
        res_list.total_discovered = len(unique_jobs)
        res_list.records_analyzed = len(unique_jobs)
        res_list.matching_discovered = len(unique_jobs)
        res_list.total_qualifying = len(qualifying)
        res_list.qualifying_count = len(qualifying)
        res_list.total_excluded = len(unique_jobs) - len(qualifying)
        res_list.exclusion_reasons = exclusion_counts
        res_list.near_matches = near_matches[:5]
        res_list.historical_postings = historical_postings[:5]
        res_list.search_criteria = constraints.to_dict()

        return res_list


class JobDetailTool(BaseTool):
    """Retrieve detailed information about one or more specific job postings."""

    name = "job_get_details"
    description = (
        "Retrieves full details for one or more job postings including description, employer, "
        "and verification status."
    )
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "The unique UUID identifier of the job posting (or '$prev.best_job_id').",
            },
            "job_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of job UUIDs to retrieve details for (e.g. '$prev.job_ids').",
            },
        },
        "required": [],
    }

    def __init__(self, repository: CareerRepository | None = None) -> None:
        self._repo = repository

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        repo = self._repo or _get_career_repo()

        target_ids: list[str] = []
        raw_job_ids = arguments.get("job_ids")
        raw_job_id = arguments.get("job_id")

        if isinstance(raw_job_ids, list):
            for x in raw_job_ids:
                if isinstance(x, str) and x.strip():
                    target_ids.append(x.strip())
                elif isinstance(x, dict) and "job_id" in x:
                    target_ids.append(str(x["job_id"]).strip())
        elif isinstance(raw_job_id, list):
            for x in raw_job_id:
                if isinstance(x, str) and x.strip():
                    target_ids.append(x.strip())
                elif isinstance(x, dict) and "job_id" in x:
                    target_ids.append(str(x["job_id"]).strip())
        elif isinstance(raw_job_id, dict):
            jid_val = raw_job_id.get("job_id") or raw_job_id.get("id")
            if jid_val and isinstance(jid_val, str):
                target_ids = [jid_val.strip()]
        elif isinstance(raw_job_id, str) and raw_job_id.strip():
            cleaned = raw_job_id.strip()
            if "," in cleaned:
                target_ids = [x.strip() for x in cleaned.split(",") if x.strip()]
            else:
                target_ids = [cleaned]

        if not target_ids:
            return {
                "jobs": [],
                "job_ids": [],
                "job_id": None,
                "best_job_id": None,
                "total_retrieved": 0,
                "message": "No qualifying job postings to inspect.",
            }

        if len(target_ids) == 1:
            jid = target_ids[0]
            job = repo.get_job_posting(jid)
            if job is None:
                raise JobNotFoundError(f"Job posting '{jid}' not found.")

            emp = repo.get_employer(job.employer_id) if job.employer_id else None
            emp_name = emp.name if emp else "Unknown Employer"
            ver = repo.get_latest_verification(jid)
            rich = _extract_rich_job_details(job, ver)

            url = job.canonical_url or job.source_url or ""
            raw_v_stat = getattr(ver, "verification_status", None) or rich["canonical_status"]
            return {
                "job_id": job.id,
                "best_job_id": job.id,
                "job_ids": [job.id],
                "title": job.title,
                "employer": emp_name,
                "location": job.location or "Not specified",
                "canonical_status": rich["canonical_status"],
                "is_active": (rich["canonical_status"] == "ACTIVE"),
                "canonical_url": url,
                "url": url,
                "description": job.description,
                "description_summary": rich["description_summary"],
                "responsibilities": rich["responsibilities"],
                "required_qualifications": rich["required_qualifications"],
                "preferred_qualifications": rich["preferred_qualifications"],
                "required_languages": rich["required_languages"],
                "required_technologies": rich["required_technologies"],
                "experience_requirement": rich["experience_requirement"],
                "verification_status": raw_v_stat,
                "verified_at": ver.verified_at if ver else None,
            }
        else:
            details: list[dict[str, Any]] = []
            for jid in target_ids:
                job = repo.get_job_posting(jid)
                if job is None:
                    continue
                emp = repo.get_employer(job.employer_id) if job.employer_id else None
                emp_name = emp.name if emp else "Unknown Employer"
                ver = repo.get_latest_verification(jid)
                rich = _extract_rich_job_details(job, ver)
                url = job.canonical_url or job.source_url or ""
                raw_v_stat = getattr(ver, "verification_status", None) or rich["canonical_status"]
                details.append({
                    "job_id": job.id,
                    "best_job_id": job.id,
                    "title": job.title,
                    "employer": emp_name,
                    "location": job.location or "Not specified",
                    "canonical_status": rich["canonical_status"],
                    "is_active": (rich["canonical_status"] == "ACTIVE"),
                    "canonical_url": url,
                    "url": url,
                    "description": job.description,
                    "description_summary": rich["description_summary"],
                    "responsibilities": rich["responsibilities"],
                    "required_qualifications": rich["required_qualifications"],
                    "preferred_qualifications": rich["preferred_qualifications"],
                    "required_languages": rich["required_languages"],
                    "required_technologies": rich["required_technologies"],
                    "experience_requirement": rich["experience_requirement"],
                    "verification_status": raw_v_stat,
                    "verified_at": ver.verified_at if ver else None,
                })

            if not details:
                raise JobNotFoundError(f"None of the requested job postings were found: {target_ids}")

            return {
                "jobs": details,
                "job_ids": [d["job_id"] for d in details],
                "job_id": details[0]["job_id"],
                "best_job_id": details[0]["job_id"],
                "total_retrieved": len(details),
            }


class JobMatchTool(BaseTool):
    """Match jobs against user's profile and Master CV."""

    name = "job_match"
    description = (
        "Scores one or more job postings against the user's Master CV profile, "
        "ranks them deterministically, provides requirement breakdown, and identifies the best-matching position."
    )
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "Optional specific job UUID to evaluate. Can be '$prev.best_job_id' or omitted.",
            },
            "job_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of job UUIDs to evaluate and rank (e.g. '$prev.job_ids').",
            },
            "query": {
                "type": "string",
                "description": "Optional original search query specifying target role, technology, or location.",
            },
            "explain": {
                "type": "boolean",
                "description": "Whether to return detailed requirement-by-requirement breakdown.",
            },
        },
        "required": [],
    }

    def __init__(self, repository: CareerRepository | None = None, matching_service: Any = None) -> None:
        self._repo = repository
        self._service = matching_service

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from amane.matching.service import MatchingService

        repo = self._repo or _get_career_repo()
        service = self._service or MatchingService(repository=repo)

        raw_job_id = arguments.get("job_id")
        raw_job_ids = arguments.get("job_ids")
        explain = bool(arguments.get("explain", False))
        query = str(arguments.get("query", "")).strip()

        target_ids: list[str] = []
        if isinstance(raw_job_ids, list):
            for item in raw_job_ids:
                if isinstance(item, str) and item.strip():
                    target_ids.append(item.strip())
                elif isinstance(item, dict) and "job_id" in item:
                    target_ids.append(str(item["job_id"]).strip())
        elif isinstance(raw_job_id, list):
            for item in raw_job_id:
                if isinstance(item, str) and item.strip():
                    target_ids.append(item.strip())
                elif isinstance(item, dict) and "job_id" in item:
                    target_ids.append(str(item["job_id"]).strip())
        elif isinstance(raw_job_id, dict):
            jid_val = raw_job_id.get("job_id") or raw_job_id.get("id")
            if jid_val and isinstance(jid_val, str):
                target_ids = [jid_val.strip()]
        elif isinstance(raw_job_id, str) and raw_job_id.strip():
            cleaned = raw_job_id.strip()
            if cleaned not in ("job-1", "placeholder", "job_search_output", "$prev", "$prev.best_match", "$best_match", "$prev.best_job_id", "$prev.job_id"):
                if "," in cleaned:
                    target_ids = [p.strip() for p in cleaned.split(",") if p.strip()]
                else:
                    target_ids = [cleaned]

        if not target_ids:
            return {
                "best_match": None,
                "job_id": None,
                "best_job_id": None,
                "job_ids": [],
                "ranked_jobs": [],
                "historical_jobs": [],
                "total_evaluated": 0,
                "message": "No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons.",
            }

        constraints = parse_career_constraints(query, arguments)
        cv_profile = repo.get_active_profile() if hasattr(repo, "get_active_profile") else None
        cv_skills = {s.name.lower() for s in getattr(cv_profile, "skills", [])} if cv_profile else set()

        if len(target_ids) > 1:
            scored_jobs: list[dict[str, Any]] = []
            historical_jobs: list[dict[str, Any]] = []
            warnings: list[str] = []

            for jid in target_ids:
                job = repo.get_job_posting(jid)
                if job is None:
                    warnings.append(f"Job posting '{jid}' not found; skipped.")
                    continue

                try:
                    res = service.match_job(jid)
                except Exception as exc:
                    warnings.append(f"Matching failed for '{jid}': {exc}; skipped.")
                    continue

                ver = repo.get_latest_verification(jid) if hasattr(repo, "get_latest_verification") else None
                score_info = score_job_relevance(job, constraints, cv_skills, verification=ver)
                emp = repo.get_employer(job.employer_id) if job.employer_id else None
                emp_name = emp.name if emp else "Unknown Employer"
                sb = res.score_breakdown
                canon_status = score_info.get("canonical_status") or "ACTIVE"

                req_list = []
                if explain and hasattr(res, "requirement_matches"):
                    for m in res.requirement_matches:
                        req_list.append({
                            "requirement": m.requirement.raw_text,
                            "status": str(m.status),
                        })

                # Authoritative CV match score calculated by MatchingService
                cv_score = sb.overall_score if sb else 0.0

                item = {
                    "job_id": job.id,
                    "title": job.title,
                    "employer": emp_name,
                    "location": job.location or "Not specified",
                    "overall_score": cv_score,
                    "cv_match_score": cv_score,
                    "preliminary_discovery_score": score_info["overall_score"],
                    "required_coverage": score_info["required_coverage"],
                    "preferred_coverage": score_info["preferred_coverage"],
                    "eligibility": score_info["seniority_verdict"],
                    "canonical_status": canon_status,
                    "is_active": (canon_status == "ACTIVE"),
                    "is_hard_pass": score_info["is_hard_pass"],
                    "verification_status": canon_status,
                    "matched_skills": score_info["matched_required_skills"] + score_info["matched_preferred_skills"],
                    "missing_skills": getattr(sb, "missing_skills", []) or [],
                    "score_breakdown": {
                        "cv_overall_score": cv_score,
                        "preliminary_score": score_info["overall_score"],
                        "role_tech_score": score_info["role_tech_score"],
                        "location_score": score_info["location_score"],
                        "seniority_score": score_info["seniority_score"],
                        "required_skills_score": score_info["required_skills_score"],
                        "preferred_skills_score": score_info["preferred_skills_score"],
                    },
                    "breakdown": req_list if req_list else None,
                    "recency": job.discovered_at or "",
                    "url": getattr(job, "canonical_url", "") or getattr(job, "source_url", "") or "",
                }

                if canon_status == "ACTIVE" and score_info["is_hard_pass"]:
                    scored_jobs.append(item)
                else:
                    historical_jobs.append(item)

            if not scored_jobs and not historical_jobs:
                return {
                    "best_match": None,
                    "job_id": None,
                    "best_job_id": None,
                    "job_ids": [],
                    "ranked_jobs": [],
                    "historical_jobs": [],
                    "total_evaluated": 0,
                    "message": "No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons.",
                    "warnings": warnings if warnings else None,
                }

            def _rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
                score_val = item.get("overall_score") or -1.0
                cov_val = item.get("required_coverage") or 0.0
                recency = item.get("recency") or ""
                jid = item.get("job_id") or ""
                return (score_val, cov_val, recency, jid)

            scored_jobs.sort(key=_rank_key, reverse=True)
            best = scored_jobs[0] if scored_jobs else None

            result_dict: dict[str, Any] = {
                "best_match": {
                    "job_id": best["job_id"],
                    "title": best["title"],
                    "employer": best["employer"],
                    "overall_score": best["overall_score"],
                    "cv_match_score": best["cv_match_score"],
                    "required_coverage": best["required_coverage"],
                    "eligibility": best["eligibility"],
                    "canonical_status": best["canonical_status"],
                    "verification_status": best["verification_status"],
                    "matched_skills": best["matched_skills"],
                    "missing_skills": best["missing_skills"],
                    "score_breakdown": best["score_breakdown"],
                    "url": best.get("url", ""),
                } if best else None,
                "job_id": best["job_id"] if best else None,
                "best_job_id": best["job_id"] if best else None,
                "job_ids": [j["job_id"] for j in scored_jobs],
                "job_title": best["title"] if best else None,
                "overall_score": best["overall_score"] if best else None,
                "cv_match_score": best["cv_match_score"] if best else None,
                "required_coverage": best["required_coverage"] if best else None,
                "eligibility": best["eligibility"] if best else None,
                "verification_status": best["verification_status"] if best else None,
                "ranked_jobs": scored_jobs,
                "historical_jobs": historical_jobs,
                "total_evaluated": len(scored_jobs) + len(historical_jobs),
                "warnings": warnings if warnings else None,
            }
            if not best and historical_jobs:
                result_dict["message"] = f"None of the {len(historical_jobs)} evaluated postings are active qualifying opportunities."
            return result_dict

        elif len(target_ids) == 1:
            jid = target_ids[0]
            job = repo.get_job_posting(jid)
            if job is None:
                raise JobNotFoundError(f"Job posting '{jid}' not found.")

            try:
                res = service.match_job(jid)
            except Exception as exc:
                raise ToolError(f"Matching failed for job '{jid}': {exc}")

            ver = repo.get_latest_verification(jid) if hasattr(repo, "get_latest_verification") else None
            score_info = score_job_relevance(job, constraints, cv_skills, verification=ver)
            emp = repo.get_employer(job.employer_id) if job.employer_id else None
            emp_name = emp.name if emp else "Unknown Employer"
            sb = res.score_breakdown
            canon_status = score_info.get("canonical_status") or "ACTIVE"

            req_list = []
            if explain and hasattr(res, "requirement_matches"):
                for m in res.requirement_matches:
                    req_list.append({
                        "requirement": m.requirement.raw_text,
                        "status": str(m.status),
                    })

            cv_score = sb.overall_score if sb else 0.0
            is_actionable = (canon_status == "ACTIVE" and score_info["is_hard_pass"])

            single_info = {
                "job_id": job.id,
                "title": job.title,
                "employer": emp_name,
                "location": job.location or "Not specified",
                "overall_score": cv_score,
                "cv_match_score": cv_score,
                "preliminary_discovery_score": score_info["overall_score"],
                "required_coverage": score_info["required_coverage"],
                "preferred_coverage": score_info["preferred_coverage"],
                "eligibility": score_info["seniority_verdict"],
                "canonical_status": canon_status,
                "is_active": (canon_status == "ACTIVE"),
                "is_hard_pass": score_info["is_hard_pass"],
                "verification_status": canon_status,
                "matched_skills": score_info["matched_required_skills"] + score_info["matched_preferred_skills"],
                "missing_skills": getattr(sb, "missing_skills", []) or [],
                "score_breakdown": {
                    "cv_overall_score": cv_score,
                    "preliminary_score": score_info["overall_score"],
                    "role_tech_score": score_info["role_tech_score"],
                    "location_score": score_info["location_score"],
                    "seniority_score": score_info["seniority_score"],
                    "required_skills_score": score_info["required_skills_score"],
                    "preferred_skills_score": score_info["preferred_skills_score"],
                },
                "breakdown": req_list if req_list else None,
                "url": getattr(job, "canonical_url", "") or getattr(job, "source_url", "") or "",
            }

            if is_actionable:
                return {
                    "best_match": single_info,
                    "job_id": job.id,
                    "best_job_id": job.id,
                    "job_ids": [job.id],
                    "job_title": job.title,
                    "overall_score": cv_score,
                    "cv_match_score": cv_score,
                    "required_coverage": single_info["required_coverage"],
                    "eligibility": single_info["eligibility"],
                    "verification_status": canon_status,
                    "breakdown": req_list if req_list else None,
                    "ranked_jobs": [single_info],
                    "historical_jobs": [],
                    "total_evaluated": 1,
                }
            else:
                return {
                    "best_match": None,
                    "job_id": None,
                    "best_job_id": None,
                    "job_ids": [],
                    "job_title": job.title,
                    "overall_score": cv_score,
                    "cv_match_score": cv_score,
                    "required_coverage": single_info["required_coverage"],
                    "eligibility": single_info["eligibility"],
                    "verification_status": canon_status,
                    "breakdown": req_list if req_list else None,
                    "ranked_jobs": [],
                    "historical_jobs": [single_info],
                    "total_evaluated": 1,
                    "message": f"Job '{job.id}' is {canon_status} (not active/qualifying) and cannot be recommended as an actionable opportunity.",
                }

        else:
            try:
                recs = service.list_recommendations(limit=5)
            except Exception as exc:
                raise ToolError(f"Recommendation query failed: {exc}")

            if not recs:
                raise ToolError("No active job postings available to evaluate.")

            scored: list[dict[str, Any]] = []
            for j, r in recs:
                emp = repo.get_employer(j.employer_id) if j.employer_id else None
                emp_name = emp.name if emp else "Unknown Employer"
                sb = r.score_breakdown
                ver = repo.get_latest_verification(j.id) if hasattr(repo, "get_latest_verification") else None
                score_info = score_job_relevance(j, constraints, cv_skills, verification=ver)
                cv_score = sb.overall_score if sb else 0.0
                canon_status = score_info.get("canonical_status") or "ACTIVE"

                scored.append({
                    "job_id": j.id,
                    "title": j.title,
                    "employer": emp_name,
                    "location": j.location if (hasattr(j, "location") and j.location) else "Not specified",
                    "overall_score": cv_score,
                    "cv_match_score": cv_score,
                    "preliminary_discovery_score": score_info["overall_score"],
                    "required_coverage": sb.required_coverage if sb else None,
                    "eligibility": score_info["seniority_verdict"],
                    "canonical_status": canon_status,
                    "verification_status": canon_status,
                    "matched_skills": getattr(sb, "matched_skills", []) or [],
                    "missing_skills": getattr(sb, "missing_skills", []) or [],
                    "recency": j.discovered_at or "",
                    "url": getattr(j, "canonical_url", "") or getattr(j, "source_url", "") or "",
                })

            scored_best = scored[0]
            return {
                "best_match": scored_best,
                "job_id": scored_best["job_id"],
                "best_job_id": scored_best["job_id"],
                "job_ids": [s["job_id"] for s in scored],
                "job_title": scored_best["title"],
                "overall_score": scored_best["overall_score"],
                "cv_match_score": scored_best["cv_match_score"],
                "required_coverage": scored_best["required_coverage"],
                "eligibility": scored_best["eligibility"],
                "verification_status": scored_best["verification_status"],
                "ranked_jobs": scored,
                "historical_jobs": [],
                "total_evaluated": len(scored),
            }


class JobVerifyTool(BaseTool):
    """Verify authenticity and details of a job posting."""

    name = "job_verify"
    description = "Verifies employer authenticity, requisition status, and fee audit for a job posting."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "The unique UUID identifier of the job posting to verify (or '$prev.best_job_id')."},
        },
        "required": [],
    }

    def __init__(self, repository: CareerRepository | None = None, verification_service: Any = None) -> None:
        self._repo = repository
        self._service = verification_service

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from amane.verification.service import VerificationService

        raw_id = arguments.get("job_id")
        if isinstance(raw_id, dict):
            job_id = str(raw_id.get("job_id") or raw_id.get("best_job_id") or raw_id.get("id") or "").strip()
        else:
            job_id = str(raw_id or "").strip()

        if not job_id:
            raise ToolValidationError("job_id parameter is required.")

        repo = self._repo or _get_career_repo()
        job = repo.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        service = self._service or VerificationService(repository=repo)
        try:
            ver = service.verify_job(job_id)
        except Exception as exc:
            raise ToolError(f"Verification failed: {exc}")

        emp = repo.get_employer(job.employer_id) if job.employer_id else None
        emp_name = emp.name if emp else "Unknown Employer"

        return {
            "job_id": job.id,
            "best_job_id": job.id,
            "title": job.title,
            "employer": emp_name,
            "posting_status": "ACTIVE" if job.is_active else "INACTIVE",
            "requisition_status": str(ver.requisition_status),
            "fee_audit_status": str(ver.fee_audit_status),
            "verification_status": str(ver.verification_status),
            "verified_at": str(ver.verified_at),
            "explanation": getattr(ver, "explanation", ""),
        }


class CVTailorTool(BaseTool):
    """Tailor CV for a specific job opportunity."""

    name = "job_tailor_cv"
    description = (
        "Generates and persists a tailored CV draft for a selected job posting "
        "(Category B: Reversible Local Action) adhering to master profile facts."
    )
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "The unique UUID of the job posting to tailor for. If omitted or '$prev.best_job_id', resolves best matching position.",
            },
        },
        "required": [],
    }

    def __init__(self, repository: CareerRepository | None = None, tailoring_service: Any = None) -> None:
        self._repo = repository
        self._service = tailoring_service

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from amane.tailoring.service import CVTailoringService
        from amane.vault.service import CVVaultService

        repo = self._repo or _get_career_repo()
        if self._service:
            service = self._service
        else:
            v_svc = CVVaultService(repo)
            service = CVTailoringService(repository=repo, vault_service=v_svc)

        raw_val = arguments.get("job_id", "")
        if isinstance(raw_val, dict):
            raw_job_id = str(raw_val.get("job_id") or raw_val.get("best_job_id") or raw_val.get("id") or "").strip()
        else:
            raw_job_id = str(raw_val or "").strip()
        job_id = raw_job_id

        placeholders = {
            "", "none", "null", "best_match", "$best_match", "$prev", "$prev.best_match", "$prev.job_id",
            "$prev.best_job_id", "$prev.job_ids", "job-1", "placeholder"
        }
        if not job_id or job_id.lower() in placeholders:
            raise ToolError(
                f"Cannot tailor CV: no actionable job opportunity provided or resolved (requested ID: '{raw_job_id or 'none'}')."
            )

        job = repo.get_job_posting(job_id) if job_id else None
        if job is None:
            raise JobNotFoundError(
                f"No target job posting could be resolved for CV tailoring (requested ID: '{raw_job_id or 'none'}'). "
                "Please run job matching or specify a valid job UUID."
            )

        # Check canonical status: cannot tailor for non-active job
        ver = repo.get_latest_verification(job_id) if hasattr(repo, "get_latest_verification") else None
        canon_status = resolve_canonical_job_status(job, ver)
        if canon_status != CanonicalJobStatus.ACTIVE:
            raise ToolError(
                f"Cannot tailor CV for job '{job_id}' because its status is {canon_status.value}. "
                "Tailoring is strictly prohibited for non-active or expired postings."
            )

        try:
            res = service.tailor_for_job(job_id)
        except Exception as exc:
            raise ToolError(f"CV Tailoring failed: {exc}")

        tcv_id = res.tailored_cv_id or (res.tailored_profile.cv_id if res.tailored_profile else "")
        summary = (res.tailored_profile.summary if res.tailored_profile else "") or res.generation_summary
        claims_list = res.claims or []
        pending_count = len([
            c for c in claims_list
            if getattr(c, "status", None) == "PENDING" or getattr(c, "review_status", None) == "PENDING_REVIEW"
        ])

        return {
            "tailored_cv_id": tcv_id,
            "job_id": job.id,
            "best_job_id": job.id,
            "job_title": job.title,
            "profile_summary": summary,
            "status": res.generation_status or "DRAFT",
            "pending_claims_count": pending_count,
            "claims_count": len(claims_list),
            "diffs_count": len(res.diffs) if res.diffs else 0,
            "generation_summary": res.generation_summary,
        }


class ApplicationPackageTool(BaseTool):
    """Manage career application packages."""

    name = "application_package"
    description = "Creates, reviews, or validates application packages for a job posting (Category B: Reversible Local Action)."
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create", "review", "validate", "list"], "description": "Action to perform."},
            "job_id": {"type": "string", "description": "Job UUID for create/list."},
            "package_id": {"type": "string", "description": "Package UUID for review/validate."},
        },
        "required": ["action"],
    }

    def __init__(self, repository: CareerRepository | None = None, package_service: Any = None) -> None:
        self._repo = repository
        self._service = package_service

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from amane.applications.service import ApplicationPackageService

        repo = self._repo or _get_career_repo()
        service = self._service or ApplicationPackageService(repository=repo)
        action = str(arguments.get("action", "")).lower().strip()

        if action == "create":
            job_id = arguments.get("job_id")
            if not job_id:
                raise ToolValidationError("job_id is required to create an application package.")
            try:
                pkg = service.create_package(str(job_id).strip())
                return {
                    "package_id": pkg.id,
                    "job_id": pkg.job_posting_id,
                    "status": "DRAFT",
                    "cover_letter_included": bool(pkg.cover_letter),
                }
            except Exception as exc:
                raise ToolError(f"Could not create application package: {exc}")

        elif action == "review":
            pkg_id = arguments.get("package_id")
            if not pkg_id:
                raise ToolValidationError("package_id is required to review a package.")
            try:
                view = service.review_package(str(pkg_id).strip())
                return {
                    "package_id": view.package.id,
                    "job_id": view.package.job_posting_id,
                    "sealed": view.package.is_sealed,
                    "approved": view.package.is_approved,
                    "cover_letter": view.package.cover_letter,
                }
            except Exception as exc:
                raise ToolError(f"Could not review application package: {exc}")

        elif action == "validate":
            pkg_id = arguments.get("package_id")
            if not pkg_id:
                raise ToolValidationError("package_id is required to validate a package.")
            try:
                val = service.validate_package(str(pkg_id).strip())
                return {
                    "package_id": str(pkg_id),
                    "is_valid": val.is_valid,
                    "errors": val.errors,
                    "warnings": val.warnings,
                }
            except Exception as exc:
                raise ToolError(f"Validation failed: {exc}")

        elif action == "list":
            job_id = arguments.get("job_id")
            try:
                pk = service.list_packages(job_id=job_id)
                return {
                    "packages": [{"package_id": p.id, "job_id": p.job_posting_id, "status": p.status} for p in pk],
                    "total": len(pk),
                }
            except Exception as exc:
                raise ToolError(f"Could not list packages: {exc}")

        else:
            raise ToolValidationError(f"Unknown package action: {action}")


class JobsExecuteTool(BaseTool):
    """Execute arbitrary /jobs CLI commands and return structured output."""

    name = "jobs_cli_exec"
    description = "Executes /jobs CLI commands (matches, match, tailor, package, verify, show) with full CLI fidelity."
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The /jobs subcommand line (e.g. 'matches', 'show <job_id>', 'match <job_id> --explain')."},
        },
        "required": ["command"],
    }

    def __init__(self, repository: CareerRepository | None = None) -> None:
        self._repo = repository

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from amane.jobs_cli import handle_jobs_command

        cmd = str(arguments.get("command", "")).strip()
        if cmd in ("/jobs", "jobs"):
            cmd = ""
        elif cmd.startswith("/jobs "):
            cmd = cmd[len("/jobs "):].strip()
        elif cmd.startswith("jobs "):
            cmd = cmd[len("jobs "):].strip()

        repo = self._repo or _get_career_repo()
        out_buf = io.StringIO()

        try:
            handle_jobs_command(cmd, repo, print_fn=lambda msg: out_buf.write(str(msg) + "\n"))
            output = out_buf.getvalue().strip()
            return {"command": cmd, "output": output, "success": True}
        except Exception as exc:
            return {"command": cmd, "output": out_buf.getvalue().strip(), "error": str(exc), "success": False}


def register_career_tools(registry: Any, repository: CareerRepository | None = None) -> None:
    """Register all Career & Job automation tools into a ToolRegistry."""
    registry.register(JobSearchTool(repository=repository))
    registry.register(JobDetailTool(repository=repository))
    registry.register(JobMatchTool(repository=repository))
    registry.register(JobVerifyTool(repository=repository))
    registry.register(CVTailorTool(repository=repository))
    registry.register(ApplicationPackageTool(repository=repository))
    registry.register(JobsExecuteTool(repository=repository))
