"""Deterministic, evidence-grounded CV Tailoring Service (Milestone 5B.1).

Produces tailored candidate profiles and auditable claim-by-claim provenance results
grounded in the active master CV and selected job posting.
Enforces strict generation failure semantics (no automatic fallback) and claim review isolation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from amane.matching.extractor import RequirementExtractor, compute_job_matching_content_hash
from amane.providers.base import (
    LLMProvider,
    ProviderConnectionError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from amane.config import Settings
from amane.providers.ollama import OllamaProvider
from amane.storage.career_repository import (
    CareerRepository,
    CareerStorageError,
    JobNotFoundError,
    JobPosting,
)
from amane.tailoring.models import (
    FieldDiff,
    TailoredProfile,
    TailoringGenerationError,
    TailoringResult,
)
from amane.tailoring.validator import ClaimProvenanceValidator
from amane.vault.models import CandidateProfile
from amane.vault.service import CVVaultService

logger = logging.getLogger(__name__)

TAILORING_SYSTEM_PROMPT = """You are Amane's CV Tailoring Engine.
Your task is to tailor a candidate's resume for a specific job posting.

STRICT AUDIT RULES:
1. ONLY use skills, tools, companies, degrees, and facts documented in the candidate's master profile.
2. NEVER invent, exaggerate, or hallucinate any skill, credential, tool, or metric.
3. NEVER introduce new numbers, percentages, latency figures, or quantitative metrics not in source bullets.
4. NEVER reclassify personal or academic projects as professional employment or assign employee titles.
5. Reorder skills and projects to highlight items most relevant to the target job requirements.
6. Return output ONLY as a JSON object adhering to the schema below without conversational text.

JSON Schema:
{
  "summary": "Tailored candidate summary highlighting relevant verified skills",
  "skills": ["Skill1", "Skill2", ...],
  "projects": [
    {
      "name": "Project Name",
      "technologies": ["Tech1"],
      "bullets": ["Bullet 1 with exact source facts", "Bullet 2"]
    }
  ],
  "work_experience": [
    {
      "role": "Role Title",
      "company": "Company Name",
      "bullets": ["Bullet 1", "Bullet 2"]
    }
  ],
  "internships": [
    {
      "role": "Role Title",
      "company": "Company Name",
      "bullets": ["Bullet 1"]
    }
  ]
}
"""


def _compute_field_diffs(
    master_profile: CandidateProfile,
    tailored_profile: TailoredProfile | None,
) -> list[FieldDiff]:
    """Compute section-level diffs between master candidate profile and usable tailored profile.

    In accordance with Milestone 5B.1:
    - If tailored_profile is None (generation failure), returns empty diff list.
    - Diffs reflect ONLY the usable draft (SUPPORTED and REPHRASED items).
    - Pending-review claims cannot enter diff output.
    """
    if tailored_profile is None:
        return []

    diffs: list[FieldDiff] = []

    # 1. Skills diff
    orig_skills = [str(s) for s in (master_profile.skills.value or [])]
    tailored_skills = [str(s) for s in tailored_profile.skills]

    if orig_skills == tailored_skills:
        diffs.append(FieldDiff("skills", "UNCHANGED", orig_skills, tailored_skills, "Skills order and items unchanged."))
    elif set(s.lower() for s in orig_skills) == set(s.lower() for s in tailored_skills):
        diffs.append(FieldDiff("skills", "REORDERED", orig_skills, tailored_skills, "Skills prioritized for job relevance."))
    elif set(s.lower() for s in tailored_skills).issubset(set(s.lower() for s in orig_skills)):
        diffs.append(FieldDiff("skills", "OMITTED", orig_skills, tailored_skills, "Less relevant master skills omitted."))
    else:
        diffs.append(FieldDiff("skills", "MODIFIED", orig_skills, tailored_skills, "Skills adjusted for posting alignment."))

    # 2. Summary diff
    tailored_summary = tailored_profile.summary
    diffs.append(
        FieldDiff(
            "summary",
            "REPHRASED" if tailored_summary else "UNCHANGED",
            None,
            tailored_summary,
            "Summary tailored to emphasize target role alignment." if tailored_summary else "No summary in usable draft.",
        )
    )

    # 3. Projects diff
    orig_projects = master_profile.projects.value or []
    tailored_projects = tailored_profile.projects

    orig_names = [p.get("name") or p.get("entry") for p in orig_projects if isinstance(p, dict)]
    tailored_names = [p.get("name") or p.get("entry") for p in tailored_projects if isinstance(p, dict)]

    if orig_names == tailored_names:
        diffs.append(FieldDiff("projects", "UNCHANGED", orig_projects, tailored_projects, "Projects order preserved."))
    elif set(n for n in orig_names if n) == set(n for n in tailored_names if n):
        diffs.append(FieldDiff("projects", "REORDERED", orig_projects, tailored_projects, "Projects reordered by target relevance."))
    else:
        diffs.append(FieldDiff("projects", "MODIFIED", orig_projects, tailored_projects, "Projects tailored to target posting."))

    # 4. Work Experience diff
    orig_work = master_profile.work_experience.value or []
    diffs.append(
        FieldDiff("work_experience", "UNCHANGED", orig_work, tailored_profile.work_experience, "Work experience entries preserved.")
    )

    return diffs


class CVTailoringService:
    """Service orchestrating evidence-grounded CV tailoring and claim-level provenance validation."""

    def __init__(
        self,
        repository: CareerRepository,
        vault_service: CVVaultService,
        provider: LLMProvider | None = None,
        model_name: str | None = None,
    ) -> None:
        self.repository = repository
        self.vault_service = vault_service
        self.provider = provider or OllamaProvider.from_settings(Settings.from_env(model_name=model_name))
        self.model_name = model_name or getattr(self.provider, "model", Settings().model_name)

    def _build_deterministic_profile(
        self,
        master_profile: CandidateProfile,
        job: JobPosting,
        cv_id: str,
    ) -> TailoredProfile:
        """Deterministically prioritize skills and projects matching target job without LLM hallucination risk."""
        # 1. Prioritize skills matching job description or requirements
        job_text = f"{job.title} {job.description or ''} {job.required_skills or ''} {job.preferred_skills or ''}".lower()
        master_skills = master_profile.skills.value or []

        matched_skills: list[str] = []
        other_skills: list[str] = []

        for skill in master_skills:
            pattern = r"\b" + re.escape(skill.strip().lower()) + r"\b"
            if re.search(pattern, job_text):
                matched_skills.append(skill)
            else:
                other_skills.append(skill)

        prioritized_skills = matched_skills + other_skills

        # 2. Prioritize projects that mention matching skills
        master_projects = master_profile.projects.value or []
        scored_projects: list[tuple[int, dict[str, Any]]] = []

        for proj in master_projects:
            if isinstance(proj, dict):
                p_text = f"{proj.get('name', '')} {proj.get('description', '')} {proj.get('entry', '')}".lower()
                for t in proj.get("technologies", []):
                    p_text += f" {t}".lower()
                for b in proj.get("bullets", []):
                    p_text += f" {b}".lower()

                score = sum(1 for ms in matched_skills if ms.lower() in p_text)
                scored_projects.append((score, proj))

        scored_projects.sort(key=lambda x: x[0], reverse=True)
        prioritized_projects = [p for _, p in scored_projects]

        # 3. Grounded summary
        deg = master_profile.degree.value or "Candidate"
        top_skills = prioritized_skills[:3]
        skills_str = ", ".join(top_skills) if top_skills else "software development"
        summary_text = (
            f"{deg} with demonstrated project experience in {skills_str}, tailored for {job.title}."
        )

        return TailoredProfile(
            cv_id=cv_id,
            name=master_profile.name.value or "",
            email=master_profile.email.value or "",
            phone=master_profile.phone.value or "",
            summary=summary_text,
            skills=prioritized_skills,
            work_experience=list(master_profile.work_experience.value or []),
            internships=list(master_profile.internships.value or []),
            projects=prioritized_projects,
            education=list(master_profile.education.value or []),
            certifications=list(master_profile.certifications.value or []),
            achievements=list(master_profile.achievements.value or []),
        )

    def _parse_llm_json(self, raw_text: str) -> dict[str, Any] | None:
        """Parse structured JSON from LLM generation text."""
        if not raw_text or not raw_text.strip():
            return None

        clean_text = raw_text.strip()
        if "```json" in clean_text:
            match = re.search(r"```json\s*(.*?)\s*```", clean_text, re.DOTALL)
            if match:
                clean_text = match.group(1).strip()
        elif "```" in clean_text:
            match = re.search(r"```\s*(.*?)\s*```", clean_text, re.DOTALL)
            if match:
                clean_text = match.group(1).strip()

        try:
            parsed = json.loads(clean_text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        first_brace = clean_text.find("{")
        last_brace = clean_text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            try:
                parsed = json.loads(clean_text[first_brace : last_brace + 1])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        return None

    def preview_deterministic_alignment(
        self,
        job_id: str,
        cv_id: str | None = None,
    ) -> TailoringResult:
        """Explicitly requested deterministic keyword & project alignment preview (non-LLM).

        Must be explicitly requested; never automatically substituted on LLM failure.
        """
        job = self.repository.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        job_content_hash = compute_job_matching_content_hash(job)

        if cv_id:
            cv_res = self.vault_service.get_cv_document(cv_id)
            if cv_res is None:
                raise CareerStorageError(f"Specified CV document '{cv_id}' not found in vault.")
        else:
            cv_res = self.vault_service.get_master_cv()
            if cv_res is None:
                raise CareerStorageError("No active master CV document found in vault.")

        cv_doc, master_profile = cv_res

        raw_profile = self._build_deterministic_profile(master_profile, job, cv_doc.id)
        validator = ClaimProvenanceValidator(master_profile)
        claims, sanitized_profile = validator.validate_all(raw_profile)
        diffs = _compute_field_diffs(master_profile, sanitized_profile)

        return TailoringResult(
            job_id=job.id,
            job_content_hash=job_content_hash,
            master_cv_id=cv_doc.id,
            master_cv_version=cv_doc.version_number,
            tailored_profile=sanitized_profile,
            claims=claims,
            diffs=diffs,
            model_used="deterministic_preview",
            generation_summary="Explicitly requested deterministic keyword alignment preview (non-LLM).",
            generation_status="SUCCESS",
            error_category=None,
        )

    def tailor_for_job(
        self,
        job_id: str,
        cv_id: str | None = None,
        use_llm: bool = True,
        raise_on_error: bool = False,
        persist: bool = True,
    ) -> TailoringResult:
        """Produce an evidence-grounded tailored candidate profile for a target job posting.

        In accordance with Milestone 5B.1:
        - Uses local Ollama qwen2.5:3b when use_llm=True.
        - If Ollama is unavailable, times out, returns malformed output, or fails,
          returns a NO_GENERATION result with tailored_profile=None and preserves the error category.
        - Does NOT automatically fall back to deterministic alignment.
        """
        # 1. Retrieve target job posting
        job = self.repository.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        # 2. Deterministic cryptographic hash of job matching inputs
        job_content_hash = compute_job_matching_content_hash(job)

        # 3. Retrieve active master CV and candidate profile
        if cv_id:
            cv_res = self.vault_service.get_cv_document(cv_id)
            if cv_res is None:
                raise CareerStorageError(f"Specified CV document '{cv_id}' not found in vault.")
        else:
            cv_res = self.vault_service.get_master_cv()
            if cv_res is None:
                raise CareerStorageError("No active master CV document found in vault.")

        cv_doc, master_profile = cv_res

        # If deterministic preview is explicitly requested via use_llm=False
        if not use_llm or self.provider is None:
            return self.preview_deterministic_alignment(job_id=job.id, cv_id=cv_id)

        # 4. Attempt LLM generation
        error_category: str | None = None
        error_message: str = ""
        raw_tailored_profile: TailoredProfile | None = None

        try:
            facts_context = {
                "name": master_profile.name.value,
                "degree": master_profile.degree.value,
                "branch": master_profile.branch.value,
                "master_skills": master_profile.skills.value or [],
                "projects": master_profile.projects.value or [],
                "work_experience": master_profile.work_experience.value or [],
                "internships": master_profile.internships.value or [],
            }
            job_context = {
                "title": job.title,
                "required_skills": job.required_skills,
                "preferred_skills": job.preferred_skills,
                "description": job.description[:1000] if job.description else "",
            }

            prompt = (
                f"Job Target:\n{json.dumps(job_context, indent=2)}\n\n"
                f"Candidate Master Facts:\n{json.dumps(facts_context, indent=2)}\n\n"
                "Tailor the CV profile for this target job adhering strictly to the JSON schema and audit rules."
            )

            response_text = self.provider.generate(prompt=prompt, system=TAILORING_SYSTEM_PROMPT)
            parsed_json = self._parse_llm_json(response_text)

            if not parsed_json or not isinstance(parsed_json, dict) or ("skills" not in parsed_json and "projects" not in parsed_json):
                error_category = "MALFORMED_OUTPUT"
                error_message = "Ollama returned malformed, non-JSON, or empty schema output."
            else:
                raw_tailored_profile = TailoredProfile(
                    cv_id=cv_doc.id,
                    name=master_profile.name.value or "",
                    email=master_profile.email.value or "",
                    phone=master_profile.phone.value or "",
                    summary=parsed_json.get("summary"),
                    skills=parsed_json.get("skills", master_profile.skills.value or []),
                    work_experience=parsed_json.get("work_experience", list(master_profile.work_experience.value or [])),
                    internships=parsed_json.get("internships", list(master_profile.internships.value or [])),
                    projects=parsed_json.get("projects", list(master_profile.projects.value or [])),
                    education=list(master_profile.education.value or []),
                    certifications=list(master_profile.certifications.value or []),
                    achievements=list(master_profile.achievements.value or []),
                )
        except ProviderConnectionError as exc:
            error_category = "CONNECTION_ERROR"
            error_message = f"Ollama service connection failed: {exc}"
        except ProviderTimeoutError as exc:
            error_category = "TIMEOUT_ERROR"
            error_message = f"Ollama request timed out: {exc}"
        except ProviderResponseError as exc:
            error_category = "RESPONSE_ERROR"
            error_message = f"Ollama returned HTTP/response error: {exc}"
        except ProviderError as exc:
            error_category = "GENERATION_ERROR"
            error_message = f"Ollama provider failure: {exc}"
        except Exception as exc:
            error_category = "GENERATION_ERROR"
            error_message = f"Unexpected generation error: {exc.__class__.__name__}"

        # 5. Handle LLM failure: return NO_GENERATION result (never automatically fallback)
        if error_category is not None:
            logger.warning(
                "Local Ollama tailoring generation failed [error_category=%s]: %s",
                error_category,
                error_message,
            )
            if raise_on_error:
                raise TailoringGenerationError(error_message, error_category=error_category)

            return TailoringResult(
                job_id=job.id,
                job_content_hash=job_content_hash,
                master_cv_id=cv_doc.id,
                master_cv_version=cv_doc.version_number,
                tailored_profile=None,
                claims=[],
                diffs=[],
                model_used=self.model_name,
                generation_summary=error_message,
                generation_status="NO_GENERATION",
                error_category=error_category,
            )

        assert raw_tailored_profile is not None

        # 6. Audit & Validate all claims against master profile facts
        validator = ClaimProvenanceValidator(master_profile)
        claims, sanitized_profile = validator.validate_all(raw_tailored_profile)

        # 7. Compute diffs on usable draft profile
        diffs = _compute_field_diffs(master_profile, sanitized_profile)

        # 8. Persist encrypted tailored CV metadata if persist=True
        persisted_tcv_id = None
        if persist and sanitized_profile is not None:
            try:
                saved_record = self.repository.save_tailored_cv(
                    job_id=job.id,
                    master_cv_id=cv_doc.id,
                    tailored_profile=sanitized_profile,
                    claims=claims,
                    diffs=diffs,
                    model_used=self.model_name,
                )
                if saved_record is not None:
                    persisted_tcv_id = getattr(saved_record, "id", None)
            except Exception as exc:
                logger.warning("Failed to persist tailored CV record: %s", exc)

        return TailoringResult(
            job_id=job.id,
            job_content_hash=job_content_hash,
            master_cv_id=cv_doc.id,
            master_cv_version=cv_doc.version_number,
            tailored_profile=sanitized_profile,
            claims=claims,
            diffs=diffs,
            model_used=self.model_name,
            generation_summary=f"Successfully generated via local LLM ({self.model_name}).",
            generation_status="SUCCESS",
            error_category=None,
            tailored_cv_id=persisted_tcv_id,
        )
