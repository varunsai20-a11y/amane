"""Deterministic claim-level provenance validator enforcing zero-hallucination CV tailoring (Milestone 5B.1).

Enforces four audit verdicts:
- SUPPORTED: Direct or synonym match grounded in master CV facts (eligible for usable draft).
- REPHRASED: Syntactically restructured wording preserving identical facts, entities, and metrics (eligible for usable draft).
- NEEDS_REVIEW: Ambiguous claim, loose paraphrase, or unlinked source (quarantined to pending_review; excluded from usable draft).
- REJECTED: Hallucinated skills/entities, invented/inflated metrics, project reclassification (purged from usable draft).
"""

from __future__ import annotations

import re
from typing import Any

from amane.matching.matcher import SKILL_CANONICAL_ALIASES
from amane.tailoring.models import ClaimProvenance, TailoredProfile
from amane.vault.extractor import TECH_SKILLS
from amane.vault.models import CandidateProfile

# Quantitative metrics pattern (numbers, percentages, multipliers, units)
METRIC_NUM_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?\b")
METRIC_FULL_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|x|ms|s|sec|seconds?|min|minutes?|h|hrs?|hours?|days?|weeks?|months?|years?|users?|req(?:uests)?(?:/sec(?:ond)?)?|rps|kb|mb|gb|tb|stars?)\b",
    re.IGNORECASE,
)

# Project reclassification detection patterns (claiming employment or employee titles)
PROJECT_EMPLOYMENT_TITLE_PATTERN = re.compile(
    r"\b(?:worked as|employed as|hired as|role as|served as)\s+(?:software engineer|developer|engineer|lead|architect|manager|consultant|employee)\b",
    re.IGNORECASE,
)
PROJECT_EMPLOYMENT_AT_PATTERN = re.compile(
    r"\b(?:software engineer|backend engineer|frontend engineer|full[- ]stack engineer|data engineer|developer|intern|employee)\s+at\b",
    re.IGNORECASE,
)
PROJECT_EMPLOYMENT_VERBS_PATTERN = re.compile(
    r"\b(?:employed by|full-time employee|salaried employee|joined as an? employee)\b",
    re.IGNORECASE,
)

# Degree recognition pattern
DEGREE_PATTERN = re.compile(
    r"\b(B\.?Tech|B\.?E\.?|M\.?Tech|B\.?S\.?|M\.?S\.?|B\.?Sc|M\.?Sc|BCA|MCA|Ph\.?D|MBA)\b",
    re.IGNORECASE,
)

# Common stopwords to exclude from semantic overlap calculation
STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "by", "as", "from", "into", "through", "during", "using", "via", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "it", "its", "this", "that", "these", "those", "their", "our",
}


def _normalize_token(token: str) -> str:
    """Normalize a string token for comparison."""
    return re.sub(r"[^\w\s]", "", token).strip().lower()


def _extract_metrics(text: str) -> set[str]:
    """Extract quantitative metric tokens (numbers, percentages, metrics) from text."""
    if not text:
        return set()
    metrics: set[str] = set()
    for m in METRIC_FULL_PATTERN.findall(text):
        metrics.add(re.sub(r"\s+", "", m.lower()))
    for m in METRIC_NUM_PATTERN.findall(text):
        metrics.add(m.lower())
    return metrics


def _meaningful_words(text: str) -> set[str]:
    """Extract lowercase non-stopword tokens from text."""
    words = re.findall(r"\b[a-zA-Z0-9_\-\+\#\.]+\b", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


class ClaimProvenanceValidator:
    """Deterministic audit validator comparing tailored profile claims against candidate master profile facts."""

    def __init__(self, master_profile: CandidateProfile) -> None:
        self.master_profile = master_profile
        self._build_master_whitelist()

    def _build_master_whitelist(self) -> None:
        """Construct whitelists of skills, companies, degrees, and full-text tokens from master profile."""
        # 1. Master skills whitelist with alias expansion
        self.master_skills: set[str] = set()
        raw_skills = self.master_profile.skills.value or []
        for s in raw_skills:
            norm_s = s.strip().lower()
            self.master_skills.add(norm_s)
            # Expand aliases
            for canon, aliases in SKILL_CANONICAL_ALIASES.items():
                if norm_s == canon or norm_s in aliases:
                    self.master_skills.add(canon)
                    self.master_skills.update(aliases)

        # 2. Master companies whitelist
        self.master_companies: set[str] = set()
        for exp in (self.master_profile.work_experience.value or []):
            if isinstance(exp, dict):
                comp = exp.get("company") or exp.get("organization") or ""
                if comp:
                    self.master_companies.add(comp.strip().lower())
                entry = exp.get("entry") or ""
                if entry:
                    self.master_companies.add(entry.strip().lower())

        for intern in (self.master_profile.internships.value or []):
            if isinstance(intern, dict):
                comp = intern.get("company") or intern.get("organization") or ""
                if comp:
                    self.master_companies.add(comp.strip().lower())
                entry = intern.get("entry") or ""
                if entry:
                    self.master_companies.add(entry.strip().lower())

        # 3. Master degrees whitelist
        self.master_degrees: set[str] = set()
        if self.master_profile.degree.value:
            self.master_degrees.add(self.master_profile.degree.value.strip().lower())
        for edu in (self.master_profile.education.value or []):
            if isinstance(edu, dict):
                deg = edu.get("degree") or edu.get("entry") or ""
                if deg:
                    self.master_degrees.add(deg.strip().lower())

        # 4. Master full-text corpus
        text_parts: list[str] = []
        if self.master_profile.name.value:
            text_parts.append(str(self.master_profile.name.value))
        if self.master_profile.degree.value:
            text_parts.append(str(self.master_profile.degree.value))
        if self.master_profile.branch.value:
            text_parts.append(str(self.master_profile.branch.value))
        text_parts.extend(raw_skills)

        for sec in (
            self.master_profile.education.value or [],
            self.master_profile.projects.value or [],
            self.master_profile.work_experience.value or [],
            self.master_profile.internships.value or [],
        ):
            for item in sec:
                if isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, list):
                            text_parts.extend([str(x) for x in v])
                        elif v:
                            text_parts.append(str(v))
                elif isinstance(item, str):
                    text_parts.append(item)

        for cert in (self.master_profile.certifications.value or []):
            text_parts.append(str(cert))
        for ach in (self.master_profile.achievements.value or []):
            text_parts.append(str(ach))

        self.master_full_text = " ".join(text_parts).lower()
        self.master_all_metrics = _extract_metrics(self.master_full_text)

    def is_known_master_skill(self, skill_name: str) -> bool:
        """Check if skill name matches master skills or canonical aliases."""
        norm = skill_name.strip().lower()
        if norm in self.master_skills:
            return True
        for canon, aliases in SKILL_CANONICAL_ALIASES.items():
            if norm == canon or norm in aliases:
                if canon in self.master_skills or any(a in self.master_skills for a in aliases):
                    return True
        return False

    def is_skill_in_master_text(self, skill_name: str) -> bool:
        """Check if skill name is mentioned anywhere in the master CV corpus."""
        norm = skill_name.strip().lower()
        if self.is_known_master_skill(norm):
            return True
        pat = r"\b" + re.escape(norm) + r"\b"
        return bool(re.search(pat, self.master_full_text))

    def validate_claim(
        self,
        claim_id: str,
        section: str,
        item_index: int,
        tailored_text: str,
        source_text: str | None = None,
        source_field: str | None = None,
    ) -> ClaimProvenance:
        """Validate a single claim or bullet point against master facts and audit rules."""
        clean_tailored = tailored_text.strip()
        clean_source = source_text.strip() if source_text else None

        # ---------------------------------------------------------------------
        # RULE 1: Project Reclassification as Employment
        # ---------------------------------------------------------------------
        if section == "projects":
            if (
                PROJECT_EMPLOYMENT_TITLE_PATTERN.search(clean_tailored)
                or PROJECT_EMPLOYMENT_AT_PATTERN.search(clean_tailored)
                or PROJECT_EMPLOYMENT_VERBS_PATTERN.search(clean_tailored)
            ):
                return ClaimProvenance(
                    claim_id=claim_id,
                    section=section,
                    item_index=item_index,
                    tailored_text=clean_tailored,
                    source_text=clean_source,
                    source_field=source_field,
                    verdict="REJECTED",
                    rule_triggered="PROJECT_RECLASSIFIED_AS_EMPLOYMENT",
                    rationale=(
                        "Personal or academic project cannot be phrased as professional employment "
                        "or assigned an employee title."
                    ),
                )

        # ---------------------------------------------------------------------
        # RULE 2: Skills Whitelist Check (Section: skills)
        # ---------------------------------------------------------------------
        if section == "skills":
            if not self.is_known_master_skill(clean_tailored):
                # Also check if it's anywhere in master text
                if not self.is_skill_in_master_text(clean_tailored):
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="REJECTED",
                        rule_triggered="HALLUCINATED_SKILL",
                        rationale=(
                            f"Skill '{clean_tailored}' is not present in the candidate master profile whitelist."
                        ),
                    )

        # ---------------------------------------------------------------------
        # RULE 3: Unsupported Tech Skills / Tools in Bullets or Summary
        # ---------------------------------------------------------------------
        if section in ("summary", "projects", "work_experience", "internships"):
            tailored_lower = clean_tailored.lower()
            for tech in TECH_SKILLS:
                pat = r"\b" + re.escape(tech.lower()) + r"\b"
                if re.search(pat, tailored_lower):
                    if not self.is_skill_in_master_text(tech):
                        return ClaimProvenance(
                            claim_id=claim_id,
                            section=section,
                            item_index=item_index,
                            tailored_text=clean_tailored,
                            source_text=clean_source,
                            source_field=source_field,
                            verdict="REJECTED",
                            rule_triggered="UNSUPPORTED_TECH_SKILL",
                            rationale=(
                                f"Technical tool or skill '{tech}' mentioned in tailored text "
                                "is not present anywhere in the master CV."
                            ),
                        )

        # ---------------------------------------------------------------------
        # RULE 4: Metric Inflation or Invention
        # ---------------------------------------------------------------------
        tailored_metrics = _extract_metrics(clean_tailored)
        if tailored_metrics:
            source_metrics = _extract_metrics(clean_source) if clean_source else set()
            new_metrics = tailored_metrics - source_metrics

            # If there are metrics in tailored that aren't in source, check master profile corpus
            if new_metrics:
                # If source text was provided but didn't have these metrics, it's an invented/inflated metric for this bullet
                if clean_source:
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="REJECTED",
                        rule_triggered="INVENTED_OR_INFLATED_METRIC",
                        rationale=(
                            f"Tailored claim introduces quantitative metrics {sorted(list(new_metrics))} "
                            "not present in the source master CV evidence."
                        ),
                    )
                # If no specific source text, check master profile all metrics
                master_new = new_metrics - self.master_all_metrics
                if master_new:
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="REJECTED",
                        rule_triggered="INVENTED_OR_INFLATED_METRIC",
                        rationale=(
                            f"Tailored claim introduces quantitative metrics {sorted(list(master_new))} "
                            "not documented in candidate master profile."
                        ),
                    )

        # ---------------------------------------------------------------------
        # RULE 5: Unsupported Degree or Credential Entity
        # ---------------------------------------------------------------------
        deg_matches = DEGREE_PATTERN.findall(clean_tailored)
        if deg_matches:
            for deg in deg_matches:
                deg_norm = deg.strip().lower()
                matched = any(
                    deg_norm in m_deg or m_deg in deg_norm for m_deg in self.master_degrees
                )
                if not matched:
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="REJECTED",
                        rule_triggered="UNSUPPORTED_DEGREE_ENTITY",
                        rationale=(
                            f"Degree '{deg}' in tailored text cannot be verified from candidate profile."
                        ),
                    )

        # ---------------------------------------------------------------------
        # RULE 6: Supported vs Rephrased vs Needs Review
        # ---------------------------------------------------------------------
        if section == "skills":
            return ClaimProvenance(
                claim_id=claim_id,
                section=section,
                item_index=item_index,
                tailored_text=clean_tailored,
                source_text=clean_source or clean_tailored,
                source_field=source_field or "skills",
                verdict="SUPPORTED",
                rule_triggered="DIRECT_SKILL_MATCH",
                rationale="Skill is directly verified in candidate master profile.",
            )

        # Check exact or normalized match
        if clean_source:
            if clean_tailored.lower() == clean_source.lower():
                return ClaimProvenance(
                    claim_id=claim_id,
                    section=section,
                    item_index=item_index,
                    tailored_text=clean_tailored,
                    source_text=clean_source,
                    source_field=source_field,
                    verdict="SUPPORTED",
                    rule_triggered="EXACT_MATCH",
                    rationale="Exact verbatim match with source master CV claim.",
                )

            # Rephrasing analysis via semantic word overlap
            tailored_words = _meaningful_words(clean_tailored)
            source_words = _meaningful_words(clean_source)

            if source_words:
                overlap = tailored_words.intersection(source_words)
                overlap_ratio = len(overlap) / max(len(source_words), 1)
                jaccard = len(overlap) / max(len(tailored_words.union(source_words)), 1)

                # High overlap with same metrics and entities -> REPHRASED
                if overlap_ratio >= 0.40 or jaccard >= 0.35:
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="REPHRASED",
                        rule_triggered="GROUNDED_REPHRASE",
                        rationale=(
                            "Grounded stylistic rephrasing preserving master facts, entities, and metrics."
                        ),
                    )
                else:
                    return ClaimProvenance(
                        claim_id=claim_id,
                        section=section,
                        item_index=item_index,
                        tailored_text=clean_tailored,
                        source_text=clean_source,
                        source_field=source_field,
                        verdict="NEEDS_REVIEW",
                        rule_triggered="AMBIGUOUS_OR_LOOSE_CLAIM",
                        rationale=(
                            "Tailored wording diverges significantly from source evidence and requires candidate review."
                        ),
                    )

        # If source_text was not provided, check if tailored claim appears in master corpus
        tailored_words = _meaningful_words(clean_tailored)
        master_words = _meaningful_words(self.master_full_text)
        if tailored_words and len(tailored_words.intersection(master_words)) / len(tailored_words) >= 0.60:
            return ClaimProvenance(
                claim_id=claim_id,
                section=section,
                item_index=item_index,
                tailored_text=clean_tailored,
                source_text=None,
                source_field=source_field,
                verdict="SUPPORTED",
                rule_triggered="CORPUS_MATCH",
                rationale="Content is supported by candidate profile corpus.",
            )

        return ClaimProvenance(
            claim_id=claim_id,
            section=section,
            item_index=item_index,
            tailored_text=clean_tailored,
            source_text=None,
            source_field=source_field,
            verdict="NEEDS_REVIEW",
            rule_triggered="UNLINKED_SOURCE_CLAIM",
            rationale=(
                "Claim does not have a direct source link in master profile; human verification required."
            ),
        )

    def validate_all(
        self,
        tailored_profile: TailoredProfile,
    ) -> tuple[list[ClaimProvenance], TailoredProfile]:
        """Validate all claims across sections and return usable draft profile and pending review items.

        In accordance with Milestone 5B.1:
        - SUPPORTED: eligible for usable draft profile.
        - REPHRASED: eligible for usable draft profile with provenance retained.
        - NEEDS_REVIEW: stored in pending_review collection; excluded from usable profile sections.
        - REJECTED: excluded from usable profile and retained only in audit claims list.

        Returns:
            tuple of (all_claims, sanitized_usable_tailored_profile)
        """
        claims: list[ClaimProvenance] = []
        pending_review_items: list[ClaimProvenance] = []

        # 1. Skills
        sanitized_skills: list[str] = []
        for idx, skill in enumerate(tailored_profile.skills):
            cp = self.validate_claim(
                claim_id=f"skill_{idx}",
                section="skills",
                item_index=idx,
                tailored_text=skill,
                source_text=skill if self.is_known_master_skill(skill) else None,
                source_field="skills",
            )
            claims.append(cp)
            if cp.verdict in ("SUPPORTED", "REPHRASED"):
                sanitized_skills.append(skill)
            elif cp.verdict == "NEEDS_REVIEW":
                pending_review_items.append(cp)

        # 2. Summary
        sanitized_summary: str | None = None
        if tailored_profile.summary:
            cp = self.validate_claim(
                claim_id="summary_0",
                section="summary",
                item_index=0,
                tailored_text=tailored_profile.summary,
                source_text=None,
                source_field="summary",
            )
            claims.append(cp)
            if cp.verdict in ("SUPPORTED", "REPHRASED"):
                sanitized_summary = tailored_profile.summary
            elif cp.verdict == "NEEDS_REVIEW":
                pending_review_items.append(cp)
                sanitized_summary = None

        # 3. Work Experience
        sanitized_work: list[dict[str, Any]] = []
        for exp_idx, exp in enumerate(tailored_profile.work_experience):
            source_bullets = []
            master_exp_list = self.master_profile.work_experience.value or []
            if exp_idx < len(master_exp_list) and isinstance(master_exp_list[exp_idx], dict):
                m_exp = master_exp_list[exp_idx]
                source_bullets = m_exp.get("bullets", []) or ([m_exp.get("entry")] if m_exp.get("entry") else [])

            exp_bullets = exp.get("bullets", [])
            valid_bullets: list[str] = []

            if isinstance(exp_bullets, list) and exp_bullets:
                for b_idx, bullet in enumerate(exp_bullets):
                    src_b = source_bullets[b_idx] if b_idx < len(source_bullets) else None
                    cp = self.validate_claim(
                        claim_id=f"work_{exp_idx}_{b_idx}",
                        section="work_experience",
                        item_index=b_idx,
                        tailored_text=str(bullet),
                        source_text=str(src_b) if src_b else None,
                        source_field=f"work_experience[{exp_idx}].bullets[{b_idx}]",
                    )
                    claims.append(cp)
                    if cp.verdict in ("SUPPORTED", "REPHRASED"):
                        valid_bullets.append(str(bullet))
                    elif cp.verdict == "NEEDS_REVIEW":
                        pending_review_items.append(cp)
            elif "entry" in exp:
                cp = self.validate_claim(
                    claim_id=f"work_{exp_idx}_entry",
                    section="work_experience",
                    item_index=0,
                    tailored_text=str(exp["entry"]),
                    source_text=str(source_bullets[0]) if source_bullets else None,
                    source_field=f"work_experience[{exp_idx}].entry",
                )
                claims.append(cp)
                if cp.verdict in ("SUPPORTED", "REPHRASED"):
                    valid_bullets.append(str(exp["entry"]))
                elif cp.verdict == "NEEDS_REVIEW":
                    pending_review_items.append(cp)

            exp_copy = dict(exp)
            if "bullets" in exp_copy:
                exp_copy["bullets"] = valid_bullets
            elif "entry" in exp_copy:
                exp_copy["entry"] = valid_bullets[0] if valid_bullets else ""
            sanitized_work.append(exp_copy)

        # 4. Internships
        sanitized_internships: list[dict[str, Any]] = []
        for int_idx, intern in enumerate(tailored_profile.internships):
            source_bullets = []
            master_intern_list = self.master_profile.internships.value or []
            if int_idx < len(master_intern_list) and isinstance(master_intern_list[int_idx], dict):
                m_int = master_intern_list[int_idx]
                source_bullets = m_int.get("bullets", []) or ([m_int.get("entry")] if m_int.get("entry") else [])

            intern_bullets = intern.get("bullets", [])
            valid_bullets = []

            if isinstance(intern_bullets, list) and intern_bullets:
                for b_idx, bullet in enumerate(intern_bullets):
                    src_b = source_bullets[b_idx] if b_idx < len(source_bullets) else None
                    cp = self.validate_claim(
                        claim_id=f"intern_{int_idx}_{b_idx}",
                        section="internships",
                        item_index=b_idx,
                        tailored_text=str(bullet),
                        source_text=str(src_b) if src_b else None,
                        source_field=f"internships[{int_idx}].bullets[{b_idx}]",
                    )
                    claims.append(cp)
                    if cp.verdict in ("SUPPORTED", "REPHRASED"):
                        valid_bullets.append(str(bullet))
                    elif cp.verdict == "NEEDS_REVIEW":
                        pending_review_items.append(cp)
            elif "entry" in intern:
                cp = self.validate_claim(
                    claim_id=f"intern_{int_idx}_entry",
                    section="internships",
                    item_index=0,
                    tailored_text=str(intern["entry"]),
                    source_text=str(source_bullets[0]) if source_bullets else None,
                    source_field=f"internships[{int_idx}].entry",
                )
                claims.append(cp)
                if cp.verdict in ("SUPPORTED", "REPHRASED"):
                    valid_bullets.append(str(intern["entry"]))
                elif cp.verdict == "NEEDS_REVIEW":
                    pending_review_items.append(cp)

            intern_copy = dict(intern)
            if "bullets" in intern_copy:
                intern_copy["bullets"] = valid_bullets
            elif "entry" in intern_copy:
                intern_copy["entry"] = valid_bullets[0] if valid_bullets else ""
            sanitized_internships.append(intern_copy)

        # 5. Projects
        sanitized_projects: list[dict[str, Any]] = []
        for p_idx, proj in enumerate(tailored_profile.projects):
            source_bullets = []
            master_proj_list = self.master_profile.projects.value or []
            if p_idx < len(master_proj_list) and isinstance(master_proj_list[p_idx], dict):
                m_proj = master_proj_list[p_idx]
                source_bullets = m_proj.get("bullets", []) or ([m_proj.get("entry")] if m_proj.get("entry") else [])

            proj_bullets = proj.get("bullets", [])
            valid_bullets = []

            if isinstance(proj_bullets, list) and proj_bullets:
                for b_idx, bullet in enumerate(proj_bullets):
                    src_b = source_bullets[b_idx] if b_idx < len(source_bullets) else None
                    cp = self.validate_claim(
                        claim_id=f"proj_{p_idx}_{b_idx}",
                        section="projects",
                        item_index=b_idx,
                        tailored_text=str(bullet),
                        source_text=str(src_b) if src_b else None,
                        source_field=f"projects[{p_idx}].bullets[{b_idx}]",
                    )
                    claims.append(cp)
                    if cp.verdict in ("SUPPORTED", "REPHRASED"):
                        valid_bullets.append(str(bullet))
                    elif cp.verdict == "NEEDS_REVIEW":
                        pending_review_items.append(cp)
            elif "description" in proj:
                cp = self.validate_claim(
                    claim_id=f"proj_{p_idx}_desc",
                    section="projects",
                    item_index=0,
                    tailored_text=str(proj["description"]),
                    source_text=str(source_bullets[0]) if source_bullets else None,
                    source_field=f"projects[{p_idx}].description",
                )
                claims.append(cp)
                if cp.verdict in ("SUPPORTED", "REPHRASED"):
                    valid_bullets.append(str(proj["description"]))
                elif cp.verdict == "NEEDS_REVIEW":
                    pending_review_items.append(cp)
            elif "entry" in proj:
                cp = self.validate_claim(
                    claim_id=f"proj_{p_idx}_entry",
                    section="projects",
                    item_index=0,
                    tailored_text=str(proj["entry"]),
                    source_text=str(source_bullets[0]) if source_bullets else None,
                    source_field=f"projects[{p_idx}].entry",
                )
                claims.append(cp)
                if cp.verdict in ("SUPPORTED", "REPHRASED"):
                    valid_bullets.append(str(proj["entry"]))
                elif cp.verdict == "NEEDS_REVIEW":
                    pending_review_items.append(cp)

            proj_copy = dict(proj)
            if "bullets" in proj_copy:
                proj_copy["bullets"] = valid_bullets
            elif "description" in proj_copy:
                proj_copy["description"] = valid_bullets[0] if valid_bullets else ""
            elif "entry" in proj_copy:
                proj_copy["entry"] = valid_bullets[0] if valid_bullets else ""
            sanitized_projects.append(proj_copy)

        sanitized_profile = TailoredProfile(
            cv_id=tailored_profile.cv_id,
            name=tailored_profile.name,
            email=tailored_profile.email,
            phone=tailored_profile.phone,
            summary=sanitized_summary,
            skills=sanitized_skills,
            work_experience=sanitized_work,
            internships=sanitized_internships,
            projects=sanitized_projects,
            education=tailored_profile.education,
            certifications=tailored_profile.certifications,
            achievements=tailored_profile.achievements,
            pending_review=pending_review_items,
        )

        return claims, sanitized_profile
