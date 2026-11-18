"""High-level MatchingService orchestrating CV decryption, extraction, matching, trust integration, and persistence (Milestone 4A)."""

from __future__ import annotations

import json
from typing import Any

from amane.matching.extractor import RequirementExtractor, compute_job_matching_content_hash
from amane.matching.matcher import DeterministicMatcher
from amane.matching.models import (
    EligibilityEvaluation,
    ExtractedRequirement,
    JobMatchResult,
    MatchScoreBreakdown,
    RequirementMatch,
    get_utc_now_iso,
)
from amane.matching.scorer import ExplainableScorer, SCORING_METHODOLOGY_VERSION
from amane.storage.career_repository import CareerRepository, JobNotFoundError, JobPosting
from amane.vault.service import CVVaultService


class MatchingError(Exception):
    """Base error for matching engine operations."""


class MissingMasterCVError(MatchingError):
    """Raised when matching is requested but no active master CV exists in the vault."""


class MatchingService:
    """Orchestrates deterministic job-to-candidate matching, caching, and recommendations."""

    def __init__(
        self,
        repository: CareerRepository,
        vault_service: CVVaultService | None = None,
        extractor: RequirementExtractor | None = None,
        matcher: DeterministicMatcher | None = None,
        scorer: ExplainableScorer | None = None,
    ) -> None:
        self._repo = repository
        self._vault = vault_service or CVVaultService(repository=repository)
        self._extractor = extractor or RequirementExtractor()
        self._matcher = matcher or DeterministicMatcher()
        self._scorer = scorer or ExplainableScorer()

    def match_job(
        self,
        job_id: str,
        cv_id: str | None = None,
        force_refresh: bool = False,
    ) -> JobMatchResult:
        """Calculate or retrieve an explainable match between a job posting and a CV profile.

        Rules:
        - Resolves master CV if cv_id is omitted; fails gracefully if no CV exists.
        - Checks cached match using job_content_hash, cv_version_number, and scoring_version.
        - Persists fresh results to SQLite job_matches without mutating historical rows.
        - Integrates verification status without conflating relevance with employer legitimacy.
        """
        # 1. Resolve CV and decrypt CandidateProfile
        if cv_id:
            cv_bundle = self._vault.get_cv_document(cv_id)
        else:
            cv_bundle = self._vault.get_master_cv()

        if cv_bundle is None:
            raise MissingMasterCVError(
                "No active master CV found in vault. Please import and review a CV using '/vault import <path>' first."
            )

        cv_doc, profile = cv_bundle

        # 2. Retrieve JobPosting
        job = self._repo.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        # 3. Compute matching-relevant job content hash
        job_content_hash = compute_job_matching_content_hash(job)

        # 4. Check cache if not forcing refresh
        if not force_refresh:
            cached_match = self._repo.get_match(
                job_id=job.id,
                cv_id=cv_doc.id,
                scoring_version=SCORING_METHODOLOGY_VERSION,
                job_content_hash=job_content_hash,
            )
            if cached_match and cached_match.cv_version_number == cv_doc.version_number:
                # Reconstruct JobMatchResult from cached match record
                return self._reconstruct_cached_result(job, cv_doc, cached_match)

        # 5. Extract structured requirements and responsibilities
        requirements, responsibilities = self._extractor.extract(job)

        # 6. Deterministic Matching against decrypted profile (with seniority & contextual rules)
        req_matches, resp_matches, eligibility, seniority = self._matcher.match_all(
            requirements=requirements,
            responsibilities=responsibilities,
            profile=profile,
            job=job,
        )

        # 7. Score Calculation (v2.0.0 with sparsity dampener, seniority caps)
        score_breakdown = self._scorer.calculate_score(
            matches=req_matches,
            eligibility=eligibility,
            seniority=seniority,
            responsibilities=resp_matches,
        )

        # 8. Trust & Verification Integration
        latest_ver = self._repo.get_latest_verification(job.id)
        ver_status = latest_ver.verification_status if latest_ver else "UNKNOWN"
        is_stale = False
        if latest_ver:
            try:
                ev_data = json.loads(latest_ver.evidence_data) if isinstance(latest_ver.evidence_data, str) else (latest_ver.evidence_data or {})
            except Exception:
                ev_data = {}
            is_stale = bool(ev_data.get("retained_stale_status")) or latest_ver.requisition_active_status in ("UNREACHABLE", "UNKNOWN")

        # 9. Persist match record in job_matches table
        analysis_payload = {
            "score_breakdown": score_breakdown.to_dict(),
            "requirements": [m.to_dict() for m in req_matches],
            "responsibilities": [m.to_dict() for m in resp_matches],
            "eligibility": eligibility.to_dict(),
            "verification_status": ver_status,
            "is_stale_verification": is_stale,
        }

        self._repo.record_match(
            job_id=job.id,
            cv_id=cv_doc.id,
            match_score=score_breakdown.overall_score,
            matched_skills=score_breakdown.matched_skills,
            missing_skills=score_breakdown.missing_skills,
            eligibility_verdict=eligibility.verdict,
            analysis_breakdown=analysis_payload,
            scoring_version=SCORING_METHODOLOGY_VERSION,
            job_content_hash=job_content_hash,
            cv_version_number=cv_doc.version_number,
            seniority_verdict=seniority.verdict if seniority else "UNKNOWN",
            role_seniority=seniority.role_seniority if seniority else "UNKNOWN",
            candidate_seniority=seniority.candidate_seniority if seniority else "UNKNOWN",
            posting_sufficiency=score_breakdown.posting_evidence_sufficiency,
            candidate_completeness=score_breakdown.candidate_evidence_completeness,
        )

        return JobMatchResult(
            job_id=job.id,
            cv_id=cv_doc.id,
            cv_version_number=cv_doc.version_number,
            job_content_hash=job_content_hash,
            scoring_version=SCORING_METHODOLOGY_VERSION,
            score_breakdown=score_breakdown,
            requirement_matches=req_matches,
            responsibility_matches=resp_matches,
            eligibility=eligibility,
            verification_status=ver_status,
            is_stale_verification=is_stale,
            created_at=get_utc_now_iso(),
            seniority=seniority,
            posting_evidence_sufficiency=score_breakdown.posting_evidence_sufficiency,
            candidate_evidence_completeness=score_breakdown.candidate_evidence_completeness,
            responsibility_alignment=score_breakdown.responsibility_alignment,
        )

    def list_recommendations(
        self,
        cv_id: str | None = None,
        limit: int = 20,
        include_unverified: bool = True,
    ) -> list[tuple[JobPosting, JobMatchResult]]:
        """Rank and return relevant job matches for the master CV (Milestones 4D & 4D.1).

        Rules:
        - Job-Level Deduplication: Exactly one recommendation per logical job posting based on
          (ats_provider, external_job_id), canonical_url, and dedup_fingerprint. Distinct requisitions
          with similar titles or employers are never merged.
        - Latest Valid Match Selection: Always selects or calculates the latest match matching current
          scoring methodology (v2.0.0), job content hash, and active CV version. Historical v1.0.0 rows
          are preserved in DB but never presented as separate recommendations.
        - Excludes EXPIRED and SUSPICIOUS postings from ordinary recommendations.
        - Insufficient evidence (match_score=None): Visibly classified as INSUFFICIENT_EVIDENCE,
          placed below all scored viable opportunities, excluded if eligibility status is INELIGIBLE.
        - Approved Ranking Precedence:
          Group 2: Viable Scored Opportunities (has valid numerical score, candidate not INELIGIBLE)
            1. Seniority compatibility (COMPATIBLE > STRETCH > UNCERTAIN > MISMATCH)
            2. Valid numerical match score (100..0)
            3. Eligibility (ELIGIBLE > UNCERTAIN)
            4. Employer verification (VERIFIED > PARTIALLY_VERIFIED > STALE > UNVERIFIED > UNKNOWN)
            5. Discovery recency & deterministic tie-breaking (discovered_at DESC, id DESC)
          Group 1: Viable Insufficient-Evidence Opportunities (match_score is None, candidate not INELIGIBLE)
            1. Employer verification (VERIFIED > PARTIALLY_VERIFIED > STALE > UNVERIFIED > UNKNOWN)
            2. Seniority compatibility (COMPATIBLE > STRETCH > UNCERTAIN > MISMATCH)
            3. Eligibility (ELIGIBLE > UNCERTAIN)
            4. Discovery recency & deterministic tie-breaking (discovered_at DESC, id DESC)
          Group 0: Ineligible Opportunities (candidate is INELIGIBLE; disqualified from viable recommendations)
        """
        if cv_id:
            cv_bundle = self._vault.get_cv_document(cv_id)
        else:
            cv_bundle = self._vault.get_master_cv()

        if cv_bundle is None:
            raise MissingMasterCVError("No active master CV found in vault.")

        cv_doc, _ = cv_bundle

        # 1. Retrieve all active job postings ordered deterministically
        job_rows = self._repo._conn.execute(
            "SELECT * FROM job_postings WHERE is_active = 1 ORDER BY discovered_at DESC, id DESC;"
        ).fetchall()

        # 2. Job-level deduplication tracking
        seen_ats_keys: set[tuple[str, str]] = set()
        seen_canonical_urls: set[str] = set()
        seen_fingerprints: set[str] = set()
        seen_source_urls: set[tuple[str, str]] = set()
        seen_job_ids: set[str] = set()

        deduped_jobs: list[JobPosting] = []

        for row in job_rows:
            job = self._repo._row_to_job_posting(row)
            if not job or job.id in seen_job_ids:
                continue

            # Check logical deduplication identifiers
            is_duplicate = False

            # (A) ATS provider + external_job_id
            ats_key = None
            if job.ats_provider and job.external_job_id:
                ats_key = (job.ats_provider.lower().strip(), job.external_job_id.strip())
                if ats_key in seen_ats_keys:
                    is_duplicate = True

            # (B) Canonical URL
            canon_url = None
            if not is_duplicate and job.canonical_url and job.canonical_url.strip():
                canon_url = job.canonical_url.strip().lower()
                if canon_url in seen_canonical_urls:
                    is_duplicate = True

            # (C) Deduplication fingerprint
            fp = None
            if not is_duplicate and job.dedup_fingerprint and job.dedup_fingerprint.strip():
                fp = job.dedup_fingerprint.strip()
                if fp in seen_fingerprints:
                    is_duplicate = True

            # (D) Source platform + source URL
            src_key = None
            if not is_duplicate and job.source_platform and job.source_url:
                src_key = (job.source_platform.lower().strip(), job.source_url.strip().lower())
                if src_key in seen_source_urls:
                    is_duplicate = True

            if is_duplicate:
                continue

            # Record logical posting identifiers
            seen_job_ids.add(job.id)
            if ats_key:
                seen_ats_keys.add(ats_key)
            if canon_url:
                seen_canonical_urls.add(canon_url)
            if fp:
                seen_fingerprints.add(fp)
            if src_key:
                seen_source_urls.add(src_key)

            deduped_jobs.append(job)

        # 3. Evaluate match per deduplicated logical job posting
        results: list[tuple[JobPosting, JobMatchResult]] = []

        for job in deduped_jobs:
            try:
                # match_job retrieves latest valid v2.0.0 match or evaluates freshly
                res = self.match_job(job.id, cv_id=cv_doc.id)

                # Refinement: Exclude EXPIRED and SUSPICIOUS from ordinary ranked recommendations
                if res.verification_status in ("EXPIRED", "SUSPICIOUS"):
                    continue
                if not include_unverified and res.verification_status == "UNVERIFIED":
                    continue

                # Insufficient evidence handling:
                # If score is None and candidate is INELIGIBLE, do not present in recommendations
                if res.score_breakdown.overall_score is None and res.eligibility.verdict == "INELIGIBLE":
                    continue

                results.append((job, res))
            except Exception:
                continue

        # 4. Approved Ranking Precedence (Milestone 4D.1):
        # Tier partitioning:
        # Group 2: Viable Scored Opportunities (has valid numerical score, candidate not INELIGIBLE)
        # Group 1: Viable Insufficient-Evidence Opportunities (match_score is None, candidate not INELIGIBLE)
        # Group 0: Ineligible Opportunities (candidate is INELIGIBLE; disqualified from viable recommendations)
        sen_rank_map = {
            "COMPATIBLE": 3,
            "STRETCH": 2,
            "UNCERTAIN": 1,
            "MISMATCH": 0,
        }

        elig_rank_map = {
            "ELIGIBLE": 2,
            "UNCERTAIN": 1,
            "INELIGIBLE": 0,
        }

        verif_rank_map = {
            "VERIFIED": 4,
            "PARTIALLY_VERIFIED": 3,
            "UNVERIFIED": 1,
            "UNKNOWN": 0,
        }

        def _sort_key(item: tuple[JobPosting, JobMatchResult]) -> tuple[Any, ...]:
            j, res = item
            score = res.score_breakdown.overall_score
            has_score = score is not None
            is_ineligible = res.eligibility.verdict == "INELIGIBLE"

            sen_verdict = res.seniority.verdict if res.seniority else "COMPATIBLE"
            sen_weight = sen_rank_map.get(sen_verdict, 1)

            elig_weight = elig_rank_map.get(res.eligibility.verdict, 1)

            v_status = res.verification_status or "UNKNOWN"
            if res.is_stale_verification:
                verif_weight = 2  # Stale verified/partially verified
            else:
                verif_weight = verif_rank_map.get(v_status, 0)

            recency = j.discovered_at or j.posted_at or ""
            job_id = j.id

            if is_ineligible:
                # Group 0: Disqualified tier: cannot rank above any viable opportunity
                return (0, sen_weight, score if score is not None else -1, elig_weight, verif_weight, recency, job_id)
            elif not has_score:
                # Group 1: Viable insufficient-evidence opportunities (placed below all scored viable opportunities)
                # Deterministic ordering using trust, seniority, eligibility, recency, and stable ID
                return (1, verif_weight, sen_weight, elig_weight, 0, recency, job_id)
            else:
                # Group 2: Viable scored recommendations (approved 5-tier ranking methodology)
                # 1. Seniority compatibility (COMPATIBLE > STRETCH > UNCERTAIN > MISMATCH)
                # 2. Numerical match score (100..0)
                # 3. Eligibility (ELIGIBLE > UNCERTAIN)
                # 4. Employer verification (VERIFIED > PARTIALLY_VERIFIED > STALE > UNVERIFIED > UNKNOWN)
                # 5. Discovery recency & deterministic ID (discovered_at DESC, id DESC)
                return (2, sen_weight, score, elig_weight, verif_weight, recency, job_id)

        results.sort(key=_sort_key, reverse=True)
        return results[:limit]

    def _reconstruct_cached_result(
        self, job: JobPosting, cv_doc: Any, cached_match: Any
    ) -> JobMatchResult:
        """Reconstruct a JobMatchResult from a cached database match row."""
        try:
            breakdown = (
                json.loads(cached_match.analysis_breakdown)
                if isinstance(cached_match.analysis_breakdown, str)
                else cached_match.analysis_breakdown
            )
        except Exception:
            breakdown = {}

        sb_data = breakdown.get("score_breakdown", {})
        score_breakdown = MatchScoreBreakdown.from_dict(sb_data) if sb_data else MatchScoreBreakdown(
            overall_score=cached_match.match_score,
            required_coverage=None,
            preferred_coverage=None,
            eligibility_verdict=cached_match.eligibility_verdict,
            evidence_completeness=0.0,
            scoring_version=cached_match.scoring_version or "1.0.0",
        )

        req_matches = [
            RequirementMatch.from_dict(m) for m in breakdown.get("requirements", [])
        ]
        resp_matches = [
            RequirementMatch.from_dict(m) for m in breakdown.get("responsibilities", [])
        ]
        eligibility = EligibilityEvaluation.from_dict(breakdown.get("eligibility", {}))

        return JobMatchResult(
            job_id=job.id,
            cv_id=cv_doc.id,
            cv_version_number=cached_match.cv_version_number or cv_doc.version_number,
            job_content_hash=cached_match.job_content_hash or "",
            scoring_version=cached_match.scoring_version or "1.0.0",
            score_breakdown=score_breakdown,
            requirement_matches=req_matches,
            responsibility_matches=resp_matches,
            eligibility=eligibility,
            verification_status=breakdown.get("verification_status", "UNKNOWN"),
            is_stale_verification=bool(breakdown.get("is_stale_verification", False)),
            created_at=cached_match.created_at,
            seniority=score_breakdown.seniority,
            posting_evidence_sufficiency=score_breakdown.posting_evidence_sufficiency,
            candidate_evidence_completeness=score_breakdown.candidate_evidence_completeness,
            responsibility_alignment=score_breakdown.responsibility_alignment,
        )
