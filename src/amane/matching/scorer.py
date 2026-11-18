"""Explainable scoring engine calculating transparent evidence coverage (Milestone 4A)."""

from __future__ import annotations

from typing import Any

from amane.matching.models import (
    EligibilityEvaluation,
    MatchScoreBreakdown,
    RequirementMatch,
    SeniorityEvaluation,
)

SCORING_METHODOLOGY_VERSION: str = "2.0.0"
MISMATCH_SCORE_CAP: int = 40
STRETCH_SCORE_CAP: int = 70
MIN_REQUIREMENTS_FOR_SCORE: int = 2
INELIGIBLE_SCORE_CAP: int = 30


class ExplainableScorer:
    """Calculates deterministic, reproducible requirement coverage scores."""

    def calculate_score(
        self,
        matches: list[RequirementMatch],
        eligibility: EligibilityEvaluation,
        seniority: SeniorityEvaluation | None = None,
        responsibilities: list[RequirementMatch] | None = None,
    ) -> MatchScoreBreakdown:
        """Calculate evidence coverage breakdown, sparsity-calibrated score, and seniority gating (v2.0.0).

        Rules:
        - Unique, deduplicated technical requirements N count only evaluable technical items.
        - Insufficient evidence (N < 2 requirements) returns overall_score=None.
        - Sparsity dampener S(N) = 0.50 + 0.10 * min(N, 5).
        - Required requirements weighted at 70%, Preferred at 30%.
        - Posting evidence sufficiency and candidate evidence completeness computed & displayed separately.
        - Seniority caps: MISMATCH -> max 40, STRETCH -> max 70.
        - Eligibility cap: INELIGIBLE -> max 30.
        - When multiple caps apply, the strictest (lowest) cap is enforced.
        """
        # Exclude responsibilities and eligibility from technical N count
        tech_matches = [m for m in matches if m.requirement.category in ("REQUIRED", "PREFERRED")]

        # Count unique, deduplicated technical requirements
        unique_tech_names = {m.requirement.name.lower() for m in tech_matches}
        n_unique_tech = len(unique_tech_names)

        # Refinement: Insufficient evidence check (N < 2 unique technical requirements)
        if n_unique_tech < MIN_REQUIREMENTS_FOR_SCORE:
            return MatchScoreBreakdown(
                overall_score=None,
                required_coverage=None,
                preferred_coverage=None,
                eligibility_verdict=eligibility.verdict,
                evidence_completeness=0.0,
                scoring_version=SCORING_METHODOLOGY_VERSION,
                matched_skills=[],
                partial_skills=[],
                missing_skills=[],
                unknown_requirements=[m.requirement.name for m in matches if m.status == "UNKNOWN"],
                strongest_evidence=[],
                explanation=(
                    f"Insufficient evidence: only {n_unique_tech} unique technical requirement(s) could be extracted "
                    f"from the posting (minimum required: {MIN_REQUIREMENTS_FOR_SCORE}). "
                    "A reliable match score cannot be calculated."
                ),
                posting_evidence_sufficiency=0.0,
                candidate_evidence_completeness=0.0,
                unique_technical_requirements_count=n_unique_tech,
                seniority=seniority,
                responsibility_alignment=1.0,
            )

        required_items = [m for m in tech_matches if m.requirement.category in ("REQUIRED", "ELIGIBILITY")]
        preferred_items = [m for m in tech_matches if m.requirement.category == "PREFERRED"]

        # 1. Required Coverage
        req_score_sum = 0.0
        req_weight_sum = 0.0
        for m in required_items:
            w = m.requirement.weight
            req_weight_sum += w
            if m.status == "MATCH":
                req_score_sum += 1.0 * w
            elif m.status == "PARTIAL_MATCH":
                req_score_sum += 0.5 * w

        required_coverage = (req_score_sum / req_weight_sum) if req_weight_sum > 0 else 1.0

        # 2. Preferred Coverage
        pref_score_sum = 0.0
        pref_weight_sum = 0.0
        for m in preferred_items:
            w = m.requirement.weight
            pref_weight_sum += w
            if m.status == "MATCH":
                pref_score_sum += 1.0 * w
            elif m.status == "PARTIAL_MATCH":
                pref_score_sum += 0.5 * w

        preferred_coverage = (pref_score_sum / pref_weight_sum) if pref_weight_sum > 0 else 1.0

        # 3. Sparsity Dampener: S(N) = 0.50 + 0.10 * min(N, 5)
        sparsity_factor = 0.50 + 0.10 * min(n_unique_tech, 5)
        posting_sufficiency = round(sparsity_factor, 2)

        # 4. Overall Raw Score
        if required_items and preferred_items:
            raw_score = (0.70 * required_coverage) + (0.30 * preferred_coverage)
        elif required_items:
            raw_score = required_coverage
        elif preferred_items:
            raw_score = preferred_coverage
        else:
            raw_score = 0.0

        # Calibrated Score: raw * S(N)
        calibrated_score = int(round(raw_score * sparsity_factor * 100))

        # 5. Cap Hierarchy (Strictest cap wins)
        caps: list[tuple[int, str]] = []
        if eligibility.verdict == "INELIGIBLE":
            caps.append((INELIGIBLE_SCORE_CAP, f"mandatory eligibility disqualification ({eligibility.explanation})"))
        if seniority:
            if seniority.verdict == "MISMATCH":
                caps.append((MISMATCH_SCORE_CAP, f"seniority mismatch ({seniority.explanation})"))
            elif seniority.verdict == "STRETCH":
                caps.append((STRETCH_SCORE_CAP, f"seniority stretch ({seniority.explanation})"))

        final_score = calibrated_score
        capping_notes: list[str] = []
        if caps:
            min_cap, reason = min(caps, key=lambda x: x[0])
            if final_score > min_cap:
                final_score = min_cap
                capping_notes.append(f"Score capped at {min_cap}/100 due to {reason}.")

        # 5. Extract categorized skill and requirement lists
        matched_skills: list[str] = []
        partial_skills: list[str] = []
        missing_skills: list[str] = []
        unknown_requirements: list[str] = []
        strongest_evidence: list[str] = []

        for m in tech_matches:
            name = m.requirement.name
            if m.status == "MATCH":
                matched_skills.append(name)
                if m.candidate_evidence:
                    strongest_evidence.append(f"{name}: {m.candidate_evidence}")
            elif m.status == "PARTIAL_MATCH":
                partial_skills.append(name)
            elif m.status == "MISSING":
                missing_skills.append(name)
            elif m.status == "UNKNOWN":
                unknown_requirements.append(name)

        # Also include any unknown eligibility criteria in unknown_requirements
        for m in matches:
            if m.status == "UNKNOWN" and m.requirement.name not in unknown_requirements:
                unknown_requirements.append(m.requirement.name)

        # 6. Evidence Completeness
        all_evaluable = [m for m in matches if m.requirement.category != "RESPONSIBILITY"]
        evaluated_count = len([m for m in all_evaluable if m.status not in ("UNKNOWN", "NOT_APPLICABLE")])
        evidence_completeness = round(evaluated_count / len(all_evaluable), 2) if all_evaluable else 0.0

        # 7. Explanation
        explanation_parts: list[str] = []
        if capping_notes:
            explanation_parts.extend(capping_notes)
        elif eligibility.verdict == "INELIGIBLE":
            explanation_parts.append(
                f"Candidate is INELIGIBLE ({eligibility.explanation})."
            )
        elif eligibility.verdict == "UNCERTAIN":
            explanation_parts.append("Candidate eligibility is UNCERTAIN due to unstated profile facts.")
        else:
            explanation_parts.append("Candidate satisfies evaluated eligibility criteria.")

        req_pct = int(round(required_coverage * 100))
        pref_pct = int(round(preferred_coverage * 100)) if preferred_items else "N/A"
        pref_display = f"{pref_pct}%" if isinstance(pref_pct, int) else pref_pct
        explanation_parts.append(
            f"Coverage: {req_pct}% required, {pref_display} preferred. "
            f"Completeness: {int(evidence_completeness * 100)}%."
        )

        # Responsibility Alignment (non-penalizing)
        resp_list = responsibilities or [m for m in matches if m.requirement.category == "RESPONSIBILITY"]
        resp_alignment = round(len([r for r in resp_list if r.status in ("MATCH", "PARTIAL_MATCH")]) / len(resp_list), 2) if resp_list else 1.0

        return MatchScoreBreakdown(
            overall_score=final_score,
            required_coverage=round(required_coverage, 2),
            preferred_coverage=round(preferred_coverage, 2) if preferred_items else None,
            eligibility_verdict=eligibility.verdict,
            evidence_completeness=evidence_completeness,
            scoring_version=SCORING_METHODOLOGY_VERSION,
            matched_skills=matched_skills,
            partial_skills=partial_skills,
            missing_skills=missing_skills,
            unknown_requirements=unknown_requirements,
            strongest_evidence=strongest_evidence[:5],
            explanation=" ".join(explanation_parts),
            posting_evidence_sufficiency=posting_sufficiency,
            candidate_evidence_completeness=evidence_completeness,
            unique_technical_requirements_count=n_unique_tech,
            seniority=seniority,
            responsibility_alignment=resp_alignment,
        )
