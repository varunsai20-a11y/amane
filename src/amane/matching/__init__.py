"""Explainable, deterministic job-to-candidate matching engine package (Milestone 4A)."""

from amane.matching.extractor import RequirementExtractor, compute_job_matching_content_hash
from amane.matching.matcher import DeterministicMatcher
from amane.matching.models import (
    EligibilityEvaluation,
    ExtractedRequirement,
    JobMatchResult,
    MatchScoreBreakdown,
    RequirementMatch,
)
from amane.matching.scorer import ExplainableScorer, SCORING_METHODOLOGY_VERSION
from amane.matching.service import MatchingError, MatchingService, MissingMasterCVError

__all__ = [
    "compute_job_matching_content_hash",
    "DeterministicMatcher",
    "EligibilityEvaluation",
    "ExplainableScorer",
    "ExtractedRequirement",
    "JobMatchResult",
    "MatchScoreBreakdown",
    "MatchingError",
    "MatchingService",
    "SeniorityClassifier",
    "MissingMasterCVError",
    "RequirementExtractor",
    "RequirementMatch",
    "SCORING_METHODOLOGY_VERSION",
]
