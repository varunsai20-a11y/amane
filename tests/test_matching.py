"""Comprehensive tests for Amane Explainable Job-to-CV Matching Engine (Milestone 4A)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import pytest

from amane.cli import handle_jobs_command
from amane.matching.extractor import RequirementExtractor, compute_job_matching_content_hash
from amane.matching.matcher import DeterministicMatcher
from amane.matching.models import (
    EligibilityEvaluation,
    ExtractedRequirement,
    JobMatchResult,
    MatchScoreBreakdown,
    RequirementMatch,
    SeniorityEvaluation,
)
from amane.matching.seniority import SeniorityClassifier
from amane.matching.scorer import ExplainableScorer, SCORING_METHODOLOGY_VERSION
from amane.matching.service import MatchingService, MissingMasterCVError
from amane.storage.career_repository import CareerRepository, JobPosting
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository
from amane.vault.encryption import MockEncryptionService
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from amane.vault.service import CVVaultService
from amane.vault.storage import VaultStorage


@pytest.fixture
def repo() -> CareerRepository:
    """Fixture providing in-memory CareerRepository."""
    conn = connect_db(":memory:")
    repository = CareerRepository(conn, own_connection=True)
    yield repository
    repository.close()


@pytest.fixture
def conv_repo(repo: CareerRepository) -> ConversationRepository:
    """Fixture providing ConversationRepository wrapping the test database."""
    return ConversationRepository(repo._conn)


@pytest.fixture
def vault_service(repo: CareerRepository, tmp_path: Path) -> CVVaultService:
    """Fixture providing CVVaultService with MockEncryptionService."""
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    enc = MockEncryptionService()
    storage = VaultStorage(vault_dir=vault_dir, encryption_service=enc)
    return CVVaultService(repository=repo, vault_storage=storage, encryption_service=enc)


@pytest.fixture
def matching_service(repo: CareerRepository, vault_service: CVVaultService) -> MatchingService:
    """Fixture providing MatchingService wired to test repo and vault."""
    return MatchingService(repository=repo, vault_service=vault_service)


def create_synthetic_profile(
    cv_id: str = "cv-syn-1",
    name: str = "Synthetic Candidate",
    email: str = "synthetic@example.com",
    phone: str = "+91-9999999999",
    degree: str | None = "B.Tech in Artificial Intelligence",
    graduation_year: int | None = 2027,
    cgpa: float | None = 8.41,
    skills: list[str] | None = None,
    projects: list[dict[str, Any]] | None = None,
    experience: list[dict[str, Any]] | None = None,
) -> CandidateProfile:
    """Create a synthetic CandidateProfile for offline testing."""
    skills_list = skills if skills is not None else ["Python", "Java", "SQL", "JavaScript", "React", "Node.js", "Flask", "REST APIs", "Git", "Linux"]
    projects_list = projects if projects is not None else [
        {
            "title": "DataLens",
            "description": "Built analytics platform with Python, Flask, and SQL processing large datasets.",
            "technologies": ["Python", "Flask", "SQL"],
        },
        {
            "title": "Sarathi",
            "description": "Developed web application using React, Node.js, and REST APIs.",
            "technologies": ["React", "Node.js", "REST APIs"],
        },
    ]

    p = CandidateProfile(cv_id=cv_id)
    p.name = ProfileField(name, FieldProvenance(cv_id, confidence=1.0, user_verified=True))
    p.email = ProfileField(email, FieldProvenance(cv_id, confidence=1.0, user_verified=True))
    p.phone = ProfileField(phone, FieldProvenance(cv_id, confidence=1.0, user_verified=True))
    p.degree = ProfileField(degree, FieldProvenance(cv_id, confidence=1.0, user_verified=True))
    p.graduation_year = ProfileField(graduation_year, FieldProvenance(cv_id, confidence=1.0, user_verified=True) if graduation_year is not None else FieldProvenance(cv_id, confidence=0.0))
    p.cgpa = ProfileField(cgpa, FieldProvenance(cv_id, confidence=1.0, user_verified=True) if cgpa is not None else FieldProvenance(cv_id, confidence=0.0))
    p.skills = ProfileField(skills_list, FieldProvenance(cv_id, confidence=0.9, user_verified=True))
    p.projects = ProfileField(projects_list, FieldProvenance(cv_id, confidence=0.9, user_verified=True))
    if experience is not None:
        p.experience = ProfileField(experience, FieldProvenance(cv_id, confidence=1.0, user_verified=True))
    return p


def store_profile_in_vault(vault_service: CVVaultService, profile: CandidateProfile, is_master: bool = True, version_num: int = 1) -> str:
    """Store a synthetic profile directly into vault storage and register CV document in SQLite."""
    prof_uri = vault_service.vault_storage.store_profile(profile.to_dict())
    raw_bytes = f"SYNTHETIC_PDF_BYTES_v{version_num}_{profile.cv_id}".encode("utf-8")
    doc_sha = hashlib.sha256(raw_bytes).hexdigest()
    doc_uri = vault_service.vault_storage.store_document(raw_bytes, doc_sha)
    cv_doc = vault_service.repository.create_cv_document(
        cv_id=profile.cv_id,
        version_tag=f"v{version_num}.0",
        version_number=version_num,
        is_master=is_master,
        file_format="pdf",
        file_path_encrypted=doc_uri,
        file_sha256=doc_sha,
        encrypted_structured_profile=prof_uri,
        status="ACTIVE",
    )
    return cv_doc.id


# ---------------------------------------------------------------------------
# 1. Mandatory Refinement Tests
# ---------------------------------------------------------------------------


def test_insufficient_evidence_returns_null_score(matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository) -> None:
    """Refinement 1: Insufficient evidence must return overall_score=None (not 0) with clear explanation."""
    profile = create_synthetic_profile(cv_id="cv-insuf")
    store_profile_in_vault(vault_service, profile)

    # Job with only 1 requirement (insufficient evidence)
    job = repo.create_job_posting(
        title="Minimal Role",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/min",
        required_skills=["Python"],
        preferred_skills=[],
        description="Just looking for someone.",
    )

    res = matching_service.match_job(job.id)
    assert res.score_breakdown.overall_score is None
    assert res.score_breakdown.required_coverage is None
    assert "insufficient evidence" in res.score_breakdown.explanation.lower()
    assert "minimum required" in res.score_breakdown.explanation.lower()


def test_unknown_requirements_reported_separately_from_missing(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Refinement 2: Report unknown requirement coverage separately from confirmed missing requirements."""
    # Profile with known skills but unstated graduation year
    profile = create_synthetic_profile(
        cv_id="cv-unknown-test",
        graduation_year=None,
        skills=["Python", "SQL"],
    )
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Backend Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/be",
        required_skills=["Python", "Kubernetes"],  # Kubernetes is MISSING
        eligible_grad_years=["2026", "2027"],     # Graduation year is UNKNOWN
        description="Build scalable services. Requirements: Must have Python and Kubernetes. Eligible batches: 2026, 2027.",
    )

    res = matching_service.match_job(job.id)
    assert "Kubernetes" in res.score_breakdown.missing_skills
    assert any("Graduation Year" in u for u in res.score_breakdown.unknown_requirements)
    # Ensure they are in distinct sets
    missing_set = set(res.score_breakdown.missing_skills)
    unknown_set = set(res.score_breakdown.unknown_requirements)
    assert not missing_set.intersection(unknown_set)


def test_partial_skill_matches_explicit_defensible_mappings() -> None:
    """Refinement 3: Partial skill matches must use explicit, defensible mappings without arbitrary interchangeability."""
    matcher = DeterministicMatcher()

    # 1. Defensible: TypeScript candidate satisfies JavaScript requirement as PARTIAL_MATCH
    prof_ts = create_synthetic_profile(skills=["TypeScript", "SQL"], projects=[])
    req_js = ExtractedRequirement(id="r1", name="JavaScript", category="REQUIRED", raw_text="JavaScript")
    match_js = matcher._match_skill_requirement(req_js, prof_ts)
    assert match_js.status == "PARTIAL_MATCH"
    assert "TypeScript is a strict syntactical superset" in match_js.explanation
    assert match_js.confidence == 0.7

    # 2. Defensible: Flask satisfies REST APIs requirement as PARTIAL_MATCH only with corroborating project API context
    prof_flask_with_ctx = create_synthetic_profile(
        skills=["Flask", "Python"],
        projects=[{"title": "Backend API", "description": "Built CRUD routes and REST API endpoints with Flask"}],
    )
    req_rest = ExtractedRequirement(id="r2", name="REST APIs", category="REQUIRED", raw_text="REST APIs")
    match_rest = matcher._match_skill_requirement(req_rest, prof_flask_with_ctx)
    assert match_rest.status == "PARTIAL_MATCH"
    assert "Flask" in match_rest.explanation

    # Flask alone without project/experience API context is MISSING (Milestone 4C contextual gate)
    prof_flask_no_ctx = create_synthetic_profile(skills=["Flask", "Python"], projects=[])
    match_rest_no_ctx = matcher._match_skill_requirement(req_rest, prof_flask_no_ctx)
    assert match_rest_no_ctx.status == "MISSING"
    assert "lack corroborating REST API implementation evidence" in match_rest_no_ctx.explanation

    # 3. Not interchangeable: Ruby candidate does NOT partially match Python
    prof_ruby = create_synthetic_profile(skills=["Ruby", "Rails"], projects=[])
    req_py = ExtractedRequirement(id="r3", name="Python", category="REQUIRED", raw_text="Python")
    match_py = matcher._match_skill_requirement(req_py, prof_ruby)
    assert match_py.status == "MISSING"

    # 4. Not interchangeable: Angular does NOT match React
    prof_ang = create_synthetic_profile(skills=["Angular"], projects=[])
    req_react = ExtractedRequirement(id="r4", name="React", category="REQUIRED", raw_text="React")
    match_react = matcher._match_skill_requirement(req_react, prof_ang)
    assert match_react.status == "MISSING"


def test_unknown_candidate_eligibility_produces_uncertain(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Refinement 4: Unknown candidate eligibility facts must produce UNCERTAIN, never an assumed pass or failure."""
    # Profile with CGPA unstated in CV
    profile = create_synthetic_profile(cv_id="cv-cgpa-none", cgpa=None)
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Graduate Trainee",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/gt",
        min_cgpa=8.0,
        required_skills=["Python", "SQL"],
        description="Requires minimum 8.0 CGPA and Python, SQL skills.",
    )

    res = matching_service.match_job(job.id)
    assert res.eligibility.verdict == "UNCERTAIN"
    cgpa_check = next((c for c in res.eligibility.checks if c.get("criterion") == "CGPA"), None)
    assert cgpa_check is not None
    assert cgpa_check["status"] == "UNCERTAIN"
    assert "unstated" in cgpa_check["explanation"].lower()


def test_job_content_hashing_covers_all_relevant_inputs(repo: CareerRepository) -> None:
    """Refinement 5: Job content hashing must cover every matching-relevant input."""
    base_job = repo.create_job_posting(
        title="Software Engineer",
        description="Full-time engineering role requiring Python and React.",
        required_skills=["Python", "React"],
        preferred_skills=["Docker"],
        min_cgpa=8.0,
        eligible_grad_years=["2026", "2027"],
        role_type="entry_level",
        work_mode="remote",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash1",
    )
    h_base = compute_job_matching_content_hash(base_job)

    # 1. Modifying description changes hash
    job_desc = repo.create_job_posting(
        title="Software Engineer",
        description="Full-time engineering role requiring Python and React with Kubernetes.",
        required_skills=["Python", "React"],
        preferred_skills=["Docker"],
        min_cgpa=8.0,
        eligible_grad_years=["2026", "2027"],
        role_type="entry_level",
        work_mode="remote",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash2",
    )
    assert compute_job_matching_content_hash(job_desc) != h_base

    # 2. Modifying min_cgpa changes hash
    job_cgpa = repo.create_job_posting(
        title="Software Engineer",
        description="Full-time engineering role requiring Python and React.",
        required_skills=["Python", "React"],
        preferred_skills=["Docker"],
        min_cgpa=8.5,
        eligible_grad_years=["2026", "2027"],
        role_type="entry_level",
        work_mode="remote",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash3",
    )
    assert compute_job_matching_content_hash(job_cgpa) != h_base

    # 3. Modifying work_mode changes hash
    job_mode = repo.create_job_posting(
        title="Software Engineer",
        description="Full-time engineering role requiring Python and React.",
        required_skills=["Python", "React"],
        preferred_skills=["Docker"],
        min_cgpa=8.0,
        eligible_grad_years=["2026", "2027"],
        role_type="entry_level",
        work_mode="hybrid",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash4",
    )
    assert compute_job_matching_content_hash(job_mode) != h_base

    # 4. Equivalent skills with different ordering produces identical normalized hash
    job_reordered = repo.create_job_posting(
        title="Software Engineer",
        description="Full-time engineering role requiring Python and React.",
        required_skills=["React", "Python"],  # Reversed order
        preferred_skills=["Docker"],
        min_cgpa=8.0,
        eligible_grad_years=["2027", "2026"],  # Reversed order
        role_type="entry_level",
        work_mode="remote",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash5",
    )
    assert compute_job_matching_content_hash(job_reordered) == h_base


def test_recommendations_exclude_expired_and_suspicious(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Refinement 6: Exclude EXPIRED and SUSPICIOUS postings from ordinary ranked recommendations."""
    profile = create_synthetic_profile(cv_id="cv-rec-test")
    store_profile_in_vault(vault_service, profile)

    # 1. Active verified job
    j_verified = repo.create_job_posting(
        title="Active Verified Job",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/v",
        required_skills=["Python", "SQL"],
        description="Standard description with Python and SQL.",
    )
    repo.record_verification(j_verified.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 2. Active unverified job
    j_unverified = repo.create_job_posting(
        title="Active Unverified Job",
        location="Hyderabad",
        source_platform="lever",
        source_url="https://example.com/job/uv",
        required_skills=["Java", "SQL"],
        description="Standard description with Java and SQL.",
    )
    repo.record_verification(j_unverified.id, verification_status="UNVERIFIED", requisition_active_status="UNKNOWN")

    # 3. Expired job
    j_expired = repo.create_job_posting(
        title="Expired Job",
        location="Remote",
        source_platform="ashby",
        source_url="https://example.com/job/exp",
        required_skills=["Python", "React"],
        description="Old role.",
    )
    repo.record_verification(j_expired.id, verification_status="EXPIRED", requisition_active_status="EXPIRED")

    # 4. Suspicious job (fee scam)
    j_suspicious = repo.create_job_posting(
        title="Suspicious Scam Role",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/scam",
        required_skills=["Python", "React"],
        description="Must pay training fee.",
    )
    repo.record_verification(j_suspicious.id, verification_status="SUSPICIOUS", requisition_active_status="ACTIVE", fee_audit_status="INDICATORS_FOUND")

    # Fetch recommendations
    recs = matching_service.list_recommendations(include_unverified=True)
    rec_job_ids = [item[0].id for item in recs]

    assert j_verified.id in rec_job_ids
    assert j_unverified.id in rec_job_ids
    assert j_expired.id not in rec_job_ids
    assert j_suspicious.id not in rec_job_ids


def test_cv_evidence_exposure_minimized(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository, conv_repo: ConversationRepository
) -> None:
    """Refinement 7: Minimize CV evidence exposure; never output contact details or full CV passages."""
    profile = create_synthetic_profile(
        cv_id="cv-pii-test",
        name="Confidential Candidate",
        email="private.candidate@example.com",
        phone="+91-9876543210",
        skills=["Python", "SQL"],
    )
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Data Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/de",
        required_skills=["Python", "SQL"],
        description="Build pipelines with Python and SQL.",
    )

    out: list[str] = []
    handle_jobs_command(f"match {job.id} --explain", conv_repo, out.append, matching_service=matching_service)
    output_text = "".join(out)

    # Candidate contact details MUST NOT be exposed
    assert "private.candidate@example.com" not in output_text
    assert "+91-9876543210" not in output_text
    assert "9876543210" not in output_text


def test_responsibility_matches_reported_separately(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Refinement 8: Report responsibility matches separately; excluded from the numerical score."""
    profile = create_synthetic_profile(cv_id="cv-resp-test")
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Frontend Specialist",
        location="Remote",
        source_platform="lever",
        source_url="https://example.com/job/front",
        required_skills=["React", "JavaScript"],
        preferred_skills=["Node.js"],
        description=(
            "We are looking for a frontend developer.\n"
            "Responsibilities:\n"
            "- Build responsive web applications using modern UI libraries\n"
            "- Collaborate with backend engineers to integrate REST APIs\n"
            "Requirements:\n"
            "- Strong React and JavaScript skills\n"
        ),
    )

    res = matching_service.match_job(job.id)
    assert len(res.responsibility_matches) >= 1
    # Check that responsibility weights are 0 and do not alter numerical score
    for rm in res.responsibility_matches:
        assert rm.requirement.category == "RESPONSIBILITY"
        assert rm.requirement.weight == 0.0


def test_historical_match_records_preserved_and_cache_invalidation(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Refinement 9: Preserve historical match records across re-evaluation and invalidate cache when inputs change."""
    profile = create_synthetic_profile(cv_id="cv-cache-test", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile, version_num=1)

    job = repo.create_job_posting(
        title="AI Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/ai",
        required_skills=["Python", "SQL"],
        description="Machine learning and data processing with Python and SQL.",
    )

    # 1. Initial Match
    res1 = matching_service.match_job(job.id)
    m1 = repo.get_match(job.id, "cv-cache-test")
    assert m1 is not None

    # 2. Second Match without changes -> Hits cache
    res2 = matching_service.match_job(job.id)
    assert res2.job_content_hash == res1.job_content_hash
    assert res2.created_at == m1.created_at

    # 3. Job posting updated -> Cache invalidated, new row written
    repo.update_job_posting(job.id, description="Updated job description adding Docker requirement.")
    res3 = matching_service.match_job(job.id)
    assert res3.job_content_hash != res1.job_content_hash

    # Check that database now has 2 historical match records
    matches = repo._conn.execute("SELECT id FROM job_matches WHERE job_id = ?;", (job.id,)).fetchall()
    assert len(matches) == 2


# ---------------------------------------------------------------------------
# 2. General Matching & Gating Tests
# ---------------------------------------------------------------------------


def test_missing_master_cv_raises_graceful_error(matching_service: MatchingService, repo: CareerRepository) -> None:
    """Verify that attempting to match without an active master CV raises a helpful error."""
    job = repo.create_job_posting(
        title="DevOps Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/devops",
        required_skills=["Docker", "Kubernetes"],
    )

    with pytest.raises(MissingMasterCVError) as exc_info:
        matching_service.match_job(job.id)
    assert "No active master CV found" in str(exc_info.value)
    assert "/vault import" in str(exc_info.value)


def test_ineligible_candidate_score_capped_at_30(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Verify that an ineligible candidate has their match score capped at 30 despite strong skill coverage."""
    # Candidate with CGPA 7.5
    profile = create_synthetic_profile(
        cv_id="cv-low-cgpa",
        cgpa=7.5,
        skills=["Python", "Java", "SQL", "React", "Docker"],
    )
    store_profile_in_vault(vault_service, profile)

    # Job requiring 8.5 CGPA
    job = repo.create_job_posting(
        title="High Bar Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/high",
        min_cgpa=8.5,
        required_skills=["Python", "SQL"],
        preferred_skills=["React"],
        description="Requires 8.5 CGPA minimum. Skills: Python, SQL, React.",
    )

    res = matching_service.match_job(job.id)
    assert res.eligibility.verdict == "INELIGIBLE"
    # Even though skills coverage is 100%, score must not exceed 30
    assert res.score_breakdown.overall_score == 30
    assert "capped at 30/100" in res.score_breakdown.explanation.lower()


def test_user_corrected_profile_overrides_extracted(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository
) -> None:
    """Verify that user-corrected profile values take precedence during matching."""
    profile = create_synthetic_profile(cv_id="cv-correct-test", cgpa=7.9)
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Software Associate",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/sa",
        min_cgpa=8.0,
        required_skills=["Python", "SQL"],
    )

    # Before correction: INELIGIBLE (7.9 < 8.0)
    res_before = matching_service.match_job(job.id, force_refresh=True)
    assert res_before.eligibility.verdict == "INELIGIBLE"

    # User corrects CGPA to 8.41
    vault_service.update_profile_field("cv-correct-test", "cgpa", 8.41, mark_verified=True)

    # After correction: ELIGIBLE (8.41 >= 8.0)
    res_after = matching_service.match_job(job.id, force_refresh=True)
    assert res_after.eligibility.verdict == "ELIGIBLE"
    assert res_after.score_breakdown.overall_score > 30


# ---------------------------------------------------------------------------
# 3. CLI Command Tests
# ---------------------------------------------------------------------------


def test_cli_jobs_match_commands(
    matching_service: MatchingService, vault_service: CVVaultService, repo: CareerRepository, conv_repo: ConversationRepository
) -> None:
    """Verify CLI /jobs match, /jobs match --explain, and /jobs matches formatting."""
    profile = create_synthetic_profile(cv_id="cv-cli-test")
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Cloud Software Engineer",
        location="Hyderabad",
        source_platform="greenhouse",
        source_url="https://example.com/job/cloud",
        required_skills=["Python", "REST APIs"],
        preferred_skills=["Docker"],
        description="Build cloud services with Python, REST APIs, and Docker.",
    )
    repo.record_verification(job.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 1. /jobs match <job_id>
    out_match: list[str] = []
    handle_jobs_command(f"match {job.id}", conv_repo, out_match.append, matching_service=matching_service)
    text_match = "".join(out_match)
    assert "[Job Match] Cloud Software Engineer" in text_match
    assert "Match Score:" in text_match
    assert "Eligibility:         [ELIGIBLE]" in text_match
    assert "Trust Status:        [VERIFIED]" in text_match
    assert "Required Coverage:" in text_match

    # 2. /jobs match <job_id> --explain
    out_explain: list[str] = []
    handle_jobs_command(f"match {job.id} --explain", conv_repo, out_explain.append, matching_service=matching_service)
    text_explain = "".join(out_explain)
    assert "[Detailed Requirements Breakdown]" in text_explain
    assert "Python: [MATCH]" in text_explain

    # 3. /jobs matches (recommendations list)
    out_matches: list[str] = []
    handle_jobs_command("matches", conv_repo, out_matches.append, matching_service=matching_service)
    text_matches = "".join(out_matches)
    assert "Top Job Recommendations for Master CV" in text_matches
    assert "Cloud Software Engineer" in text_matches


# ---------------------------------------------------------------------------
# 3. Milestone 4C: Seniority Awareness & Calibration Tests
# ---------------------------------------------------------------------------


def test_seniority_candidate_classifications() -> None:
    """Verify candidate classifications: DOCUMENTED_FRESHER, ENTRY_LEVEL_CANDIDATE, EXPERIENCED_CANDIDATE, EXPERIENCE_UNKNOWN."""
    # 1. DOCUMENTED_FRESHER: student or recent grad without employment section
    fresher = create_synthetic_profile(degree="B.Tech", graduation_year=2027, experience=None)
    c_type, yoe = SeniorityClassifier.classify_candidate(fresher)
    assert c_type == "DOCUMENTED_FRESHER"
    assert yoe == 0.0

    # 2. ENTRY_LEVEL_CANDIDATE: documented employment <= 2 years
    entry_cand = create_synthetic_profile(
        degree="B.Tech",
        graduation_year=2024,
        experience=[{"title": "Junior Engineer", "duration_years": 1.5, "type": "full_time"}],
    )
    c_type, yoe = SeniorityClassifier.classify_candidate(entry_cand)
    assert c_type == "ENTRY_LEVEL_CANDIDATE"
    assert yoe == 1.5

    # 3. EXPERIENCED_CANDIDATE: documented employment > 2 years
    exp_cand = create_synthetic_profile(
        degree="B.Tech",
        graduation_year=2020,
        experience=[{"title": "Software Engineer", "duration_years": 4.0, "type": "full_time"}],
    )
    c_type, yoe = SeniorityClassifier.classify_candidate(exp_cand)
    assert c_type == "EXPERIENCED_CANDIDATE"
    assert yoe == 4.0

    # 4. EXPERIENCE_UNKNOWN: no degree, no graduation year, no employment entries (never assume 0)
    unknown_cand = create_synthetic_profile(degree=None, graduation_year=None, experience=None)
    c_type, yoe = SeniorityClassifier.classify_candidate(unknown_cand)
    assert c_type == "EXPERIENCE_UNKNOWN"
    assert yoe is None


def test_seniority_job_classification_and_conflicts(repo: CareerRepository) -> None:
    """Verify job seniority extraction and title vs experience conflict resolution."""
    # 1. Internship
    j_intern = repo.create_job_posting(
        title="Software Engineering Intern",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/intern",
        description="Summer internship for computer science students.",
    )
    res_sen, t_sen, e_sen, conf, _, _, _ = SeniorityClassifier.classify_job(j_intern)
    assert res_sen == "INTERNSHIP"
    assert not conf

    # 2. Entry-level (0-2 years)
    j_entry = repo.create_job_posting(
        title="Associate Software Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/entry",
        description="Requires 1-2 years of software engineering experience.",
    )
    res_sen, t_sen, e_sen, conf, _, _, _ = SeniorityClassifier.classify_job(j_entry)
    assert res_sen == "ENTRY_LEVEL"
    assert not conf

    # 3. Conflict: Title says Senior, but description requires 1-2 years experience
    j_conflict = repo.create_job_posting(
        title="Senior Platform Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/conflict",
        description="Requires 1-2 years of software engineering experience.",
    )
    res_sen, t_sen, e_sen, conf, expl, _, _ = SeniorityClassifier.classify_job(j_conflict)
    assert conf is True
    assert res_sen == "SENIOR"  # Conservative resolution uses higher tier
    assert "Conflict detected" in (expl or "")

    # 4. Lead / Staff (8+ years)
    j_lead = repo.create_job_posting(
        title="Staff Backend Architect",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/staff",
        description="Requires at least 10 years of backend systems design experience.",
    )
    res_sen, _, _, _, _, min_y, _ = SeniorityClassifier.classify_job(j_lead)
    assert res_sen == "LEAD_STAFF"
    assert min_y == 10.0


def test_seniority_compatibility_evaluation(repo: CareerRepository) -> None:
    """Verify seniority compatibility verdicts: COMPATIBLE, STRETCH, MISMATCH, UNCERTAIN."""
    fresher = create_synthetic_profile(degree="B.Tech", graduation_year=2027)

    # Fresher applying to Entry Level -> COMPATIBLE
    j_entry = repo.create_job_posting(
        title="Junior Backend Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/j1",
        description="Entry level role. 0-2 years experience.",
    )
    sen_entry = SeniorityClassifier.evaluate(j_entry, fresher)
    assert sen_entry.verdict == "COMPATIBLE"

    # Fresher applying to Mid Level -> STRETCH
    j_mid = repo.create_job_posting(
        title="Backend Engineer II",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/j2",
        description="Requires 3-4 years experience.",
    )
    sen_mid = SeniorityClassifier.evaluate(j_mid, fresher)
    assert sen_mid.verdict == "STRETCH"

    # Fresher applying to Senior -> MISMATCH
    j_sr = repo.create_job_posting(
        title="Senior Backend Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/j3",
        description="Requires 6+ years experience.",
    )
    sen_sr = SeniorityClassifier.evaluate(j_sr, fresher)
    assert sen_sr.verdict == "MISMATCH"

    # Unknown candidate experience -> UNCERTAIN
    unknown_cand = create_synthetic_profile(degree=None, graduation_year=None, experience=None)
    sen_unknown = SeniorityClassifier.evaluate(j_mid, unknown_cand)
    assert sen_unknown.verdict == "UNCERTAIN"


def test_contextual_data_engineering_pipeline_matching() -> None:
    """Verify contextual Data Engineering requirement matching based on data skills + project pipeline terms."""
    matcher = DeterministicMatcher()
    req_de = ExtractedRequirement(id="r_de", name="Data Engineering", category="REQUIRED", raw_text="Data Engineering")

    # 1. Candidate with Python + SQL + ETL pipeline project -> PARTIAL_MATCH
    prof_pipeline = create_synthetic_profile(
        skills=["Python", "SQL"],
        projects=[{
            "title": "Data Analytics Engine",
            "description": "Designed ETL data pipelines processing high-volume time-series streaming datasets.",
            "technologies": ["Python", "SQL"],
        }],
    )
    match_de = matcher._match_skill_requirement(req_de, prof_pipeline)
    assert match_de.status == "PARTIAL_MATCH"
    assert "pipeline" in match_de.explanation.lower()

    # 2. Candidate with Python + SQL but web app project -> MISSING
    prof_webapp = create_synthetic_profile(
        skills=["Python", "SQL"],
        projects=[{
            "title": "Todo App",
            "description": "Simple web app with SQLite database storing user notes.",
            "technologies": ["Python", "SQLite"],
        }],
    )
    match_de_miss = matcher._match_skill_requirement(req_de, prof_webapp)
    assert match_de_miss.status == "MISSING"
    assert "lack corroborating data pipeline/ETL context" in match_de_miss.explanation


def test_sparsity_dampener_and_sufficiency() -> None:
    """Verify evidence sufficiency formula S(N) = 0.50 + 0.10 * min(N, 5)."""
    scorer = ExplainableScorer()
    elig = EligibilityEvaluation(verdict="ELIGIBLE", explanation="Eligible")

    def make_matches(count: int) -> list[RequirementMatch]:
        res = []
        for i in range(count):
            r = ExtractedRequirement(id=f"r_{i}", name=f"Skill_{i}", category="REQUIRED", raw_text=f"Skill_{i}", weight=1.0)
            res.append(RequirementMatch(requirement=r, status="MATCH", candidate_evidence="ok", confidence=1.0, explanation="ok"))
        return res

    # N < 2 -> None (insufficient evidence)
    b1 = scorer.calculate_score(make_matches(1), elig)
    assert b1.overall_score is None
    assert b1.posting_evidence_sufficiency == 0.0

    # N = 2 -> S(2) = 0.70 -> Score: 100 * 0.70 = 70
    b2 = scorer.calculate_score(make_matches(2), elig)
    assert b2.overall_score == 70
    assert b2.posting_evidence_sufficiency == 0.70

    # N = 3 -> S(3) = 0.80 -> Score: 100 * 0.80 = 80
    b3 = scorer.calculate_score(make_matches(3), elig)
    assert b3.overall_score == 80
    assert b3.posting_evidence_sufficiency == 0.80

    # N = 5 -> S(5) = 1.00 -> Score: 100 * 1.00 = 100
    b5 = scorer.calculate_score(make_matches(5), elig)
    assert b5.overall_score == 100
    assert b5.posting_evidence_sufficiency == 1.00

    # N = 8 -> S(8) = 1.00 -> Score: 100 * 1.00 = 100
    b8 = scorer.calculate_score(make_matches(8), elig)
    assert b8.overall_score == 100
    assert b8.posting_evidence_sufficiency == 1.00


def test_strictest_cap_resolution_hierarchy(repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService) -> None:
    """Verify that the strictest cap wins when multiple caps apply (INELIGIBLE max 30, MISMATCH max 40, STRETCH max 70)."""
    # Candidate with CGPA 7.0 (Ineligible for 8.0 CGPA requirement)
    profile = create_synthetic_profile(
        cv_id="cv-cap-hierarchy",
        cgpa=7.0,
        graduation_year=2027,
        skills=["Python", "SQL", "Docker", "Kubernetes", "Linux"],
    )
    store_profile_in_vault(vault_service, profile)

    # Job is Senior (MISMATCH cap 40) AND requires 8.0 CGPA (INELIGIBLE cap 30)
    job = repo.create_job_posting(
        title="Senior Infrastructure Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/senior-infra",
        min_cgpa=8.0,
        required_skills=["Python", "SQL", "Docker", "Kubernetes"],
        description="Senior role requiring 6+ years experience and 8.0 CGPA minimum.",
    )

    res = matching_service.match_job(job.id)
    assert res.eligibility.verdict == "INELIGIBLE"
    assert res.seniority.verdict == "MISMATCH"
    # Both caps apply (30 and 40). Strictest (30) must win:
    assert res.score_breakdown.overall_score == 30
    assert "capped at 30/100" in res.score_breakdown.explanation.lower()


def test_recommendations_seniority_fit_ordering(repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService) -> None:
    """Verify that recommendations prioritize seniority fit: COMPATIBLE before STRETCH before MISMATCH."""
    fresher = create_synthetic_profile(cv_id="cv-rec-sen", graduation_year=2027, skills=["Python", "SQL", "Docker"])
    store_profile_in_vault(vault_service, fresher)

    # Create 3 jobs:
    # 1. Senior job with 100% skill match (MISMATCH, cap 40)
    j_sr = repo.create_job_posting(
        title="Senior Platform Architect",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sr-arch",
        required_skills=["Python", "SQL"],
        description="Requires 7+ years experience.",
    )
    repo.record_verification(j_sr.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 2. Mid-level job (STRETCH, cap 70)
    j_mid = repo.create_job_posting(
        title="Platform Engineer II",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/mid-plat",
        required_skills=["Python", "SQL"],
        description="Requires 3-4 years experience.",
    )
    repo.record_verification(j_mid.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 3. Entry-level job (COMPATIBLE)
    j_entry = repo.create_job_posting(
        title="Junior Platform Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/jr-plat",
        required_skills=["Python", "SQL"],
        description="Entry level role. 0-2 years experience.",
    )
    repo.record_verification(j_entry.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    recs = matching_service.list_recommendations(limit=5)
    rec_titles = [item[0].title for item in recs]
    # Junior (COMPATIBLE) must rank before Mid (STRETCH) before Senior (MISMATCH)
    assert rec_titles[0] == "Junior Platform Engineer"
    assert rec_titles[1] == "Platform Engineer II"
    assert rec_titles[2] == "Senior Platform Architect"


def test_historical_v1_match_preservation_and_v2_cache_invalidation(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that existing v1.0.0 matches in DB are preserved, and matching under v2.0.0 writes a new row."""
    profile = create_synthetic_profile(cv_id="cv-hist-v1", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Software Developer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/hist-v1",
        required_skills=["Python", "SQL"],
        description="Backend developer role with Python and SQL.",
    )

    # 1. Manually insert a v1.0.0 match row
    repo.record_match(
        job_id=job.id,
        cv_id="cv-hist-v1",
        match_score=85,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"overall_score": 85, "scoring_version": "1.0.0"},
        scoring_version="1.0.0",
        job_content_hash="fake-hash-v1",
        cv_version_number=1,
    )

    # Verify 1 match row exists with v1.0.0
    v1_rows = repo._conn.execute("SELECT scoring_version FROM job_matches WHERE job_id = ?;", (job.id,)).fetchall()
    assert len(v1_rows) == 1
    assert v1_rows[0][0] == "1.0.0"

    # 2. Run match_job with v2.0.0 engine -> version mismatch invalidates cache and calculates v2.0.0
    res_v2 = matching_service.match_job(job.id)
    assert res_v2.score_breakdown.scoring_version == "2.0.0"

    # 3. Verify both historical v1.0.0 and new v2.0.0 records exist in database
    all_rows = repo._conn.execute("SELECT scoring_version FROM job_matches WHERE job_id = ? ORDER BY id ASC;", (job.id,)).fetchall()
    assert len(all_rows) == 2
    assert all_rows[0][0] == "1.0.0"
    assert all_rows[1][0] == "2.0.0"


# ---------------------------------------------------------------------------
# 4. Milestone 4D: Recommendation Deduplication & Ranking Integrity Tests
# ---------------------------------------------------------------------------


def test_multiple_historical_records_returns_only_latest_per_job(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that multiple historical match records for the same job and CV return only the latest match."""
    profile = create_synthetic_profile(cv_id="cv-hist-mult", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Software Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/hist-mult",
        required_skills=["Python", "SQL"],
        description="Requires Python and SQL.",
    )
    repo.record_verification(job.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Insert 3 historical match records with increasing timestamps and scores
    repo.record_match(
        job_id=job.id,
        cv_id="cv-hist-mult",
        match_score=70,
        matched_skills=["Python"],
        missing_skills=["SQL"],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 70, "scoring_version": "2.0.0"},
        scoring_version="2.0.0",
        cv_version_number=1,
    )
    repo.record_match(
        job_id=job.id,
        cv_id="cv-hist-mult",
        match_score=80,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 80, "scoring_version": "2.0.0"},
        scoring_version="2.0.0",
        cv_version_number=1,
    )
    repo.record_match(
        job_id=job.id,
        cv_id="cv-hist-mult",
        match_score=85,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 85, "scoring_version": "2.0.0"},
        scoring_version="2.0.0",
        cv_version_number=1,
    )

    # 1. Check database has 3 historical rows preserved
    rows = repo._conn.execute("SELECT id, match_score FROM job_matches WHERE job_id = ? ORDER BY id ASC;", (job.id,)).fetchall()
    assert len(rows) == 3

    # 2. list_top_matches_for_cv must return exactly ONE match with the latest score 85
    top_matches = repo.list_top_matches_for_cv("cv-hist-mult", limit=10)
    job_matches = [m for m in top_matches if m.job_id == job.id]
    assert len(job_matches) == 1
    assert job_matches[0].match_score == 85

    # 3. list_recommendations must return exactly ONE recommendation for this job
    recs = matching_service.list_recommendations(cv_id="cv-hist-mult")
    rec_jobs = [r for r in recs if r[0].id == job.id]
    assert len(rec_jobs) == 1


def test_different_scoring_methodology_versions_filtered(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that v1.0.0 records are not returned as separate recommendations when v2.0.0 is active."""
    profile = create_synthetic_profile(cv_id="cv-ver-filter", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="Backend Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/ver-filter",
        required_skills=["Python", "SQL"],
        description="Requires Python and SQL.",
    )
    repo.record_verification(job.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 1. Seed v1.0.0 match (inflated score 95)
    repo.record_match(
        job_id=job.id,
        cv_id="cv-ver-filter",
        match_score=95,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 95, "scoring_version": "1.0.0"},
        scoring_version="1.0.0",
        cv_version_number=1,
    )

    # 2. Seed v2.0.0 match (calibrated score 70)
    repo.record_match(
        job_id=job.id,
        cv_id="cv-ver-filter",
        match_score=70,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score_breakdown": {"overall_score": 70, "scoring_version": "2.0.0", "posting_evidence_sufficiency": 0.70, "candidate_evidence_completeness": 1.0, "responsibility_alignment": 1.0}},
        scoring_version="2.0.0",
        cv_version_number=1,
        job_content_hash=compute_job_matching_content_hash(job),
    )

    # 3. Both exist in SQLite
    total_matches = repo._conn.execute("SELECT COUNT(*) FROM job_matches WHERE job_id = ?;", (job.id,)).fetchone()[0]
    assert total_matches == 2

    # 4. list_top_matches_for_cv with scoring_version="2.0.0" filters out v1.0.0
    v2_top = repo.list_top_matches_for_cv("cv-ver-filter", scoring_version="2.0.0")
    assert len(v2_top) == 1
    assert v2_top[0].scoring_version == "2.0.0"
    assert v2_top[0].match_score == 70

    # 5. list_recommendations does NOT return v1.0.0 as a separate recommendation
    recs = matching_service.list_recommendations(cv_id="cv-ver-filter")
    rec_jobs = [r for r in recs if r[0].id == job.id]
    assert len(rec_jobs) == 1
    assert rec_jobs[0][1].score_breakdown.scoring_version == "2.0.0"


def test_cv_version_changes_invalidates_cache_and_preserves_history(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that updating CV version invalidates match cache, calculates fresh match, and preserves history."""
    # CV v1 has Python, no Rust, no projects
    profile_v1 = create_synthetic_profile(cv_id="cv-versioning-v1", skills=["Python"], projects=[])
    store_profile_in_vault(vault_service, profile_v1, is_master=True, version_num=1)

    job = repo.create_job_posting(
        title="Fullstack Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/versioning",
        required_skills=["Python", "Rust"],
        description="Requires Python and Rust.",
    )
    repo.record_verification(job.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 1. Match against master CV (version 1)
    res1 = matching_service.match_job(job.id)
    assert res1.cv_id == "cv-versioning-v1"
    assert res1.cv_version_number == 1
    assert "Rust" in res1.score_breakdown.missing_skills

    # 2. Update master profile in vault to version 2 adding Rust
    profile_v2 = create_synthetic_profile(cv_id="cv-versioning-v2", skills=["Python", "Rust"], projects=[])
    store_profile_in_vault(vault_service, profile_v2, is_master=True, version_num=2)

    # 3. Match again with master CV: cache must be invalidated due to new master CV version
    res2 = matching_service.match_job(job.id)
    assert res2.cv_id == "cv-versioning-v2"
    assert res2.cv_version_number == 2
    assert "Rust" not in res2.score_breakdown.missing_skills
    assert "Rust" in res2.score_breakdown.matched_skills

    # 4. Both version 1 and version 2 matches exist in database
    history = repo._conn.execute("SELECT cv_version_number, cv_id FROM job_matches WHERE job_id = ? ORDER BY id ASC;", (job.id,)).fetchall()
    assert len(history) == 2
    assert history[0][0] == 1
    assert history[1][0] == 2


def test_job_content_hash_changes_invalidates_cache_and_preserves_history(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that updating job requirements invalidates cache, recalculates, and preserves history."""
    profile = create_synthetic_profile(cv_id="cv-job-hash", skills=["Python", "Docker"])
    store_profile_in_vault(vault_service, profile)

    job = repo.create_job_posting(
        title="DevOps Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/hash-change",
        required_skills=["Python"],
        description="Requires Python.",
    )
    repo.record_verification(job.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Match 1
    res1 = matching_service.match_job(job.id, cv_id="cv-job-hash")
    h1 = res1.job_content_hash

    # Update job with new skills
    repo.update_job_posting(job.id, required_skills=["Python", "Docker"])
    res2 = matching_service.match_job(job.id, cv_id="cv-job-hash")
    h2 = res2.job_content_hash

    assert h1 != h2
    history = repo._conn.execute("SELECT job_content_hash FROM job_matches WHERE job_id = ? ORDER BY id ASC;", (job.id,)).fetchall()
    assert len(history) == 2
    assert history[0][0] == h1
    assert history[1][0] == h2


def test_duplicate_postings_from_same_ats_deduplicated(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that multiple job postings with identical (ats_provider, external_job_id) yield one recommendation."""
    profile = create_synthetic_profile(cv_id="cv-ats-dedup", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    # Job 1
    j1 = repo.create_job_posting(
        title="Backend Software Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/acme/jobs/112233",
        required_skills=["Python", "SQL"],
        external_job_id="112233",
        canonical_url="https://boards.greenhouse.io/acme/jobs/112233",
        ats_provider="greenhouse",
        dedup_fingerprint="fp-112233",
        description="Requires Python and SQL.",
    )
    repo.record_verification(j1.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: duplicate requisition discovered from different URL feed
    j2 = repo.create_job_posting(
        title="Backend Software Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://job-boards.greenhouse.io/acme/jobs/112233?source=feed",
        required_skills=["Python", "SQL"],
        external_job_id="112233",
        canonical_url="https://boards.greenhouse.io/acme/jobs/112233",
        ats_provider="greenhouse",
        dedup_fingerprint="fp-112233",
        description="Requires Python and SQL.",
    )
    repo.record_verification(j2.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Both are active in job_postings table
    active_jobs = repo._conn.execute("SELECT id FROM job_postings WHERE external_job_id = '112233';").fetchall()
    assert len(active_jobs) == 2

    # Recommendations must deduplicate to exactly ONE logical recommendation
    recs = matching_service.list_recommendations(cv_id="cv-ats-dedup")
    acme_recs = [r for r in recs if r[0].external_job_id == "112233"]
    assert len(acme_recs) == 1


def test_distinct_requisitions_with_similar_titles_not_merged(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that distinct job postings with identical titles in different locations are not merged."""
    profile = create_synthetic_profile(cv_id="cv-geo-distinct", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    # Job 1: India
    j_india = repo.create_job_posting(
        title="Full Stack Engineer",
        location="India",
        source_platform="ashby",
        source_url="https://jobs.ashbyhq.com/corp/geo-ind-01",
        required_skills=["Python", "SQL"],
        external_job_id="geo-ind-01",
        canonical_url="https://jobs.ashbyhq.com/corp/geo-ind-01",
        ats_provider="ashby",
        dedup_fingerprint="fp-ind-01",
        description="Requires Python and SQL.",
    )
    repo.record_verification(j_india.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: US
    j_us = repo.create_job_posting(
        title="Full Stack Engineer",
        location="United States",
        source_platform="ashby",
        source_url="https://jobs.ashbyhq.com/corp/geo-us-02",
        required_skills=["Python", "SQL"],
        external_job_id="geo-us-02",
        canonical_url="https://jobs.ashbyhq.com/corp/geo-us-02",
        ats_provider="ashby",
        dedup_fingerprint="fp-us-02",
        description="Requires Python and SQL.",
    )
    repo.record_verification(j_us.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Both must appear as distinct recommendations with source provenance preserved
    recs = matching_service.list_recommendations(cv_id="cv-geo-distinct")
    corp_recs = [r for r in recs if r[0].title == "Full Stack Engineer"]
    assert len(corp_recs) == 2
    rec_locs = {r[0].location for r in corp_recs}
    assert "India" in rec_locs
    assert "United States" in rec_locs


def test_null_scores_display_na_and_ranked_appropriately(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that jobs with insufficient evidence (match_score=None) display N/A and rank below scored jobs."""
    profile = create_synthetic_profile(cv_id="cv-null-scores", skills=["Python", "SQL", "Docker"])
    store_profile_in_vault(vault_service, profile)

    # Job 1: Insufficient evidence (N = 1 requirement) -> match_score = None
    j_sparse = repo.create_job_posting(
        title="Junior Python Dev",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse",
        required_skills=["Python"],
        description="Only mentions Python.",
    )
    repo.record_verification(j_sparse.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: Sufficient evidence (N = 3) -> match_score = 80
    j_scored = repo.create_job_posting(
        title="Junior Cloud Dev",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/scored",
        required_skills=["Python", "SQL", "Docker"],
        description="Mentions Python, SQL, and Docker.",
    )
    repo.record_verification(j_scored.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Match evaluation of sparse job returns None
    res_sparse = matching_service.match_job(j_sparse.id, cv_id="cv-null-scores")
    assert res_sparse.score_breakdown.overall_score is None

    # Recommendations: scored job (80) must rank above sparse job (None) in same seniority tier
    recs = matching_service.list_recommendations(cv_id="cv-null-scores")
    titles = [r[0].title for r in recs]
    idx_scored = titles.index("Junior Cloud Dev")
    idx_sparse = titles.index("Junior Python Dev")
    assert idx_scored < idx_sparse

    # Ineligible + sparse job must be excluded
    j_sparse_inelig = repo.create_job_posting(
        title="High Bar Sparse",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse-inelig",
        min_cgpa=9.5,
        required_skills=["Python"],
        description="Only mentions Python. Requires 9.5 CGPA.",
    )
    repo.record_verification(j_sparse_inelig.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    recs2 = matching_service.list_recommendations(cv_id="cv-null-scores")
    assert not any(r[0].id == j_sparse_inelig.id for r in recs2)


def test_deterministic_recommendation_ordering_precedence(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify complete 5-level ranking precedence: Seniority -> Score -> Eligibility -> Trust -> Recency."""
    profile = create_synthetic_profile(cv_id="cv-rank-precedence", graduation_year=2027, skills=["Python", "SQL", "Docker"])
    store_profile_in_vault(vault_service, profile)

    # 1. Entry level (COMPATIBLE), score 80
    j1 = repo.create_job_posting(
        title="Junior Engineer A",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/pre-j1",
        required_skills=["Python", "SQL"],
        description="0-2 years experience.",
    )
    repo.record_verification(j1.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-01T10:00:00Z' WHERE id = ?;", (j1.id,))

    # 2. Mid level (STRETCH), score 70 (higher score than capped junior, but STRETCH)
    j2 = repo.create_job_posting(
        title="Mid Engineer B",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/pre-j2",
        required_skills=["Python", "SQL"],
        description="3-4 years experience.",
    )
    repo.record_verification(j2.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-02T10:00:00Z' WHERE id = ?;", (j2.id,))

    # 3. Senior level (MISMATCH), score 40
    j3 = repo.create_job_posting(
        title="Senior Engineer C",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/pre-j3",
        required_skills=["Python", "SQL"],
        description="7+ years experience.",
    )
    repo.record_verification(j3.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-03T10:00:00Z' WHERE id = ?;", (j3.id,))

    recs = matching_service.list_recommendations(cv_id="cv-rank-precedence")
    titles = [r[0].title for r in recs]
    assert titles[0] == "Junior Engineer A"  # COMPATIBLE
    assert titles[1] == "Mid Engineer B"     # STRETCH
    assert titles[2] == "Senior Engineer C"  # MISMATCH


def test_ineligible_jobs_cannot_rank_above_compatible_opportunities(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Verify that an ineligible job cannot rank above a compatible, eligible opportunity merely due to technical keywords."""
    profile = create_synthetic_profile(cv_id="cv-inelig-test", cgpa=7.0, graduation_year=2027, skills=["Python", "SQL", "Docker"])
    store_profile_in_vault(vault_service, profile)

    # Job 1: INELIGIBLE (requires CGPA 8.5), but matches all skills (capped at score 30)
    j_inelig = repo.create_job_posting(
        title="High Bar Associate",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/high-bar",
        min_cgpa=8.5,
        required_skills=["Python", "SQL", "Docker"],
        description="Associate role. 0-2 years experience. Minimum CGPA 8.5.",
    )
    repo.record_verification(j_inelig.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: COMPATIBLE & ELIGIBLE, but sparse posting (N=1) with score None
    j_sparse = repo.create_job_posting(
        title="Open Associate",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/open-sparse",
        required_skills=["Python"],
        description="Associate role. 0-2 years experience.",
    )
    repo.record_verification(j_sparse.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    recs = matching_service.list_recommendations(cv_id="cv-inelig-test")
    titles = [r[0].title for r in recs]

    # Open Associate (compatible, eligible opportunity) MUST rank before High Bar Associate (ineligible)
    idx_open = titles.index("Open Associate")
    idx_inelig = titles.index("High Bar Associate")
    assert idx_open < idx_inelig


# ---------------------------------------------------------------------------
# 5. Milestone 4D.1: Insufficient-Evidence Ranking Correction Tests
# ---------------------------------------------------------------------------


def test_compatible_null_score_cannot_outrank_scored_stretch_job(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Milestone 4D.1: A compatible job with null score cannot outrank a scored STRETCH job."""
    profile = create_synthetic_profile(
        cv_id="cv-4d1-stretch", graduation_year=2027, skills=["Python", "SQL", "Docker"]
    )
    store_profile_in_vault(vault_service, profile)

    # Job 1: Sparse posting (N=1), COMPATIBLE seniority (0-2 yrs), score=None
    j_sparse_compatible = repo.create_job_posting(
        title="Sparse Junior Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse-comp",
        required_skills=["Python"],
        description="Junior developer role. 0-2 years experience.",
    )
    repo.record_verification(j_sparse_compatible.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: Sufficient posting (N=3), STRETCH seniority (3-4 yrs), score=70
    j_scored_stretch = repo.create_job_posting(
        title="Mid Level Cloud Engineer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/scored-stretch",
        required_skills=["Python", "SQL", "Docker"],
        description="Mid-level engineer. Requires 3-4 years experience.",
    )
    repo.record_verification(j_scored_stretch.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Verify score availability
    res_sparse = matching_service.match_job(j_sparse_compatible.id, cv_id="cv-4d1-stretch")
    res_stretch = matching_service.match_job(j_scored_stretch.id, cv_id="cv-4d1-stretch")
    assert res_sparse.score_breakdown.overall_score is None
    assert res_sparse.seniority.verdict == "COMPATIBLE"
    assert res_stretch.score_breakdown.overall_score is not None
    assert res_stretch.seniority.verdict == "STRETCH"

    # Scored STRETCH job MUST rank above COMPATIBLE null-score job
    recs = matching_service.list_recommendations(cv_id="cv-4d1-stretch")
    titles = [r[0].title for r in recs]
    idx_stretch = titles.index("Mid Level Cloud Engineer")
    idx_sparse = titles.index("Sparse Junior Engineer")
    assert idx_stretch < idx_sparse, "Scored STRETCH job must rank above null-score COMPATIBLE job"


def test_compatible_null_score_cannot_outrank_scored_mismatch_job(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Milestone 4D.1: A compatible job with null score cannot outrank a scored MISMATCH job."""
    profile = create_synthetic_profile(
        cv_id="cv-4d1-mismatch", graduation_year=2027, skills=["Python", "SQL", "Docker"]
    )
    store_profile_in_vault(vault_service, profile)

    # Job 1: Sparse posting (N=1), COMPATIBLE seniority (0-2 yrs), score=None
    j_sparse = repo.create_job_posting(
        title="Sparse Junior Backend",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse-comp2",
        required_skills=["Python"],
        description="Entry level role. 0-2 years experience.",
    )
    repo.record_verification(j_sparse.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Job 2: Sufficient posting (N=3), MISMATCH seniority (7+ yrs), score=40
    j_mismatch = repo.create_job_posting(
        title="Senior Director of Eng",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/senior-mismatch",
        required_skills=["Python", "SQL", "Docker"],
        description="Senior leadership role. 7+ years experience.",
    )
    repo.record_verification(j_mismatch.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # Verify scores and seniority
    res_sparse = matching_service.match_job(j_sparse.id, cv_id="cv-4d1-mismatch")
    res_mismatch = matching_service.match_job(j_mismatch.id, cv_id="cv-4d1-mismatch")
    assert res_sparse.score_breakdown.overall_score is None
    assert res_sparse.seniority.verdict == "COMPATIBLE"
    assert res_mismatch.score_breakdown.overall_score is not None
    assert res_mismatch.seniority.verdict == "MISMATCH"

    # Scored MISMATCH job MUST rank above COMPATIBLE null-score job
    recs = matching_service.list_recommendations(cv_id="cv-4d1-mismatch")
    titles = [r[0].title for r in recs]
    idx_mismatch = titles.index("Senior Director of Eng")
    idx_sparse = titles.index("Sparse Junior Backend")
    assert idx_mismatch < idx_sparse, "Scored MISMATCH job must rank above null-score COMPATIBLE job"


def test_multiple_null_score_jobs_have_deterministic_ordering(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Milestone 4D.1: Multiple null-score jobs have deterministic ordering using trust, seniority, recency, and stable ID."""
    profile = create_synthetic_profile(
        cv_id="cv-4d1-ordering", graduation_year=2027, skills=["Python"]
    )
    store_profile_in_vault(vault_service, profile)

    # Job A: VERIFIED, COMPATIBLE, discovered Nov 1
    j_a = repo.create_job_posting(
        title="Null Job A Verified Compatible",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/null-a",
        required_skills=["Python"],
        description="Junior role 0-2 yrs.",
    )
    repo.record_verification(j_a.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-01T10:00:00Z' WHERE id = ?;", (j_a.id,))

    # Job B: PARTIALLY_VERIFIED, COMPATIBLE, discovered Nov 2
    j_b = repo.create_job_posting(
        title="Null Job B Partially Verified",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/null-b",
        required_skills=["Python"],
        description="Junior role 0-2 yrs.",
    )
    repo.record_verification(j_b.id, verification_status="PARTIALLY_VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-02T10:00:00Z' WHERE id = ?;", (j_b.id,))

    # Job C: VERIFIED, STRETCH (3-4 yrs), discovered Nov 3
    j_c = repo.create_job_posting(
        title="Null Job C Mid Level Verified",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/null-c",
        required_skills=["Python"],
        description="Mid role requiring 3-4 years experience.",
    )
    repo.record_verification(j_c.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")
    repo._conn.execute("UPDATE job_postings SET discovered_at = '2026-11-03T10:00:00Z' WHERE id = ?;", (j_c.id,))

    recs = matching_service.list_recommendations(cv_id="cv-4d1-ordering")
    titles = [r[0].title for r in recs]

    # Job A (VERIFIED, COMPATIBLE) must rank above Job C (VERIFIED, STRETCH)
    # Both VERIFIED jobs must rank above Job B (PARTIALLY_VERIFIED)
    idx_a = titles.index("Null Job A Verified Compatible")
    idx_b = titles.index("Null Job B Partially Verified")
    idx_c = titles.index("Null Job C Mid Level Verified")

    assert idx_a < idx_c, "Among VERIFIED null-score jobs, COMPATIBLE must rank before STRETCH"
    assert idx_c < idx_b, "VERIFIED null-score jobs must rank before PARTIALLY_VERIFIED"


def test_eligible_verified_null_score_jobs_visible_in_insufficient_evidence_section(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService, conv_repo: ConversationRepository
) -> None:
    """Milestone 4D.1: Eligible, verified null-score jobs remain visible and clearly separated in CLI output."""
    profile = create_synthetic_profile(
        cv_id="cv-4d1-visible", graduation_year=2027, skills=["Python", "SQL"]
    )
    store_profile_in_vault(vault_service, profile)

    # 1 Scored job
    j_scored = repo.create_job_posting(
        title="Full Stack Scored",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://example.com/job/fs-scored",
        required_skills=["Python", "SQL"],
        description="Junior developer. 0-2 yrs.",
    )
    repo.record_verification(j_scored.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # 1 Null-score job (like Portcast)
    j_portcast = repo.create_job_posting(
        title="Portcast Style Backend",
        location="Delhi",
        source_platform="greenhouse",
        source_url="https://example.com/job/portcast-style",
        required_skills=["Python"],
        description="Backend developer.",
    )
    repo.record_verification(j_portcast.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    # CLI /jobs matches formatting check
    out_lines: list[str] = []
    handle_jobs_command("matches", conv_repo, out_lines.append, matching_service=matching_service)
    output_text = "\n".join(out_lines)

    assert "Top Job Recommendations for Master CV (1):" in output_text
    assert "Full Stack Scored" in output_text
    assert "Opportunities Requiring Additional Evidence (1):" in output_text
    assert "[N/A - INSUFFICIENT_EVIDENCE]" in output_text
    assert "Portcast Style Backend" in output_text
    assert "Note: Numerical score N/A (INSUFFICIENT_EVIDENCE)" in output_text


def test_ineligible_null_score_jobs_excluded(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Milestone 4D.1: Ineligible null-score jobs are completely excluded from recommendations."""
    profile = create_synthetic_profile(
        cv_id="cv-4d1-inelig-sparse", cgpa=7.0, skills=["Python"]
    )
    store_profile_in_vault(vault_service, profile)

    # Ineligible + sparse job (requires 8.5 CGPA, N=1)
    j_sparse_inelig = repo.create_job_posting(
        title="Ineligible Sparse Role",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse-inelig-4d1",
        min_cgpa=8.5,
        required_skills=["Python"],
        description="Requires 8.5 CGPA minimum.",
    )
    repo.record_verification(j_sparse_inelig.id, verification_status="VERIFIED", requisition_active_status="ACTIVE")

    recs = matching_service.list_recommendations(cv_id="cv-4d1-inelig-sparse")
    rec_ids = [r[0].id for r in recs]
    assert j_sparse_inelig.id not in rec_ids, "Ineligible null-score jobs must be completely excluded"


def test_domain_model_insufficient_evidence_properties(
    repo: CareerRepository, vault_service: CVVaultService, matching_service: MatchingService
) -> None:
    """Milestone 4D.1: Verify is_insufficient_evidence and match_classification domain properties."""
    profile = create_synthetic_profile(cv_id="cv-4d1-props", skills=["Python", "SQL"])
    store_profile_in_vault(vault_service, profile)

    # Sparse job
    j_sparse = repo.create_job_posting(
        title="Sparse Job Props",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/sparse-props",
        required_skills=["Python"],
        description="Python role.",
    )
    res_sparse = matching_service.match_job(j_sparse.id, cv_id="cv-4d1-props")
    assert res_sparse.is_insufficient_evidence is True
    assert res_sparse.match_classification == "INSUFFICIENT_EVIDENCE"
    assert res_sparse.score_breakdown.is_insufficient_evidence is True
    assert res_sparse.score_breakdown.score_status == "INSUFFICIENT_EVIDENCE"

    # Scored job
    j_scored = repo.create_job_posting(
        title="Scored Job Props",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://example.com/job/scored-props",
        required_skills=["Python", "SQL"],
        description="Python and SQL role.",
    )
    res_scored = matching_service.match_job(j_scored.id, cv_id="cv-4d1-props")
    assert res_scored.is_insufficient_evidence is False
    assert res_scored.match_classification == "SCORED"
    assert res_scored.score_breakdown.is_insufficient_evidence is False
    assert res_scored.score_breakdown.score_status == "SCORED"
