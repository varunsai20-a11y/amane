"""Comprehensive tests for Amane career database schema and repository foundation."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import pytest

from amane.storage.career_repository import (
    ALLOWED_STATUS_TRANSITIONS,
    VALID_APPLICATION_STATUSES,
    Application,
    ApplicationNotFoundError,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalHashMismatchError,
    ApprovalReplayError,
    CareerRepository,
    CareerStorageError,
    CareerValidationError,
    CvDocument,
    CvDocumentNotFoundError,
    DuplicateJobError,
    Employer,
    EmployerNotFoundError,
    InvalidStatusTransitionError,
    JobNotFoundError,
    JobPosting,
    compute_payload_hash,
)
from amane.storage.career_schema import (
    MIGRATION_001_BASE_SQL,
    MIGRATION_002_CAREER_SQL,
    SCHEMA_VERSION_BASE,
    SCHEMA_VERSION_CAREER,
    SCHEMA_VERSION_SUBMISSION,
    SCHEMA_VERSION_DISCOVERY,
    SCHEMA_VERSION_MATCHING,
    SCHEMA_VERSION_SENIORITY_MATCHING,
    SCHEMA_VERSION_TAILORING_STORAGE,
    apply_migrations,
    get_applied_migrations,
    init_career_schema,
    run_migration_step,
)
from amane.storage.db import connect_db, init_db


@pytest.fixture
def conn() -> sqlite3.Connection:
    """Fixture providing an in-memory SQLite connection with career schema initialized."""
    c = connect_db(":memory:")
    yield c
    c.close()


@pytest.fixture
def repo(conn: sqlite3.Connection) -> CareerRepository:
    """Fixture providing a CareerRepository wrapping the test database."""
    return CareerRepository(conn)


# ---------------------------------------------------------------------------
# 1. Migration Runner & Upgrade Tests
# ---------------------------------------------------------------------------


def test_migrations_fresh_db() -> None:
    """Verify applying migrations on a completely empty SQLite database."""
    raw_conn = sqlite3.connect(":memory:")
    raw_conn.row_factory = sqlite3.Row
    try:
        applied_set = get_applied_migrations(raw_conn)
        assert applied_set == set()

        count = apply_migrations(raw_conn)
        assert count == 7

        applied_set_after = get_applied_migrations(raw_conn)
        assert applied_set_after == {
            SCHEMA_VERSION_BASE,
            SCHEMA_VERSION_CAREER,
            SCHEMA_VERSION_SUBMISSION,
            SCHEMA_VERSION_DISCOVERY,
            SCHEMA_VERSION_MATCHING,
            SCHEMA_VERSION_SENIORITY_MATCHING,
    SCHEMA_VERSION_TAILORING_STORAGE,
        }

        user_version = raw_conn.execute("PRAGMA user_version;").fetchone()[0]
        assert user_version == SCHEMA_VERSION_TAILORING_STORAGE

        # Tables exist
        tables = {
            r[0]
            for r in raw_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        expected_tables = {
            "schema_migrations",
            "conversations",
            "messages",
            "memories",
            "employers",
            "job_postings",
            "job_verifications",
            "cv_documents",
            "job_matches",
            "applications",
            "application_events",
            "job_source_observations",
        }
        assert expected_tables.issubset(tables)
    finally:
        raw_conn.close()


def test_migrations_existing_legacy_db() -> None:
    """Verify upgrade behavior when upgrading an existing database with pre-existing chat tables."""
    raw_conn = sqlite3.connect(":memory:")
    raw_conn.row_factory = sqlite3.Row
    try:
        # Pre-populate legacy tables without migration tracking
        raw_conn.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO conversations VALUES ('c-legacy-1', 'Legacy Chat', '2026-01-01', '2026-01-01');
        INSERT INTO messages (conversation_id, role, content, created_at)
        VALUES ('c-legacy-1', 'user', 'Hello from past', '2026-01-01');
        """)
        raw_conn.commit()

        # Apply migrations
        newly_applied = apply_migrations(raw_conn)
        # Should record migration 1 and apply migrations 2 & 3
        assert newly_applied >= 1

        # Check legacy data was preserved
        row = raw_conn.execute("SELECT title FROM conversations WHERE id = 'c-legacy-1';").fetchone()
        assert row["title"] == "Legacy Chat"

        msg = raw_conn.execute("SELECT content FROM messages WHERE conversation_id = 'c-legacy-1';").fetchone()
        assert msg["content"] == "Hello from past"

        # Check career tables now exist
        tables = {
            r[0]
            for r in raw_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "job_postings" in tables
        assert "applications" in tables
    finally:
        raw_conn.close()


def test_migrations_idempotency() -> None:
    """Verify apply_migrations can be executed multiple times without errors or side effects."""
    raw_conn = sqlite3.connect(":memory:")
    try:
        init_career_schema(raw_conn)
        init_career_schema(raw_conn)
        applied_again = apply_migrations(raw_conn)
        assert applied_again == 0
    finally:
        raw_conn.close()


def test_migration_failure_rollback() -> None:
    """Verify that failure during migration application rolls back atomically."""
    raw_conn = sqlite3.connect(":memory:")
    try:
        # Apply career schema
        init_career_schema(raw_conn)
        assert SCHEMA_VERSION_DISCOVERY in get_applied_migrations(raw_conn)

        # Attempt to run a failing migration step with a syntax error
        failing_sql = "CREATE TABLE invalid_table (id TEXT PRIMARY KEY); SYNTAX ERROR HERE;"
        with pytest.raises(sqlite3.OperationalError):
            run_migration_step(raw_conn, 999, "999_failing_migration", failing_sql)

        # Verify invalid_table was rolled back
        tables = {
            r[0]
            for r in raw_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "invalid_table" not in tables

        # Verify migration 999 was not recorded and user_version remains 5
        assert 999 not in get_applied_migrations(raw_conn)
        user_version = raw_conn.execute("PRAGMA user_version;").fetchone()[0]
        assert user_version == SCHEMA_VERSION_TAILORING_STORAGE
    finally:
        raw_conn.close()


# ---------------------------------------------------------------------------
# 2. Table Schemas, Indexes & Constraints
# ---------------------------------------------------------------------------


def test_career_tables_and_indexes_exist(conn: sqlite3.Connection) -> None:
    """Verify all 7 career tables and their indexes exist in the catalog."""
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        ).fetchall()
    }
    required_tables = [
        "employers",
        "job_postings",
        "job_verifications",
        "cv_documents",
        "job_matches",
        "applications",
        "application_events",
        "job_source_observations",
    ]
    for tbl in required_tables:
        assert tbl in tables, f"Missing required table: {tbl}"

    indexes = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index';"
        ).fetchall()
    }
    required_indexes = [
        "idx_job_postings_dedup",
        "idx_job_postings_search",
        "idx_job_postings_employer",
        "idx_employers_domain",
        "idx_employers_status",
        "idx_job_verifications_job",
        "idx_job_verifications_status",
        "idx_cv_documents_master",
        "idx_cv_documents_sha256",
        "idx_job_matches_job_cv",
        "idx_applications_job",
        "idx_applications_status",
        "idx_applications_approval",
        "idx_applications_submission_status",
        "idx_application_events_app",
        "idx_observations_job_id",
        "idx_observations_source",
        "idx_job_postings_dedup_fp",
        "idx_job_postings_ext_id",
        "idx_job_postings_canonical",
    ]
    for idx in required_indexes:
        assert idx in indexes, f"Missing required index: {idx}"


# ---------------------------------------------------------------------------
# 3. Foreign Key Integrity (Cascade, Set Null, Restrict)
# ---------------------------------------------------------------------------


def test_foreign_key_cascade_job_to_verifications_and_matches(repo: CareerRepository, conn: sqlite3.Connection) -> None:
    """Verify CASCADE deletion: deleting a job deletes verifications and matches."""
    job = repo.create_job_posting(
        title="Software Engineer Intern",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/1",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://cv1.enc",
        file_sha256="a" * 64,
        encrypted_structured_profile="enc://profile1.enc",
    )

    repo.record_verification(job_id=job.id, verification_status="VERIFIED")
    repo.record_match(
        job_id=job.id,
        cv_id=cv.id,
        match_score=92,
        matched_skills=["Python", "SQL"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"summary": "Strong match"},
    )

    assert repo.get_latest_verification(job.id) is not None
    assert repo.get_match(job.id, cv.id) is not None

    # Delete job directly
    conn.execute("DELETE FROM job_postings WHERE id = ?;", (job.id,))

    # Verifications and matches should be cascaded away
    assert repo.get_latest_verification(job.id) is None
    assert repo.get_match(job.id, cv.id) is None


def test_foreign_key_cascade_application_to_events(repo: CareerRepository, conn: sqlite3.Connection) -> None:
    """Verify CASCADE deletion: deleting an application deletes its audit events."""
    job = repo.create_job_posting(
        title="Data Engineer",
        location="Hyderabad",
        source_platform="tavily",
        source_url="https://example.com/job/2",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://cv2.enc",
        file_sha256="b" * 64,
        encrypted_structured_profile="enc://profile2.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    timeline = repo.get_application_timeline(app.id)
    assert len(timeline) >= 1

    # Delete application
    conn.execute("DELETE FROM applications WHERE id = ?;", (app.id,))

    # Timeline should now be empty
    assert repo.get_application_timeline(app.id) == []


def test_foreign_key_set_null_employer_and_parent_cv(repo: CareerRepository, conn: sqlite3.Connection) -> None:
    """Verify SET NULL behavior when employer or parent CV is deleted."""
    emp = repo.create_employer(name="Acme Corp", domain="acme.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Backend Developer",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/3",
    )
    assert job.employer_id == emp.id

    conn.execute("DELETE FROM employers WHERE id = ?;", (emp.id,))
    refreshed_job = repo.get_job_posting(job.id)
    assert refreshed_job is not None
    assert refreshed_job.employer_id is None

    # Parent CV set null
    cv1 = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://cv_v1.enc",
        file_sha256="c" * 64,
        encrypted_structured_profile="enc://prof_v1.enc",
    )
    cv2 = repo.create_cv_document(
        version_tag="v2.0",
        version_number=2,
        parent_cv_id=cv1.id,
        file_format="pdf",
        file_path_encrypted="enc://cv_v2.enc",
        file_sha256="d" * 64,
        encrypted_structured_profile="enc://prof_v2.enc",
    )
    assert cv2.parent_cv_id == cv1.id

    conn.execute("DELETE FROM cv_documents WHERE id = ?;", (cv1.id,))
    refreshed_cv2 = repo.get_cv_document(cv2.id)
    assert refreshed_cv2 is not None
    assert refreshed_cv2.parent_cv_id is None


def test_foreign_key_restrict_application_job_and_cv(repo: CareerRepository, conn: sqlite3.Connection) -> None:
    """Verify ON DELETE RESTRICT prevents deleting jobs or CVs referenced by active applications."""
    job = repo.create_job_posting(
        title="ML Engineer",
        location="Hyderabad",
        source_platform="tavily",
        source_url="https://example.com/job/4",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://cv4.enc",
        file_sha256="e" * 64,
        encrypted_structured_profile="enc://profile4.enc",
    )
    repo.create_application(job_id=job.id, cv_id=cv.id)

    # Deleting job should be restricted
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
        conn.execute("DELETE FROM job_postings WHERE id = ?;", (job.id,))

    # Deleting CV should be restricted
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
        conn.execute("DELETE FROM cv_documents WHERE id = ?;", (cv.id,))


# ---------------------------------------------------------------------------
# 4. Duplicate Job Prevention
# ---------------------------------------------------------------------------


def test_duplicate_job_prevention(repo: CareerRepository) -> None:
    """Verify unique constraint on (source_platform, source_url) raises DuplicateJobError."""
    repo.create_job_posting(
        title="AI Engineer",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://careers.google.com/jobs/123",
    )

    with pytest.raises(DuplicateJobError, match="already exists"):
        repo.create_job_posting(
            title="Different Title Same URL",
            location="Remote",
            source_platform="tavily",
            source_url="https://careers.google.com/jobs/123",
        )

    # Different platform with same URL is accepted
    different_platform = repo.create_job_posting(
        title="AI Engineer",
        location="Bengaluru",
        source_platform="direct_ats",
        source_url="https://careers.google.com/jobs/123",
    )
    assert different_platform.source_platform == "direct_ats"


# ---------------------------------------------------------------------------
# 5. Multi-Signal Verification States & Requisition Tracking
# ---------------------------------------------------------------------------


def test_multi_signal_verification_states(repo: CareerRepository) -> None:
    """Verify all verification statuses, requisition active statuses, and fee audit statuses."""
    job = repo.create_job_posting(
        title="Full Stack Intern",
        location="Hyderabad",
        source_platform="tavily",
        source_url="https://example.com/job/5",
    )

    # Test all 5 verification states
    for status in ("UNKNOWN", "VERIFIED", "PARTIALLY_VERIFIED", "UNVERIFIED", "SUSPICIOUS"):
        v = repo.record_verification(
            job_id=job.id,
            verification_status=status,
            requisition_active_status="ACTIVE",
            fee_audit_status="VERIFIED_NO_FEES",
            evidence_urls=["https://company.com/jobs/1"],
            evidence_data={"http_status": 200},
        )
        assert v.verification_status == status

    # Verify invalid status is rejected
    with pytest.raises(CareerValidationError, match="Invalid verification_status"):
        repo.record_verification(job_id=job.id, verification_status="BOGUS_STATUS")

    with pytest.raises(CareerValidationError, match="Invalid requisition_active_status"):
        repo.record_verification(
            job_id=job.id,
            verification_status="VERIFIED",
            requisition_active_status="INVALID_REQ",
        )

    with pytest.raises(CareerValidationError, match="Invalid fee_audit_status"):
        repo.record_verification(
            job_id=job.id,
            verification_status="VERIFIED",
            requisition_active_status="ACTIVE",
            fee_audit_status="PAID_FEE_ALLOWED",
        )


def test_verification_history_and_latest(repo: CareerRepository) -> None:
    """Verify recording multiple verifications tracks timeline and latest returns current."""
    job = repo.create_job_posting(
        title="Analyst Intern",
        location="Remote",
        source_platform="tavily",
        source_url="https://example.com/job/6",
    )

    v1 = repo.record_verification(
        job_id=job.id,
        verification_status="UNVERIFIED",
        requisition_active_status="UNKNOWN",
        fee_audit_status="UNKNOWN",
    )
    v2 = repo.record_verification(
        job_id=job.id,
        verification_status="VERIFIED",
        requisition_active_status="ACTIVE",
        fee_audit_status="VERIFIED_NO_FEES",
    )

    history = repo.list_verification_history(job.id)
    assert len(history) == 2
    assert [v.id for v in history] == [v1.id, v2.id]

    latest = repo.get_latest_verification(job.id)
    assert latest is not None
    assert latest.id == v2.id
    assert latest.verification_status == "VERIFIED"


# ---------------------------------------------------------------------------
# 6. CV Document Management & Master Demotion
# ---------------------------------------------------------------------------


def test_cv_master_demotion_and_lookup(repo: CareerRepository) -> None:
    """Verify master CV creation automatically demotes previous master."""
    cv1 = repo.create_cv_document(
        version_tag="Master v1",
        file_format="pdf",
        file_path_encrypted="enc://cv1.enc",
        file_sha256="1" * 64,
        encrypted_structured_profile="enc://prof1.enc",
        is_master=True,
    )
    assert cv1.is_master is True

    master = repo.get_master_cv()
    assert master is not None
    assert master.id == cv1.id

    # Create new master CV
    cv2 = repo.create_cv_document(
        version_tag="Master v2",
        version_number=2,
        parent_cv_id=cv1.id,
        file_format="docx",
        file_path_encrypted="enc://cv2.enc",
        file_sha256="2" * 64,
        encrypted_structured_profile="enc://prof2.enc",
        is_master=True,
    )

    # cv1 should be demoted
    refreshed_cv1 = repo.get_cv_document(cv1.id)
    assert refreshed_cv1 is not None
    assert refreshed_cv1.is_master is False

    # cv2 is the new master
    current_master = repo.get_master_cv()
    assert current_master is not None
    assert current_master.id == cv2.id
    assert current_master.file_format == "docx"


# ---------------------------------------------------------------------------
# 7. Job Matches & Ranking
# ---------------------------------------------------------------------------


def test_job_match_score_and_top_ranking(repo: CareerRepository) -> None:
    """Verify job match score validation and top match ordering."""
    cv = repo.create_cv_document(
        version_tag="CV 1",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="3" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    job1 = repo.create_job_posting(
        title="Job 1",
        location="Remote",
        source_platform="tavily",
        source_url="https://example.com/job/m1",
    )
    job2 = repo.create_job_posting(
        title="Job 2",
        location="Remote",
        source_platform="tavily",
        source_url="https://example.com/job/m2",
    )

    m1 = repo.record_match(
        job_id=job1.id,
        cv_id=cv.id,
        match_score=75,
        matched_skills=["Python"],
        missing_skills=["Docker"],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 75},
    )
    m2 = repo.record_match(
        job_id=job2.id,
        cv_id=cv.id,
        match_score=95,
        matched_skills=["Python", "SQL", "React"],
        missing_skills=[],
        eligibility_verdict="ELIGIBLE",
        analysis_breakdown={"score": 95},
    )

    top_matches = repo.list_top_matches_for_cv(cv.id)
    assert len(top_matches) == 2
    assert top_matches[0].id == m2.id  # score 95 first
    assert top_matches[1].id == m1.id  # score 75 second

    # Test invalid match score bounds
    with pytest.raises(CareerValidationError, match="match_score must be an integer between 0 and 100"):
        repo.record_match(
            job_id=job1.id,
            cv_id=cv.id,
            match_score=105,
            matched_skills=[],
            missing_skills=[],
            eligibility_verdict="ELIGIBLE",
            analysis_breakdown={},
        )


# ---------------------------------------------------------------------------
# 8. Application State Machine & Strict Transitions
# ---------------------------------------------------------------------------


def test_valid_application_lifecycle_progression(repo: CareerRepository) -> None:
    """Verify happy-path transition flow from SAVED to OFFER."""
    job = repo.create_job_posting(
        title="Software Engineer",
        location="Hyderabad",
        source_platform="tavily",
        source_url="https://example.com/job/life1",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="4" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )

    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    assert app.status == "SAVED"

    app = repo.transition_application_status(app.id, "VERIFIED")
    assert app.status == "VERIFIED"

    app = repo.transition_application_status(app.id, "SHORTLISTED")
    assert app.status == "SHORTLISTED"

    app = repo.transition_application_status(app.id, "PREPARING")
    assert app.status == "PREPARING"

    app = repo.transition_application_status(app.id, "AWAITING_APPROVAL")
    assert app.status == "AWAITING_APPROVAL"

    app = repo.transition_application_status(app.id, "APPLIED")
    assert app.status == "APPLIED"

    app = repo.transition_application_status(app.id, "ASSESSMENT")
    assert app.status == "ASSESSMENT"

    app = repo.transition_application_status(app.id, "INTERVIEW")
    assert app.status == "INTERVIEW"

    app = repo.transition_application_status(app.id, "OFFER")
    assert app.status == "OFFER"


def test_invalid_application_transitions_rejected(repo: CareerRepository) -> None:
    """Verify invalid shortcuts and illegal state jumps are rejected."""
    job = repo.create_job_posting(
        title="Developer",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/illegal1",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="5" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)

    # SAVED -> APPLIED is illegal (must not bypass preparation/approval)
    with pytest.raises(InvalidStatusTransitionError, match="Cannot transition application from 'SAVED' to 'APPLIED'"):
        repo.transition_application_status(app.id, "APPLIED")

    # SAVED -> OFFER is illegal
    with pytest.raises(InvalidStatusTransitionError, match="Cannot transition application from 'SAVED' to 'OFFER'"):
        repo.transition_application_status(app.id, "OFFER")

    # Invalid status string
    with pytest.raises(CareerValidationError, match="Invalid application status"):
        repo.transition_application_status(app.id, "NON_EXISTENT_STATUS")


def test_terminal_states_cannot_transition(repo: CareerRepository) -> None:
    """Verify terminal states (REJECTED, OFFER, WITHDRAWN) have zero outgoing transitions."""
    job = repo.create_job_posting(
        title="Intern",
        location="Remote",
        source_platform="tavily",
        source_url="https://example.com/job/terminal",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="6" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )

    # Test WITHDRAWN terminality
    app1 = repo.create_application(job_id=job.id, cv_id=cv.id)
    app1 = repo.transition_application_status(app1.id, "WITHDRAWN")
    for next_st in VALID_APPLICATION_STATUSES:
        with pytest.raises(InvalidStatusTransitionError):
            repo.transition_application_status(app1.id, next_st)

    # Test REJECTED terminality
    app2 = repo.create_application(job_id=job.id, cv_id=cv.id)
    app2 = repo.transition_application_status(app2.id, "SHORTLISTED")
    app2 = repo.transition_application_status(app2.id, "PREPARING")
    app2 = repo.transition_application_status(app2.id, "AWAITING_APPROVAL")
    app2 = repo.transition_application_status(app2.id, "APPLIED")
    app2 = repo.transition_application_status(app2.id, "REJECTED")
    for next_st in VALID_APPLICATION_STATUSES:
        with pytest.raises(InvalidStatusTransitionError):
            repo.transition_application_status(app2.id, next_st)


# ---------------------------------------------------------------------------
# 9. Cryptographic Approval Lifecycle & Invalidation
# ---------------------------------------------------------------------------


def test_approval_lifecycle_happy_path(repo: CareerRepository) -> None:
    """Verify full approval lifecycle: draft -> grant -> atomic consume."""
    job = repo.create_job_posting(
        title="Python Dev",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/apprv1",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="7" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    app = repo.transition_application_status(app.id, "SHORTLISTED")
    app = repo.transition_application_status(app.id, "PREPARING")

    # 1. Draft approval payload
    payload = {
        "job_id": job.id,
        "cv_id": cv.id,
        "tailored_cv": "enc://tailored_cv.enc",
        "cover_letter": "I am passionate about Python development...",
    }
    payload_hash = compute_payload_hash(payload)
    assert len(payload_hash) == 64

    future_expiry = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    app = repo.draft_approval_request(
        application_id=app.id,
        payload_hash=payload_hash,
        approval_expires_at=future_expiry,
    )
    assert app.status == "AWAITING_APPROVAL"
    assert app.approval_status == "PENDING"
    assert app.approval_payload_hash == payload_hash

    # 2. Grant approval
    app = repo.grant_approval(
        application_id=app.id,
        expected_payload_hash=payload_hash,
    )
    assert app.approval_status == "APPROVED"
    assert app.approved_at is not None

    # 3. Consume approval atomically (never claims submission succeeded)
    app = repo.consume_approval(
        application_id=app.id,
        expected_payload_hash=payload_hash,
        submission_method="SUPERVISED_ATS",
    )
    assert app.approval_status == "CONSUMED"
    assert app.status == "AWAITING_APPROVAL"
    assert app.submission_status == "NOT_ATTEMPTED"

    # 4. Record submission attempt
    app = repo.record_submission_attempt(
        application_id=app.id,
        submission_method="SUPERVISED_ATS",
    )
    assert app.submission_status == "ATTEMPTED"
    assert app.submission_attempted_at is not None

    # 5. Confirm submission success
    app = repo.record_submission_success(
        application_id=app.id,
        confirmation_ref="CONF-12345",
    )
    assert app.approval_status == "CONSUMED"
    assert app.status == "APPLIED"
    assert app.submission_status == "SUCCEEDED"
    assert app.submission_method == "SUPERVISED_ATS"
    assert app.confirmation_ref == "CONF-12345"
    assert app.submitted_at is not None


def test_approval_hash_mismatch_rejected(repo: CareerRepository) -> None:
    """Verify grant_approval and consume_approval reject mismatched hashes."""
    job = repo.create_job_posting(
        title="Dev",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/apprv2",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="8" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    app = repo.transition_application_status(app.id, "SHORTLISTED")
    app = repo.transition_application_status(app.id, "PREPARING")

    valid_hash = compute_payload_hash("Original content")
    tampered_hash = compute_payload_hash("Tampered content")

    repo.draft_approval_request(app.id, valid_hash)

    # Granting with tampered hash must fail
    with pytest.raises(ApprovalHashMismatchError, match="Payload hash mismatch"):
        repo.grant_approval(app.id, expected_payload_hash=tampered_hash)

    # Grant with valid hash succeeds
    repo.grant_approval(app.id, expected_payload_hash=valid_hash)

    # Consuming with tampered hash must fail
    with pytest.raises(ApprovalHashMismatchError, match="Payload hash mismatch"):
        repo.consume_approval(app.id, expected_payload_hash=tampered_hash)


def test_approval_replay_rejected(repo: CareerRepository) -> None:
    """Verify already consumed approvals cannot be consumed a second time."""
    job = repo.create_job_posting(
        title="Dev",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/apprv3",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="9" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    app = repo.transition_application_status(app.id, "SHORTLISTED")
    app = repo.transition_application_status(app.id, "PREPARING")

    payload_hash = compute_payload_hash("Job Application Payload")
    repo.draft_approval_request(app.id, payload_hash)
    repo.grant_approval(app.id, payload_hash)

    # First consumption succeeds
    repo.consume_approval(app.id, payload_hash)

    # Replay attempt must raise ApprovalReplayError
    with pytest.raises(ApprovalReplayError, match="has already been consumed"):
        repo.consume_approval(app.id, payload_hash)


def test_expired_approval_rejected(repo: CareerRepository) -> None:
    """Verify consumption of an expired approval is strictly rejected."""
    job = repo.create_job_posting(
        title="Dev",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/apprv4",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="a" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    app = repo.transition_application_status(app.id, "SHORTLISTED")
    app = repo.transition_application_status(app.id, "PREPARING")

    payload_hash = compute_payload_hash("Expired Application")
    past_expiry = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()

    repo.draft_approval_request(app.id, payload_hash, approval_expires_at=past_expiry)
    repo.grant_approval(app.id, payload_hash)

    with pytest.raises(ApprovalExpiredError, match="expired at"):
        repo.consume_approval(app.id, payload_hash)


def test_payload_modification_invalidates_approval(repo: CareerRepository) -> None:
    """Verify modifying application payload while approval is PENDING or APPROVED resets status to INVALIDATED."""
    job = repo.create_job_posting(
        title="Dev",
        location="Bengaluru",
        source_platform="tavily",
        source_url="https://example.com/job/apprv5",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="b" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    app = repo.transition_application_status(app.id, "SHORTLISTED")
    app = repo.transition_application_status(app.id, "PREPARING")

    payload_hash = compute_payload_hash("Original Draft")
    repo.draft_approval_request(app.id, payload_hash)
    repo.grant_approval(app.id, payload_hash)

    refreshed = repo.get_application(app.id)
    assert refreshed is not None
    assert refreshed.approval_status == "APPROVED"

    # Modifying payload must invalidate approval
    updated_app = repo.update_application_payload(
        application_id=app.id,
        cover_letter_text="Updated text after approval was granted",
    )
    assert updated_app.approval_status == "INVALIDATED"

    # Consuming invalidated approval fails
    with pytest.raises(ApprovalError, match="Status must be 'APPROVED'"):
        repo.consume_approval(app.id, payload_hash)

    # Timeline includes APPROVAL_INVALIDATED event
    timeline = repo.get_application_timeline(app.id)
    event_types = [e.event_type for e in timeline]
    assert "APPROVAL_INVALIDATED" in event_types


# ---------------------------------------------------------------------------
# 10. Audit Log & Timeline Consistency
# ---------------------------------------------------------------------------


def test_audit_timeline_consistency(repo: CareerRepository) -> None:
    """Verify every status change and approval lifecycle action produces an immutable audit record."""
    job = repo.create_job_posting(
        title="Dev Intern",
        location="Hyderabad",
        source_platform="tavily",
        source_url="https://example.com/job/audit1",
    )
    cv = repo.create_cv_document(
        version_tag="CV Base",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="c" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )
    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    repo.transition_application_status(app.id, "VERIFIED")
    repo.transition_application_status(app.id, "SHORTLISTED")
    repo.transition_application_status(app.id, "PREPARING")

    payload_hash = compute_payload_hash("Audit trail test")
    repo.draft_approval_request(app.id, payload_hash)
    repo.grant_approval(app.id, payload_hash)
    repo.consume_approval(
        app.id,
        payload_hash,
        submission_method="MANUAL_HANDOVER",
    )
    repo.record_submission_success(app.id)

    timeline = repo.get_application_timeline(app.id)
    assert len(timeline) >= 6

    # Verify event types and chronological order
    types = [e.event_type for e in timeline]
    assert types[0] == "STATUS_CHANGE"  # Initial creation (SAVED)
    assert "APPROVAL_GRANTED" in types
    assert "APPROVAL_CONSUMED" in types
    assert "MANUAL_HANDOVER" in types


# ---------------------------------------------------------------------------
# 11. Submission Lifecycle Separation
# ---------------------------------------------------------------------------


def test_submission_lifecycle_separation(repo: CareerRepository) -> None:
    """Verify separation of approval consumption, submission attempt, success, failure, and unknown outcome."""
    job = repo.create_job_posting(
        title="Separation Test Job",
        location="Hyderabad",
        source_platform="direct_ats",
        source_url="https://example.com/job/sep1",
    )
    cv = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://cv.enc",
        file_sha256="d" * 64,
        encrypted_structured_profile="enc://prof.enc",
    )

    app = repo.create_application(job_id=job.id, cv_id=cv.id)
    repo.transition_application_status(app.id, "SHORTLISTED")
    repo.transition_application_status(app.id, "PREPARING")

    payload_hash = compute_payload_hash("Payload for Separation Test")
    repo.draft_approval_request(app.id, payload_hash)
    repo.grant_approval(app.id, payload_hash)

    # 1. Consume approval WITHOUT auto-submitting (record_submission=False)
    app = repo.consume_approval(app.id, payload_hash)
    assert app.approval_status == "CONSUMED"
    assert app.submission_status == "NOT_ATTEMPTED"
    assert app.status == "AWAITING_APPROVAL"  # Not yet APPLIED!

    # 2. Record submission attempt
    app = repo.record_submission_attempt(app.id, submission_method="SUPERVISED_ATS")
    assert app.submission_status == "ATTEMPTED"
    assert app.submission_attempted_at is not None

    # 3. Simulate failure
    app = repo.record_submission_failure(app.id, error_message="Network connection timed out during upload")
    assert app.submission_status == "FAILED"
    assert app.submission_error == "Network connection timed out during upload"
    assert app.status != "APPLIED"

    # 4. Simulate unknown outcome
    app = repo.record_submission_outcome_unknown(app.id, details="Portal hung at redirect step")
    assert app.submission_status == "UNKNOWN"

    # 5. Record successful submission
    app = repo.record_submission_success(app.id, confirmation_ref="REF-SUCCESS-999")
    assert app.submission_status == "SUCCEEDED"
    assert app.status == "APPLIED"
    assert app.confirmation_ref == "REF-SUCCESS-999"

    # Verify audit timeline recorded all submission states
    timeline = repo.get_application_timeline(app.id)
    event_types = [e.event_type for e in timeline]
    assert "APPROVAL_CONSUMED" in event_types
    assert "SUBMISSION_ATTEMPTED" in event_types
    assert "SUBMISSION_FAILED" in event_types
    assert "SUBMISSION_OUTCOME_UNKNOWN" in event_types
    assert "SUBMISSION_SUCCESS" in event_types


# ---------------------------------------------------------------------------
# 12. Search and Filtering Queries
# ---------------------------------------------------------------------------


def test_search_jobs_by_skills_role_and_location(repo: CareerRepository) -> None:
    """Verify search_jobs filters by skill keywords, role types, and locations."""
    repo.create_job_posting(
        title="AI Engineer",
        location="Hyderabad",
        role_type="internship",
        required_skills="Python, PyTorch, SQL",
        source_platform="tavily",
        source_url="https://example.com/job/s1",
    )
    repo.create_job_posting(
        title="Frontend Engineer",
        location="Bengaluru",
        role_type="graduate",
        required_skills="React, TypeScript, CSS",
        source_platform="tavily",
        source_url="https://example.com/job/s2",
    )
    repo.create_job_posting(
        title="Backend Engineer",
        location="Hyderabad",
        role_type="entry_level",
        required_skills="Python, FastAPI, Postgres",
        source_platform="tavily",
        source_url="https://example.com/job/s3",
    )

    # Search Python in Hyderabad
    hyderabad_python = repo.search_jobs(skills="Python", location="Hyderabad")
    assert len(hyderabad_python) == 2
    assert all("Hyderabad" in j.location for j in hyderabad_python)

    # Search role_type
    internships = repo.search_jobs(role_type="internship")
    assert len(internships) == 1
    assert internships[0].title == "AI Engineer"

    # Search React
    react_jobs = repo.search_jobs(skills=["React"])
    assert len(react_jobs) == 1
    assert react_jobs[0].title == "Frontend Engineer"


# ---------------------------------------------------------------------------
# 13. Connection Ownership and Lifecycle
# ---------------------------------------------------------------------------


def test_career_repo_connection_lifecycle(tmp_path: Path) -> None:
    """Verify CareerRepository properly manages owned vs borrowed connections."""
    db_file = tmp_path / "test_repo_owner.db"

    # Borrowed connection
    conn1 = connect_db(db_file)
    r1 = CareerRepository(conn1, own_connection=False)
    r1.close()
    # conn1 remains open
    assert conn1.execute("SELECT 1;").fetchone()[0] == 1
    conn1.close()

    # Owned connection
    conn2 = connect_db(db_file)
    r2 = CareerRepository(conn2, own_connection=True)
    r2.close()
    with pytest.raises(sqlite3.ProgrammingError, match="Cannot operate on a closed database"):
        conn2.execute("SELECT 1;")

    # Calling method on closed repository raises CareerStorageError
    with pytest.raises(CareerStorageError, match="Cannot operate on a closed repository"):
        r2.list_employers()
