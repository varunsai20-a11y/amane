from typing import Any
"""Career assistant SQLite schema, tables, indexes, and versioned migrations."""

from datetime import datetime, timezone
import sqlite3

# Migration version constants
SCHEMA_VERSION_BASE = 1
SCHEMA_VERSION_CAREER = 2
SCHEMA_VERSION_SUBMISSION = 3
SCHEMA_VERSION_DISCOVERY = 4
SCHEMA_VERSION_MATCHING = 5
SCHEMA_VERSION_SENIORITY_MATCHING = 6
SCHEMA_VERSION_TAILORING_STORAGE = 7
CURRENT_SCHEMA_VERSION = SCHEMA_VERSION_TAILORING_STORAGE


class MigrationSafetyError(Exception):
    """Raised when migration safety checks, transaction rules, or integrity verifications fail."""

# Table definitions for base chat subsystem
MIGRATION_001_BASE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL CHECK (category IN ('profile', 'project')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id
    ON messages (conversation_id, id ASC);

CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
    ON conversations (updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_category
    ON memories (category);

CREATE INDEX IF NOT EXISTS idx_memories_updated_at
    ON memories (updated_at DESC);
"""

# Table definitions for career subsystem
MIGRATION_002_CAREER_SQL = """
-- 1. Verified Employers
CREATE TABLE IF NOT EXISTS employers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    domain TEXT,
    career_url TEXT,
    domain_verification_status TEXT NOT NULL 
        CHECK(domain_verification_status IN ('UNKNOWN', 'VERIFIED', 'PARTIALLY_VERIFIED', 'UNVERIFIED', 'SUSPICIOUS'))
        DEFAULT 'UNKNOWN',
    domain_verification_evidence TEXT,
    created_at TEXT NOT NULL
);

-- 2. Discovered Job Postings
CREATE TABLE IF NOT EXISTS job_postings (
    id TEXT PRIMARY KEY,
    employer_id TEXT,
    title TEXT NOT NULL,
    location TEXT NOT NULL,
    work_mode TEXT CHECK(work_mode IN ('remote', 'hybrid', 'onsite', 'unknown')) DEFAULT 'unknown',
    role_type TEXT CHECK(role_type IN ('internship', 'graduate', 'entry_level', 'experienced', 'unknown')) DEFAULT 'unknown',
    stipend_salary TEXT,
    min_cgpa REAL,
    eligible_grad_years TEXT,
    required_skills TEXT,
    preferred_skills TEXT,
    description TEXT,
    source_platform TEXT NOT NULL,
    source_url TEXT NOT NULL,
    official_apply_url TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
    discovered_at TEXT NOT NULL,
    FOREIGN KEY (employer_id) REFERENCES employers(id) ON DELETE SET NULL
);

-- 3. Multi-Signal Verification Records
CREATE TABLE IF NOT EXISTS job_verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    verification_status TEXT NOT NULL 
        CHECK(verification_status IN ('UNKNOWN', 'VERIFIED', 'PARTIALLY_VERIFIED', 'EXPIRED', 'UNVERIFIED', 'SUSPICIOUS'))
        DEFAULT 'UNKNOWN',
    requisition_active_status TEXT NOT NULL
        CHECK(requisition_active_status IN ('UNKNOWN', 'ACTIVE', 'INACTIVE', 'EXPIRED', 'NOT_FOUND', 'UNREACHABLE', 'IDENTITY_MISMATCH'))
        DEFAULT 'UNKNOWN',
    fee_audit_status TEXT NOT NULL
        CHECK(fee_audit_status IN ('UNKNOWN', 'NO_INDICATORS_FOUND', 'INDICATORS_FOUND', 'NOT_INSPECTED', 'VERIFIED_NO_FEES', 'SUSPICIOUS_FEES_DETECTED'))
        DEFAULT 'UNKNOWN',
    evidence_urls TEXT NOT NULL,
    evidence_data TEXT NOT NULL,
    failure_reasons TEXT,
    verified_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE CASCADE
);

-- 4. CV & Vault Storage (Encrypted at Rest)
CREATE TABLE IF NOT EXISTS cv_documents (
    id TEXT PRIMARY KEY,
    version_tag TEXT NOT NULL,
    version_number INTEGER NOT NULL DEFAULT 1 CHECK(version_number >= 1),
    parent_cv_id TEXT,
    is_master INTEGER NOT NULL DEFAULT 0 CHECK(is_master IN (0, 1)),
    file_format TEXT NOT NULL CHECK(file_format IN ('pdf', 'docx')),
    file_path_encrypted TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    encrypted_structured_profile TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('ACTIVE', 'SUPERSEDED', 'DELETED')) DEFAULT 'ACTIVE',
    created_at TEXT NOT NULL,
    FOREIGN KEY (parent_cv_id) REFERENCES cv_documents(id) ON DELETE SET NULL
);

-- 5. Deterministic Matching Evaluations
CREATE TABLE IF NOT EXISTS job_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    cv_id TEXT NOT NULL,
    match_score INTEGER CHECK(match_score IS NULL OR (match_score BETWEEN 0 AND 100)),
    matched_skills TEXT NOT NULL,
    missing_skills TEXT NOT NULL,
    eligibility_verdict TEXT NOT NULL 
        CHECK(eligibility_verdict IN ('ELIGIBLE', 'INELIGIBLE', 'UNCERTAIN')),
    analysis_breakdown TEXT NOT NULL,
    created_at TEXT NOT NULL,
    scoring_version TEXT DEFAULT '1.0.0',
    job_content_hash TEXT,
    cv_version_number INTEGER,
    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE CASCADE,
    FOREIGN KEY (cv_id) REFERENCES cv_documents(id) ON DELETE RESTRICT
);

-- 6. Applications State Machine & Cryptographic Approvals
CREATE TABLE IF NOT EXISTS applications (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    cv_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'SAVED', 'VERIFIED', 'SHORTLISTED', 'PREPARING', 
        'AWAITING_APPROVAL', 'APPLIED', 'ASSESSMENT', 
        'INTERVIEW', 'REJECTED', 'OFFER', 'WITHDRAWN'
    )) DEFAULT 'SAVED',
    tailored_cv_path_encrypted TEXT,
    cover_letter_text TEXT,
    encrypted_form_answers TEXT,
    approval_payload_hash TEXT,
    approval_status TEXT NOT NULL 
        CHECK(approval_status IN ('NONE', 'PENDING', 'APPROVED', 'INVALIDATED', 'CONSUMED'))
        DEFAULT 'NONE',
    approved_at TEXT,
    approval_expires_at TEXT,
    submission_method TEXT CHECK(submission_method IN ('SUPERVISED_ATS', 'MANUAL_HANDOVER', 'UNSPECIFIED')) DEFAULT 'UNSPECIFIED',
    submitted_at TEXT,
    confirmation_ref TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE RESTRICT,
    FOREIGN KEY (cv_id) REFERENCES cv_documents(id) ON DELETE RESTRICT
);

-- 7. Audit Log & Lifecycle Events
CREATE TABLE IF NOT EXISTS application_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK(event_type IN (
        'STATUS_CHANGE', 'VERIFICATION_UPDATE', 'PAYLOAD_DRAFTED', 
        'APPROVAL_GRANTED', 'APPROVAL_INVALIDATED', 'APPROVAL_CONSUMED', 
        'SUBMISSION_SUCCESS', 'MANUAL_HANDOVER', 'INTERVIEW_STAGE', 'NOTE_ADDED'
    )),
    from_status TEXT,
    to_status TEXT,
    payload_snapshot_hash TEXT,
    details TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE
);

-- Performance & Integrity Indexes
CREATE UNIQUE INDEX IF NOT EXISTS idx_job_postings_dedup 
    ON job_postings(source_platform, source_url);

CREATE INDEX IF NOT EXISTS idx_job_postings_search 
    ON job_postings(role_type, location, is_active);

CREATE INDEX IF NOT EXISTS idx_job_postings_employer 
    ON job_postings(employer_id);

CREATE INDEX IF NOT EXISTS idx_employers_domain 
    ON employers(domain);

CREATE INDEX IF NOT EXISTS idx_employers_status 
    ON employers(domain_verification_status);

CREATE INDEX IF NOT EXISTS idx_job_verifications_job 
    ON job_verifications(job_id);

CREATE INDEX IF NOT EXISTS idx_job_verifications_status 
    ON job_verifications(verification_status);

CREATE INDEX IF NOT EXISTS idx_cv_documents_master 
    ON cv_documents(is_master, status);

CREATE INDEX IF NOT EXISTS idx_cv_documents_sha256 
    ON cv_documents(file_sha256);

CREATE INDEX IF NOT EXISTS idx_job_matches_job_cv 
    ON job_matches(job_id, cv_id);

CREATE INDEX IF NOT EXISTS idx_applications_job 
    ON applications(job_id);

CREATE INDEX IF NOT EXISTS idx_applications_status 
    ON applications(status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_applications_approval 
    ON applications(approval_status);

CREATE INDEX IF NOT EXISTS idx_application_events_app 
    ON application_events(application_id, created_at ASC);
"""

# Migration 004: Job Discovery, Canonical URLs, and Deduplication Observations
MIGRATION_004_JOB_DISCOVERY_SQL = """
ALTER TABLE job_postings ADD COLUMN external_job_id TEXT;
ALTER TABLE job_postings ADD COLUMN canonical_url TEXT;
ALTER TABLE job_postings ADD COLUMN ats_provider TEXT 
    CHECK(ats_provider IN ('greenhouse', 'lever', 'ashby', 'workday', 'direct', 'other', 'none')) 
    DEFAULT 'none';
ALTER TABLE job_postings ADD COLUMN posted_at TEXT;
ALTER TABLE job_postings ADD COLUMN last_seen_at TEXT;
ALTER TABLE job_postings ADD COLUMN dedup_fingerprint TEXT;

CREATE TABLE IF NOT EXISTS job_source_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    source_provider TEXT NOT NULL,
    source_url TEXT NOT NULL,
    external_job_id TEXT,
    content_hash TEXT NOT NULL,
    raw_payload TEXT,
    observation_outcome TEXT NOT NULL 
        CHECK(observation_outcome IN ('NEW_POSTING', 'RE_OBSERVED', 'UPDATED', 'PARSE_FAILED', 'REJECTED')),
    observed_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_observations_job_id 
    ON job_source_observations(job_id, observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_observations_source 
    ON job_source_observations(source_provider, external_job_id);

CREATE INDEX IF NOT EXISTS idx_job_postings_dedup_fp 
    ON job_postings(dedup_fingerprint);

CREATE INDEX IF NOT EXISTS idx_job_postings_ext_id 
    ON job_postings(ats_provider, external_job_id);

CREATE INDEX IF NOT EXISTS idx_job_postings_canonical 
    ON job_postings(canonical_url);
"""

# Migration 005: Explainable Job-to-CV Matching Engine & Content Hashing
MIGRATION_005_JOB_MATCHING_SQL = """
ALTER TABLE job_matches RENAME TO job_matches_old;

CREATE TABLE job_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    cv_id TEXT NOT NULL,
    match_score INTEGER CHECK(match_score IS NULL OR (match_score BETWEEN 0 AND 100)),
    matched_skills TEXT NOT NULL,
    missing_skills TEXT NOT NULL,
    eligibility_verdict TEXT NOT NULL 
        CHECK(eligibility_verdict IN ('ELIGIBLE', 'INELIGIBLE', 'UNCERTAIN')),
    analysis_breakdown TEXT NOT NULL,
    created_at TEXT NOT NULL,
    scoring_version TEXT DEFAULT '1.0.0',
    job_content_hash TEXT,
    cv_version_number INTEGER,
    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE CASCADE,
    FOREIGN KEY (cv_id) REFERENCES cv_documents(id) ON DELETE RESTRICT
);

INSERT INTO job_matches (
    id, job_id, cv_id, match_score, matched_skills, missing_skills,
    eligibility_verdict, analysis_breakdown, created_at
)
SELECT 
    id, job_id, cv_id, match_score, matched_skills, missing_skills,
    eligibility_verdict, analysis_breakdown, created_at
FROM job_matches_old;

DROP TABLE job_matches_old;

CREATE INDEX IF NOT EXISTS idx_job_matches_job_cv 
    ON job_matches(job_id, cv_id);

CREATE INDEX IF NOT EXISTS idx_job_matches_lookup 
    ON job_matches(job_id, cv_id, job_content_hash);
"""

# Migration 006: Seniority Awareness, Evidence Sufficiency & Matching Calibration v2.0.0
MIGRATION_006_SENIORITY_MATCHING_SQL = """
ALTER TABLE job_matches ADD COLUMN seniority_verdict TEXT DEFAULT 'UNKNOWN'
    CHECK(seniority_verdict IN ('COMPATIBLE', 'STRETCH', 'MISMATCH', 'UNCERTAIN', 'UNKNOWN'));
ALTER TABLE job_matches ADD COLUMN role_seniority TEXT DEFAULT 'UNKNOWN'
    CHECK(role_seniority IN ('INTERNSHIP', 'ENTRY_LEVEL', 'MID_LEVEL', 'SENIOR', 'LEAD_STAFF', 'UNKNOWN'));
ALTER TABLE job_matches ADD COLUMN candidate_seniority TEXT DEFAULT 'UNKNOWN'
    CHECK(candidate_seniority IN ('DOCUMENTED_FRESHER', 'ENTRY_LEVEL_CANDIDATE', 'EXPERIENCED_CANDIDATE', 'EXPERIENCE_UNKNOWN', 'UNKNOWN'));
ALTER TABLE job_matches ADD COLUMN posting_sufficiency REAL DEFAULT 1.0;
ALTER TABLE job_matches ADD COLUMN candidate_completeness REAL DEFAULT 1.0;

CREATE INDEX IF NOT EXISTS idx_job_matches_seniority 
    ON job_matches(job_id, seniority_verdict);
"""

# Migration 003: Submission Lifecycle Separation
MIGRATION_003_SUBMISSION_LIFECYCLE_SQL = """
ALTER TABLE applications ADD COLUMN submission_status TEXT 
    CHECK(submission_status IN ('NOT_ATTEMPTED', 'ATTEMPTED', 'SUCCEEDED', 'FAILED', 'UNKNOWN')) 
    DEFAULT 'NOT_ATTEMPTED';

ALTER TABLE applications ADD COLUMN submission_attempted_at TEXT;
ALTER TABLE applications ADD COLUMN submission_error TEXT;

UPDATE applications SET submission_status = 'SUCCEEDED' WHERE status = 'APPLIED';

CREATE INDEX IF NOT EXISTS idx_applications_submission_status 
    ON applications(submission_status);

ALTER TABLE application_events RENAME TO application_events_old;

CREATE TABLE application_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK(event_type IN (
        'STATUS_CHANGE', 'VERIFICATION_UPDATE', 'PAYLOAD_DRAFTED', 
        'APPROVAL_GRANTED', 'APPROVAL_INVALIDATED', 'APPROVAL_CONSUMED', 
        'SUBMISSION_ATTEMPTED', 'SUBMISSION_SUCCESS', 'SUBMISSION_FAILED', 
        'SUBMISSION_OUTCOME_UNKNOWN', 'MANUAL_HANDOVER', 'INTERVIEW_STAGE', 'NOTE_ADDED'
    )),
    from_status TEXT,
    to_status TEXT,
    payload_snapshot_hash TEXT,
    details TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE
);

INSERT INTO application_events (
    id, application_id, event_type, from_status, to_status,
    payload_snapshot_hash, details, created_at
)
SELECT 
    id, application_id, event_type, from_status, to_status,
    payload_snapshot_hash, details, created_at
FROM application_events_old;

DROP TABLE application_events_old;

CREATE INDEX IF NOT EXISTS idx_application_events_app 
    ON application_events(application_id, created_at ASC);
"""


def _get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def get_applied_migrations(conn: sqlite3.Connection) -> set[int]:
    """Retrieve the set of applied migration versions.

    Handles fresh databases, databases with existing tables, and migrations tracking.
    """
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations';"
    )
    if cursor.fetchone() is None:
        return set()

    rows = conn.execute("SELECT version FROM schema_migrations;").fetchall()
    return {row[0] for row in rows}


def run_migration_step(
    conn: sqlite3.Connection, version: int, name: str, sql: str
) -> None:
    """Execute a migration step within an atomic transaction with rollback on failure."""
    cursor = conn.cursor()
    cursor.execute("BEGIN TRANSACTION;")
    try:
        clean_stmts: list[str] = []
        for raw_stmt in sql.split(";"):
            lines = [line for line in raw_stmt.splitlines() if not line.strip().startswith("--")]
            stmt = "\n".join(lines).strip()
            if stmt:
                clean_stmts.append(stmt)
        for stmt in clean_stmts:
            cursor.execute(stmt)
        cursor.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
            (version, name, _get_utc_now_iso()),
        )
        cursor.execute(f"PRAGMA user_version = {version};")
        cursor.execute("COMMIT;")
    except Exception:
        cursor.execute("ROLLBACK;")
        raise
    finally:
        cursor.close()


def apply_migrations(
    conn: sqlite3.Connection, encryption_service: Any = None
) -> int:
    """Apply pending versioned migrations idempotently within atomic transactions.

    Returns:
        The number of newly applied migrations (0 if already up to date).
    """
    applied = get_applied_migrations(conn)
    applied_count = 0

    # Ensure schema_migrations table exists
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """
    )
    conn.commit()

    # Migration 1: Base Chat Foundation
    if SCHEMA_VERSION_BASE not in applied:
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='conversations';"
        )
        existed = cursor.fetchone() is not None

        run_migration_step(conn, SCHEMA_VERSION_BASE, "001_base_schema", MIGRATION_001_BASE_SQL)
        applied.add(SCHEMA_VERSION_BASE)
        if not existed:
            applied_count += 1

    # Migration 2: Career Assistant Subsystem
    if SCHEMA_VERSION_CAREER not in applied:
        run_migration_step(conn, SCHEMA_VERSION_CAREER, "002_career_foundation", MIGRATION_002_CAREER_SQL)
        applied.add(SCHEMA_VERSION_CAREER)
        applied_count += 1

    # Migration 3: Submission Lifecycle Separation
    if SCHEMA_VERSION_SUBMISSION not in applied:
        run_migration_step(conn, SCHEMA_VERSION_SUBMISSION, "003_submission_lifecycle", MIGRATION_003_SUBMISSION_LIFECYCLE_SQL)
        applied.add(SCHEMA_VERSION_SUBMISSION)
        applied_count += 1

    # Migration 4: Job Discovery Foundation & Source Observations
    if SCHEMA_VERSION_DISCOVERY not in applied:
        run_migration_step(conn, SCHEMA_VERSION_DISCOVERY, "004_job_discovery", MIGRATION_004_JOB_DISCOVERY_SQL)
        applied.add(SCHEMA_VERSION_DISCOVERY)
        applied_count += 1

    # Migration 5: Explainable Job-to-CV Matching Engine
    if SCHEMA_VERSION_MATCHING not in applied:
        run_migration_step(conn, SCHEMA_VERSION_MATCHING, "005_job_matching", MIGRATION_005_JOB_MATCHING_SQL)
        applied.add(SCHEMA_VERSION_MATCHING)
        applied_count += 1

    # Migration 6: Seniority Awareness & Matching Calibration v2.0.0
    if SCHEMA_VERSION_SENIORITY_MATCHING not in applied:
        run_migration_step(conn, SCHEMA_VERSION_SENIORITY_MATCHING, "006_seniority_matching", MIGRATION_006_SENIORITY_MATCHING_SQL)
        applied.add(SCHEMA_VERSION_SENIORITY_MATCHING)
        applied_count += 1

    # Migration 7: Encrypted Applications & Tailoring Storage Subsystem
    if SCHEMA_VERSION_TAILORING_STORAGE not in applied:
        run_migration_007(conn, encryption_service=encryption_service)
        applied.add(SCHEMA_VERSION_TAILORING_STORAGE)
        applied_count += 1

    return applied_count




def run_migration_007(
    conn: sqlite3.Connection, encryption_service: Any = None
) -> None:
    """Execute Migration 007: Python-driven encrypted application storage & CV tailoring metadata.

    Hardened transaction safety (Milestones 5A.4 & 5C):
    - Refuses to begin Migration 007 if an unexpected transaction is active.
    - Records the original PRAGMA foreign_keys setting.
    - Disables foreign keys outside transaction.
    - Runs complete migration inside atomic transaction.
    - Reads legacy cover_letter_text and notes from applications table.
    - Encrypts non-empty values via Windows DPAPI before insertion.
    - Verifies decryption and content equality before dropping legacy table.
    - Preserves exact NULL, empty-string, whitespace, and multiline values.
    - Preserves all applications and application_events rows and relationships.
    - Creates tailored_cv_metadata, tailored_cv_decisions, application_attachments.
    - Runs PRAGMA foreign_key_check before commit.
    - Commits only after all encryption, verification, insertion, and integrity checks pass.
    - Rolls back on every failure.
    - Restores and verifies original foreign-key setting in finally block.
    - Raises MigrationSafetyError if foreign-key restoration fails.
    - Idempotent: safe to run against fresh DB or DB already at version 7.
    """
    if conn.in_transaction:
        raise MigrationSafetyError("Cannot begin Migration 007: database connection is already in an active transaction.")

    # Record original foreign-keys pragma
    orig_fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
    orig_fk = int(orig_fk_row[0]) if orig_fk_row is not None else 1

    applied = get_applied_migrations(conn)
    if SCHEMA_VERSION_TAILORING_STORAGE in applied:
        return

    # Disable foreign keys outside transaction
    conn.execute("PRAGMA foreign_keys = OFF;")
    orig_exc: BaseException | None = None
    try:
        if encryption_service is None:
            try:
                from amane.vault.encryption import WindowsDPAPIEncryptionService
                encryption_service = WindowsDPAPIEncryptionService()
            except Exception as exc:
                raise MigrationSafetyError(f"Encryption service unavailable for Migration 007: {exc}") from exc

        conn.execute("BEGIN IMMEDIATE;")

        # 1. Create tailored_cv_metadata, tailored_cv_decisions, application_attachments
        conn.execute("""
        CREATE TABLE IF NOT EXISTS tailored_cv_metadata (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            master_cv_id TEXT NOT NULL,
            cv_document_id TEXT,
            application_id TEXT,
            job_content_hash TEXT NOT NULL,
            master_cv_version INTEGER NOT NULL,
            master_cv_content_hash TEXT,
            tailored_version_number INTEGER NOT NULL DEFAULT 1,
            tailored_profile_encrypted BLOB NOT NULL,
            diffs_encrypted BLOB,
            claims_encrypted BLOB,
            pending_review_encrypted BLOB,
            rejected_audit_encrypted BLOB,
            approval_state TEXT NOT NULL CHECK(approval_state IN ('DRAFT', 'PENDING_REVIEW', 'APPROVED', 'REJECTED')) DEFAULT 'DRAFT',
            is_stale INTEGER NOT NULL DEFAULT 0 CHECK(is_stale IN (0, 1)),
            staleness_reason TEXT,
            tailoring_engine_version TEXT NOT NULL DEFAULT '2.0.0',
            validator_version TEXT NOT NULL DEFAULT '2.0.0',
            model_used TEXT NOT NULL,
            approved_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE RESTRICT,
            FOREIGN KEY (master_cv_id) REFERENCES cv_documents(id) ON DELETE RESTRICT,
            FOREIGN KEY (cv_document_id) REFERENCES cv_documents(id) ON DELETE SET NULL,
            FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE SET NULL
        );
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS tailored_cv_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tailored_cv_metadata_id TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('ACCEPTED', 'REJECTED')),
            decided_at TEXT NOT NULL,
            notes_encrypted BLOB,
            FOREIGN KEY (tailored_cv_metadata_id) REFERENCES tailored_cv_metadata(id) ON DELETE CASCADE
        );
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS application_attachments (
            id TEXT PRIMARY KEY,
            application_id TEXT NOT NULL,
            tailored_cv_id TEXT,
            attachment_type TEXT NOT NULL CHECK(attachment_type IN ('RESUME_PDF', 'RESUME_DOCX', 'COVER_LETTER', 'OTHER')),
            storage_path_encrypted BLOB NOT NULL,
            file_sha256 TEXT NOT NULL,
            exporter_version TEXT DEFAULT '1.0.0',
            created_at TEXT NOT NULL,
            FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
            FOREIGN KEY (tailored_cv_id) REFERENCES tailored_cv_metadata(id) ON DELETE SET NULL
        );
        """)

        # 2. Check applications table and upgrade
        app_check = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='applications';").fetchone()
        if app_check is not None:
            cols = [row[1] for row in conn.execute("PRAGMA table_info(applications);").fetchall()]
            if "cover_letter_encrypted" not in cols:
                conn.execute("""
                CREATE TABLE applications_new (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    cv_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN (
                        'SAVED', 'VERIFIED', 'SHORTLISTED', 'PREPARING', 
                        'AWAITING_APPROVAL', 'APPLIED', 'ASSESSMENT', 
                        'INTERVIEW', 'REJECTED', 'OFFER', 'WITHDRAWN'
                    )) DEFAULT 'SAVED',
                    tailored_cv_metadata_id TEXT,
                    tailored_cv_path_encrypted TEXT,
                    cover_letter_encrypted BLOB,
                    encrypted_form_answers TEXT,
                    approval_payload_hash TEXT,
                    approval_status TEXT NOT NULL 
                        CHECK(approval_status IN ('NONE', 'PENDING', 'APPROVED', 'INVALIDATED', 'CONSUMED'))
                        DEFAULT 'NONE',
                    approved_at TEXT,
                    approval_expires_at TEXT,
                    submission_method TEXT CHECK(submission_method IN ('SUPERVISED_ATS', 'MANUAL_HANDOVER', 'UNSPECIFIED')) DEFAULT 'UNSPECIFIED',
                    submitted_at TEXT,
                    confirmation_ref TEXT,
                    notes_encrypted BLOB,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    submission_status TEXT 
                        CHECK(submission_status IN ('NOT_ATTEMPTED', 'ATTEMPTED', 'SUCCEEDED', 'FAILED', 'UNKNOWN')) 
                        DEFAULT 'NOT_ATTEMPTED',
                    submission_attempted_at TEXT,
                    submission_error TEXT,
                    FOREIGN KEY (job_id) REFERENCES job_postings(id) ON DELETE RESTRICT,
                    FOREIGN KEY (cv_id) REFERENCES cv_documents(id) ON DELETE RESTRICT,
                    FOREIGN KEY (tailored_cv_metadata_id) REFERENCES tailored_cv_metadata(id) ON DELETE SET NULL
                );
                """)

                # Read existing legacy rows
                cur = conn.execute("SELECT * FROM applications;")
                col_names = [d[0] for d in cur.description]
                legacy_rows = cur.fetchall()

                for r in legacy_rows:
                    row_dict = dict(zip(col_names, r))
                    cl_text = row_dict.get("cover_letter_text")
                    notes_text = row_dict.get("notes")

                    cl_encrypted = None
                    if cl_text is not None:
                        raw_cl = cl_text.encode("utf-8")
                        cl_encrypted = encryption_service.encrypt(raw_cl)
                        # Verify decryption and exact byte equality
                        decrypted_cl = encryption_service.decrypt(cl_encrypted)
                        if decrypted_cl != raw_cl:
                            raise MigrationSafetyError("DPAPI encryption roundtrip verification failed for cover_letter_text.")

                    notes_encrypted = None
                    if notes_text is not None:
                        raw_notes = notes_text.encode("utf-8")
                        notes_encrypted = encryption_service.encrypt(raw_notes)
                        # Verify decryption and exact byte equality
                        decrypted_notes = encryption_service.decrypt(notes_encrypted)
                        if decrypted_notes != raw_notes:
                            raise MigrationSafetyError("DPAPI encryption roundtrip verification failed for notes.")

                    conn.execute("""
                    INSERT INTO applications_new (
                        id, job_id, cv_id, status, tailored_cv_metadata_id,
                        tailored_cv_path_encrypted, cover_letter_encrypted,
                        encrypted_form_answers, approval_payload_hash,
                        approval_status, approved_at, approval_expires_at,
                        submission_method, submitted_at, confirmation_ref,
                        notes_encrypted, created_at, updated_at,
                        submission_status, submission_attempted_at, submission_error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """, (
                        row_dict["id"],
                        row_dict["job_id"],
                        row_dict["cv_id"],
                        row_dict["status"],
                        None,  # tailored_cv_metadata_id
                        row_dict.get("tailored_cv_path_encrypted"),
                        cl_encrypted,
                        row_dict.get("encrypted_form_answers"),
                        row_dict.get("approval_payload_hash"),
                        row_dict.get("approval_status", "NONE"),
                        row_dict.get("approved_at"),
                        row_dict.get("approval_expires_at"),
                        row_dict.get("submission_method", "UNSPECIFIED"),
                        row_dict.get("submitted_at"),
                        row_dict.get("confirmation_ref"),
                        notes_encrypted,
                        row_dict["created_at"],
                        row_dict["updated_at"],
                        row_dict.get("submission_status", "NOT_ATTEMPTED"),
                        row_dict.get("submission_attempted_at"),
                        row_dict.get("submission_error"),
                    ))

                # Verify row count equality
                new_count = conn.execute("SELECT COUNT(*) FROM applications_new;").fetchone()[0]
                if len(legacy_rows) != new_count:
                    raise MigrationSafetyError(
                        f"Row count mismatch between legacy applications ({len(legacy_rows)}) and replacement table ({new_count})."
                    )

                conn.execute("DROP TABLE applications;")
                conn.execute("ALTER TABLE applications_new RENAME TO applications;")

        # Recreate indexes on applications
        conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_job ON applications(job_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_status ON applications(status, updated_at DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_approval ON applications(approval_status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_submission_status ON applications(submission_status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_tailored_cv ON applications(tailored_cv_metadata_id);")

        # Indexes on tailored_cv_metadata
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tailored_cv_job ON tailored_cv_metadata(job_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tailored_cv_master ON tailored_cv_metadata(master_cv_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tailored_cv_state ON tailored_cv_metadata(approval_state);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tailored_cv_stale ON tailored_cv_metadata(is_stale);")

        # Indexes on decisions and attachments
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tailored_cv_decisions_tcv ON tailored_cv_decisions(tailored_cv_metadata_id);")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_tailored_cv_decisions_unique ON tailored_cv_decisions(tailored_cv_metadata_id, claim_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_application_attachments_app ON application_attachments(application_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_application_attachments_tcv ON application_attachments(tailored_cv_id);")

        # 3. Foreign key integrity check before commit
        violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if violations:
            raise MigrationSafetyError(f"PRAGMA foreign_key_check failed with {len(violations)} violation(s).")

        # 4. Record migration in transaction
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
            (SCHEMA_VERSION_TAILORING_STORAGE, "007_tailoring_storage", _get_utc_now_iso()),
        )

        # Commit transaction atomically
        conn.execute("COMMIT;")

        # Update pragma user_version only after verified successful commit
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION_TAILORING_STORAGE};")
    except BaseException as exc:
        orig_exc = exc
        # Handle failed or uncertain transaction
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK;")
            except Exception as rb_exc:
                raise MigrationSafetyError(
                    f"Fatal transaction failure: rollback failed after migration error: {rb_exc}. Connection state is unusable."
                ) from orig_exc

        # Ensure failed migration cannot leave schema reported as version 7
        try:
            ver_row = conn.execute("PRAGMA user_version;").fetchone()
            curr_ver = int(ver_row[0]) if ver_row is not None else 0
            if curr_ver >= SCHEMA_VERSION_TAILORING_STORAGE:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION_SENIORITY_MATCHING};")
        except Exception:
            pass

        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
        raise orig_exc
    finally:
        # Restore and verify foreign-key setting without masking original migration error
        try:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            conn.execute(f"PRAGMA foreign_keys = {1 if orig_fk else 0};")
            restored_fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            restored_fk = int(restored_fk_row[0]) if restored_fk_row is not None else 0
            if restored_fk != orig_fk:
                fk_error = MigrationSafetyError(
                    f"Critical safety failure: could not restore foreign_keys setting (expected {orig_fk}, got {restored_fk})."
                )
                if orig_exc is not None:
                    raise fk_error from orig_exc
                else:
                    raise fk_error
        except Exception as cleanup_exc:
            if orig_exc is not None:
                raise MigrationSafetyError(
                    f"Migration failed with ({orig_exc}) and foreign_keys restoration encountered an error: {cleanup_exc}"
                ) from orig_exc
            raise



def init_career_schema(
    conn: sqlite3.Connection, encryption_service: Any = None
) -> None:
    """Initialize or upgrade career schema tables and indexes idempotently."""
    apply_migrations(conn, encryption_service=encryption_service)

