"""Comprehensive test suite for Migration 007 (Milestone 5C).

Tests:
1. Fresh database migration (migrations 1 through 7 applied from scratch).
2. Existing database at version 6 with no applications (upgrade to version 7).
3. Legacy application with NULL cover_letter_text and notes.
4. Legacy application with empty string "" cover_letter_text and notes.
5. Legacy application with multiline, unicode, and whitespace-preserving content.
6. Encryption and decryption roundtrip verification: ciphertext in SQLite is valid DPAPI blob and decrypts to exact original plaintext.
7. Zero plaintext in SQLite: inspecting raw SQLite rows confirms cover_letter_encrypted and notes_encrypted are binary BLOBs and plaintext does not appear in table.
8. application_events integrity: all events for applications remain linked and preserved after table replacement.
9. Foreign key check pass: PRAGMA foreign_key_check passes with no violations.
10. Migration safety: refuses to run if connection is already in transaction (conn.in_transaction).
11. Migration safety: foreign keys setting restored to original value after commit.
12. Migration failure & rollback: if DPAPI encryption fails mid-migration, entire migration rolls back, legacy table is intact, schema version remains 6, foreign keys setting restored.
13. Migration failure & rollback: if row count or foreign key check fails, transaction rolls back cleanly.
14. Idempotency: running Migration 007 again on an already upgraded version 7 database succeeds without error and without duplicating or corrupting data.
"""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock
import pytest

from amane.storage.career_schema import (
    MIGRATION_001_BASE_SQL,
    MIGRATION_002_CAREER_SQL,
    MIGRATION_003_SUBMISSION_LIFECYCLE_SQL,
    MIGRATION_004_JOB_DISCOVERY_SQL,
    MIGRATION_005_JOB_MATCHING_SQL,
    MIGRATION_006_SENIORITY_MATCHING_SQL,
    SCHEMA_VERSION_SENIORITY_MATCHING,
    SCHEMA_VERSION_TAILORING_STORAGE,
    MigrationSafetyError,
    apply_migrations,
    get_applied_migrations,
    init_career_schema,
    run_migration_007,
    run_migration_step,
)
from amane.vault.encryption import WindowsDPAPIEncryptionService


def _setup_schema_v6_db() -> sqlite3.Connection:
    """Set up an in-memory SQLite database migrated up to version 6 (pre-migration-007)."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    # Apply migrations 1 through 6 manually
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """
    )
    run_migration_step(conn, 1, "001_base_schema", MIGRATION_001_BASE_SQL)
    run_migration_step(conn, 2, "002_career_foundation", MIGRATION_002_CAREER_SQL)
    run_migration_step(conn, 3, "003_submission_lifecycle", MIGRATION_003_SUBMISSION_LIFECYCLE_SQL)
    run_migration_step(conn, 4, "004_job_discovery", MIGRATION_004_JOB_DISCOVERY_SQL)
    run_migration_step(conn, 5, "005_job_matching", MIGRATION_005_JOB_MATCHING_SQL)
    run_migration_step(conn, 6, "006_seniority_matching", MIGRATION_006_SENIORITY_MATCHING_SQL)

    assert get_applied_migrations(conn) == {1, 2, 3, 4, 5, 6}
    assert conn.execute("PRAGMA user_version;").fetchone()[0] == 6
    return conn


def _seed_sample_data(conn: sqlite3.Connection) -> tuple[str, str]:
    """Seed sample job posting and master CV document for application foreign keys."""
    job_id = "job-test-001"
    cv_id = "cv-test-001"
    conn.execute(
        """
        INSERT INTO job_postings (
            id, title, location, source_platform, source_url, is_active, discovered_at
        ) VALUES (?, 'Senior Engineer', 'Tokyo', 'direct', 'https://example.com/job/1', 1, '2026-11-01T00:00:00Z');
        """,
        (job_id,),
    )
    conn.execute(
        """
        INSERT INTO cv_documents (
            id, version_tag, version_number, is_master, file_format,
            file_path_encrypted, file_sha256, encrypted_structured_profile, status, created_at
        ) VALUES (?, 'v1.0', 1, 1, 'pdf', 'enc://file', 'hash123', 'enc://profile', 'ACTIVE', '2026-11-01T00:00:00Z');
        """,
        (cv_id,),
    )
    conn.commit()
    return job_id, cv_id


class TestMigration007:
    """Test suite for Migration 007 covering all transaction-safety and encryption invariants."""

    def test_01_fresh_database_applies_all_migrations(self) -> None:
        """Scenario 1: Fresh database migration applies all migrations up to version 7."""
        conn = sqlite3.connect(":memory:")
        try:
            count = apply_migrations(conn)
            assert count == 7
            applied = get_applied_migrations(conn)
            assert applied == {1, 2, 3, 4, 5, 6, 7}
            user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
            assert user_ver == SCHEMA_VERSION_TAILORING_STORAGE

            # Check new tables exist
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
            assert "tailored_cv_metadata" in tables
            assert "tailored_cv_decisions" in tables
            assert "application_attachments" in tables
            assert "applications" in tables
        finally:
            conn.close()

    def test_02_upgrade_v6_empty_applications(self) -> None:
        """Scenario 2: Existing DB at version 6 with no applications upgrades cleanly."""
        conn = _setup_schema_v6_db()
        try:
            assert get_applied_migrations(conn) == {1, 2, 3, 4, 5, 6}
            run_migration_007(conn)
            assert get_applied_migrations(conn) == {1, 2, 3, 4, 5, 6, 7}
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 7

            cols = {c[1] for c in conn.execute("PRAGMA table_info(applications);").fetchall()}
            assert "cover_letter_encrypted" in cols
            assert "notes_encrypted" in cols
            assert "tailored_cv_metadata_id" in cols
            assert "cover_letter_text" not in cols
            assert "notes" not in cols
        finally:
            conn.close()

    def test_03_legacy_application_null_values(self) -> None:
        """Scenario 3: Legacy application with NULL cover_letter_text and notes preserves NULL semantics."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                ) VALUES ('app-null', ?, ?, 'SAVED', NULL, NULL, '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            run_migration_007(conn)

            row = conn.execute("SELECT * FROM applications WHERE id = 'app-null';").fetchone()
            assert row["cover_letter_encrypted"] is None
            assert row["notes_encrypted"] is None
            assert row["status"] == "SAVED"
        finally:
            conn.close()

    def test_04_legacy_application_empty_strings(self) -> None:
        """Scenario 4: Legacy application with empty string "" cover_letter_text and notes encrypts cleanly."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                ) VALUES ('app-empty', ?, ?, 'SAVED', '', '', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            run_migration_007(conn)

            row = conn.execute("SELECT * FROM applications WHERE id = 'app-empty';").fetchone()
            assert row["cover_letter_encrypted"] == b""
            assert row["notes_encrypted"] == b""
        finally:
            conn.close()

    def test_05_legacy_application_multiline_and_whitespace(self) -> None:
        """Scenario 5: Preserves exact multiline, whitespace, and Unicode content."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            original_cover_letter = "  Dear Hiring Manager,\n\nI am applying with enthusiasm!   \n\tSkills: Python & AI.  "
            original_notes = "Candidate note: 東京オフィス希望。\nLine 2 with spaces   "

            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                ) VALUES ('app-rich', ?, ?, 'PREPARING', ?, ?, '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id, original_cover_letter, original_notes),
            )
            conn.commit()

            run_migration_007(conn)

            row = conn.execute("SELECT * FROM applications WHERE id = 'app-rich';").fetchone()
            dpapi = WindowsDPAPIEncryptionService()
            decrypted_cl = dpapi.decrypt(row["cover_letter_encrypted"]).decode("utf-8")
            decrypted_notes = dpapi.decrypt(row["notes_encrypted"]).decode("utf-8")

            assert decrypted_cl == original_cover_letter
            assert decrypted_notes == original_notes
        finally:
            conn.close()

    def test_06_encryption_decryption_roundtrip(self) -> None:
        """Scenario 6: Ciphertext in SQLite is a valid DPAPI blob and decrypts to original plaintext."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            text_cl = "Cover letter text for testing DPAPI roundtrip."
            text_notes = "Internal screening note."
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                ) VALUES ('app-rt', ?, ?, 'SAVED', ?, ?, '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id, text_cl, text_notes),
            )
            conn.commit()

            run_migration_007(conn)

            row = conn.execute("SELECT * FROM applications WHERE id = 'app-rt';").fetchone()
            assert isinstance(row["cover_letter_encrypted"], bytes)
            assert isinstance(row["notes_encrypted"], bytes)

            dpapi = WindowsDPAPIEncryptionService()
            assert dpapi.decrypt(row["cover_letter_encrypted"]).decode("utf-8") == text_cl
            assert dpapi.decrypt(row["notes_encrypted"]).decode("utf-8") == text_notes
        finally:
            conn.close()

    def test_07_zero_plaintext_in_sqlite(self) -> None:
        """Scenario 7: Zero plaintext candidate data is stored in SQLite table columns."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            secret_word = "SUPER_SECRET_CANDIDATE_PHRASE_999"
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                ) VALUES ('app-secret', ?, ?, 'SAVED', ?, ?, '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id, f"My cover letter {secret_word}", f"Notes {secret_word}"),
            )
            conn.commit()

            run_migration_007(conn)

            # Query raw text from SQLite to verify secret phrase does not exist as text anywhere in row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM applications WHERE id = 'app-secret';")
            raw_row = cursor.fetchone()
            for val in raw_row:
                if isinstance(val, str):
                    assert secret_word not in val, f"Plaintext leak found in column: {val}"
                elif isinstance(val, bytes):
                    assert secret_word.encode("utf-8") not in val, "Plaintext bytes found unencrypted in blob!"
        finally:
            conn.close()

    def test_08_application_events_integrity_preserved(self) -> None:
        """Scenario 8: application_events relationship and data are preserved across table migration."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, created_at, updated_at
                ) VALUES ('app-ev-test', ?, ?, 'SAVED', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, from_status, to_status, details, created_at
                ) VALUES ('app-ev-test', 'STATUS_CHANGE', NULL, 'SAVED', 'Initial creation', '2026-11-01');
                """
            )
            conn.commit()

            run_migration_007(conn)

            # Verify event is still linked to the application
            events = conn.execute(
                "SELECT * FROM application_events WHERE application_id = 'app-ev-test';"
            ).fetchall()
            assert len(events) == 1
            assert events[0]["details"] == "Initial creation"
        finally:
            conn.close()

    def test_09_foreign_key_check_passes(self) -> None:
        """Scenario 9: PRAGMA foreign_key_check passes with zero violations after migration."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, created_at, updated_at
                ) VALUES ('app-fk-test', ?, ?, 'SAVED', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            run_migration_007(conn)

            violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            assert len(violations) == 0
        finally:
            conn.close()

    def test_10_refuses_when_inside_active_transaction(self) -> None:
        """Scenario 10: Refuses to run if connection is already in transaction."""
        conn = _setup_schema_v6_db()
        try:
            conn.execute("BEGIN TRANSACTION;")
            assert conn.in_transaction

            with pytest.raises(MigrationSafetyError) as exc_info:
                run_migration_007(conn)

            assert "already in an active transaction" in str(exc_info.value)
            conn.execute("ROLLBACK;")
        finally:
            conn.close()

    def test_11_restores_foreign_keys_pragma_on_success(self) -> None:
        """Scenario 11: PRAGMA foreign_keys is strictly restored to original state."""
        conn = _setup_schema_v6_db()
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1

            run_migration_007(conn)

            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        finally:
            conn.close()

    def test_12_encryption_failure_rolls_back_and_restores_fk(self) -> None:
        """Scenario 12: DPAPI encryption failure mid-migration rolls back safely, keeping schema v6."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, created_at, updated_at
                ) VALUES ('app-fail', ?, ?, 'SAVED', 'Will fail encryption', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            # Mock encryption service that fails
            failing_encryption = MagicMock()
            failing_encryption.encrypt.side_effect = RuntimeError("CryptProtectData failed simulated")

            conn.execute("PRAGMA foreign_keys = ON;")
            with pytest.raises(RuntimeError):
                run_migration_007(conn, encryption_service=failing_encryption)

            # Assert rollback: user_version is still 6, schema_migrations has not recorded 7
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 6
            assert 7 not in get_applied_migrations(conn)

            # Assert legacy table is intact with plaintext
            row = conn.execute("SELECT cover_letter_text FROM applications WHERE id = 'app-fail';").fetchone()
            assert row["cover_letter_text"] == "Will fail encryption"

            # Assert foreign_keys restored to 1
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        finally:
            conn.close()

    def test_13_decryption_mismatch_rolls_back(self) -> None:
        """Scenario 13: Decryption roundtrip mismatch raises MigrationSafetyError and rolls back."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, created_at, updated_at
                ) VALUES ('app-corrupt', ?, ?, 'SAVED', 'Original Text', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            # Mock encryption service where decrypt does not match encrypt
            corrupt_service = MagicMock()
            corrupt_service.encrypt.return_value = b"ciphertext"
            corrupt_service.decrypt.return_value = b"CORRUPTED_DIFFERENT_TEXT"

            with pytest.raises(MigrationSafetyError) as exc_info:
                run_migration_007(conn, encryption_service=corrupt_service)

            assert "roundtrip verification failed" in str(exc_info.value)
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 6
            assert 7 not in get_applied_migrations(conn)
        finally:
            conn.close()

    def test_14_idempotency_running_on_v7_is_safe(self) -> None:
        """Scenario 14: Running Migration 007 again on an already upgraded version 7 DB is safe and idempotent."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, created_at, updated_at
                ) VALUES ('app-idem', ?, ?, 'SAVED', 'My Letter', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            # First run: upgrades to 7
            run_migration_007(conn)
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 7
            count_before = conn.execute("SELECT COUNT(*) FROM applications;").fetchone()[0]

            # Second run: should be idempotent and no-op
            run_migration_007(conn)
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 7
            count_after = conn.execute("SELECT COUNT(*) FROM applications;").fetchone()[0]
            assert count_before == count_after
        finally:
            conn.close()

    def test_15_uncertain_commit_recovery_and_cleanup(self) -> None:
        """Scenario 15: Failure during COMMIT rolls back, ensures user_version is 6, and restores foreign keys."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)
            conn.execute(
                """
                INSERT INTO applications (
                    id, job_id, cv_id, status, cover_letter_text, created_at, updated_at
                ) VALUES ('app-commit-fail', ?, ?, 'SAVED', 'Commit test', '2026-11-01', '2026-11-01');
                """,
                (job_id, cv_id),
            )
            conn.commit()

            # Wrap conn in a proxy to simulate failure specifically during COMMIT
            class CommitFailingConnection:
                def __init__(self, target_conn):
                    self._target = target_conn
                    self.fail_on_commit = True

                def __getattr__(self, name):
                    return getattr(self._target, name)

                def execute(self, sql, *args, **kwargs):
                    if self.fail_on_commit and sql.strip().upper() == "COMMIT;":
                        raise sqlite3.OperationalError("Simulated disk I/O error during COMMIT")
                    return self._target.execute(sql, *args, **kwargs)

            proxy = CommitFailingConnection(conn)

            with pytest.raises(sqlite3.OperationalError) as exc_info:
                run_migration_007(proxy)

            assert "Simulated disk I/O error during COMMIT" in str(exc_info.value)

            # Invariant: schema version must NOT be 7
            assert conn.execute("PRAGMA user_version;").fetchone()[0] == 6
            assert 7 not in get_applied_migrations(conn)

            # Invariant: foreign_keys must be restored to 1
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        finally:
            conn.close()

    def test_16_multiple_applications_and_events_preservation(self) -> None:
        """Scenario 16: Multiple applications across lifecycle statuses and their audit events are preserved."""
        conn = _setup_schema_v6_db()
        try:
            job_id, cv_id = _seed_sample_data(conn)

            statuses = ["SAVED", "PREPARING", "AWAITING_APPROVAL", "APPLIED"]
            for idx, st in enumerate(statuses, start=1):
                app_id = f"app-multi-{idx}"
                conn.execute(
                    """
                    INSERT INTO applications (
                        id, job_id, cv_id, status, cover_letter_text, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, '2026-11-01', '2026-11-01');
                    """,
                    (app_id, job_id, cv_id, st, f"Cover letter for {st}", f"Note for {st}"),
                )
                conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, from_status, to_status, details, created_at
                    ) VALUES (?, 'STATUS_CHANGE', NULL, ?, ?, '2026-11-01');
                    """,
                    (app_id, st, f"Transitioned to {st}"),
                )
            conn.commit()

            run_migration_007(conn)

            # Verify all 4 applications exist with preserved statuses and decrypted content
            dpapi = WindowsDPAPIEncryptionService()
            for idx, st in enumerate(statuses, start=1):
                app_id = f"app-multi-{idx}"
                row = conn.execute("SELECT * FROM applications WHERE id = ?;", (app_id,)).fetchone()
                assert row is not None
                assert row["status"] == st
                assert dpapi.decrypt(row["cover_letter_encrypted"]).decode("utf-8") == f"Cover letter for {st}"
                assert dpapi.decrypt(row["notes_encrypted"]).decode("utf-8") == f"Note for {st}"

                # Verify events preserved
                events = conn.execute(
                    "SELECT * FROM application_events WHERE application_id = ?;", (app_id,)
                ).fetchall()
                assert len(events) == 1
                assert events[0]["to_status"] == st

            # Verify foreign key check passes
            assert len(conn.execute("PRAGMA foreign_key_check;").fetchall()) == 0
        finally:
            conn.close()
