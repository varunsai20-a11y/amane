"""Amane Milestone 5F.2.1 — SQLite Transaction Isolation Audit Tests.

Verifies:
1. Exact transaction start semantics: BEGIN IMMEDIATE acquires RESERVED lock before any SELECT reads.
2. Competing write attempt during package approval is blocked by RESERVED lock.
3. Competing write attempt during authorization consumption is blocked by RESERVED lock.
4. Competing write attempt during approval revocation is blocked by RESERVED lock.
5. All reads, checks, and writes occur strictly within the serialized transaction boundary.
6. Transaction rollback leaves database completely clean, uncorrupted, and connection reusable.
7. Lock-busy / timeout condition raises clean PackageAuthorizationError without corrupted state.
8. Two simultaneous consumers result in exactly one successful consumption.
9. Concurrent revocation and consumption are strictly mutually exclusive.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import pytest

from amane.applications.models import (
    ApplicationPackageError,
    AuthorizationReplayError,
    PackageAuthorizationError,
    PackageAuthorizationRecord,
    PackageIntegrityError,
    PackageNotFoundError,
    hash_authorization_token,
)
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.service import ApplicationPackageService, immediate_transaction
from amane.export.service import CVExportService
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.tailoring.models import (
    ClaimProvenance,
    FieldDiff,
    TailoredProfile,
)
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def isolation_env(tmp_path: Path):
    """Fixture providing isolated database, encryption, export service, and sealed package."""
    db_path = tmp_path / "isolation_audit.db"
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)
    repo = CareerRepository(conn, encryption_service=enc_service)

    # 1. Employer & Job
    emp = repo.create_employer("Isolation Corp", domain="isolation.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Transaction Isolation Specialist",
        description="Verify SQLite BEGIN IMMEDIATE RESERVED lock boundaries.",
        location="Remote",
        required_skills="Python, SQLite, Concurrency",
        source_platform="career_site",
        source_url="https://isolation.example.com/jobs/1",
    )

    # 2. Master CV & child CV
    master_doc = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="1111222233334444" * 4,
        encrypted_structured_profile="enc://cv_vault/prof.json.enc",
        status="ACTIVE",
    )
    child_cv = repo.create_cv_document(
        version_tag="tailored-v1.0",
        version_number=1,
        is_master=False,
        parent_cv_id=master_doc.id,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/child.pdf.enc",
        file_sha256="5555666677778888" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    # 3. Tailored Profile & Claims
    profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Candidate Isolation",
        email="isolation@example.com",
        phone="+91 98888 77777",
        summary="Specialist in SQLite transaction isolation and concurrency protocols.",
        skills=["Python", "SQLite", "Concurrency"],
        work_experience=[
            {
                "company": "Lock Labs",
                "role": "Isolation Engineer",
                "duration": "2022 - Present",
                "highlights": ["Implemented BEGIN IMMEDIATE serialization"],
            }
        ],
        education=[{"degree": "B.Tech Computer Science", "institution": "State University", "year": "2021"}],
    )
    claims = [
        ClaimProvenance(
            claim_id="cl_iso_1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
        ClaimProvenance(
            claim_id="cl_iso_2",
            section="skills",
            item_index=1,
            tailored_text="SQLite",
            source_text="SQLite",
            verdict="SUPPORTED",
        ),
    ]
    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="MODIFIED",
            original_value=["Python"],
            tailored_value=["Python", "SQLite", "Concurrency"],
            explanation="Added SQLite and concurrency skills",
        )
    ]
    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_cv.id,
        tailored_profile=profile,
        claims=claims,
        diffs=diffs,
        model_used="isolation-model",
    )
    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    # 4. Export files
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=repo, export_dir=export_dir)
    pdf_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    docx_art = exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    # Clean any uncommitted fixture transactions
    if conn.in_transaction:
        conn.commit()

    return {
        "db_path": db_path,
        "conn": conn,
        "repo": repo,
        "job": job,
        "master_doc": master_doc,
        "child_cv": child_cv,
        "tcv": approved_tcv,
        "export_dir": export_dir,
    }


def _resolve_and_seal(svc: ApplicationPackageService, job_id: str) -> str:
    """Helper to create, answer questions, and seal a package."""
    pkg = svc.create_package(job_id)
    val = svc.validate_package(pkg.id)
    cur_id = pkg.id
    for q_id in list(val.unresolved_questions):
        p = svc.edit_question(cur_id, q_id, f"Answer for {q_id}")
        cur_id = p.id
    svc.seal_package(cur_id)
    return cur_id


# =============================================================================
# 1. Transaction Start Semantics: BEGIN IMMEDIATE Acquires Lock Before Reads
# =============================================================================

def test_immediate_transaction_starts_write_lock_before_reads(isolation_env):
    """Verify that immediate_transaction executes BEGIN IMMEDIATE on entry so conn.in_transaction is True before reads."""
    conn = isolation_env["conn"]
    db_path = isolation_env["db_path"]

    assert not conn.in_transaction

    with immediate_transaction(conn):
        # Transaction must be active immediately upon entering block
        assert conn.in_transaction

        # A concurrent writer on a separate connection must be blocked immediately
        conn2 = sqlite3.connect(str(db_path), timeout=0.05)
        try:
            with pytest.raises(sqlite3.OperationalError) as exc:
                conn2.execute("BEGIN IMMEDIATE;")
            assert "database is locked" in str(exc.value).lower()
        finally:
            conn2.close()

    # After exiting block cleanly, transaction is committed
    assert not conn.in_transaction


# =============================================================================
# 2. Competing Write Attempt During Package Approval is Blocked
# =============================================================================

def test_competing_write_during_package_approval_is_blocked(isolation_env):
    """Verify that a second connection attempting to modify package or job during approve_package is blocked."""
    repo = isolation_env["repo"]
    conn = isolation_env["conn"]
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)

    # Monkeypatch verify_sealed_package during approval to simulate concurrency window
    original_verify = svc.verify_sealed_package
    blocked_error_caught = []

    def verify_with_concurrent_probe(p_id):
        assert conn.in_transaction, "Write transaction MUST be started before verify_sealed_package"
        # While connection 1 holds RESERVED lock, connection 2 tries to mutate the package
        conn2 = sqlite3.connect(str(db_path), timeout=0.05)
        conn2.row_factory = sqlite3.Row
        try:
            conn2.execute("UPDATE application_packages SET status = 'DRAFT' WHERE id = ?;", (pkg_id,))
        except sqlite3.OperationalError as exc:
            blocked_error_caught.append(str(exc))
        finally:
            conn2.close()
        return original_verify(p_id)

    svc.verify_sealed_package = verify_with_concurrent_probe  # type: ignore[method-assign]
    auth = svc.approve_package(pkg_id, user_confirmation=True)

    assert auth.approval_status == "APPROVED"
    assert len(blocked_error_caught) == 1
    assert "database is locked" in blocked_error_caught[0].lower()


# =============================================================================
# 3. Competing Write Attempt During Authorization Consumption is Blocked
# =============================================================================

def test_competing_write_during_consumption_is_blocked(isolation_env):
    """Verify that a second connection attempting to mutate database during consumption is blocked."""
    repo = isolation_env["repo"]
    conn = isolation_env["conn"]
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)
    auth = svc.approve_package(pkg_id, user_confirmation=True)
    token = auth.authorization_token

    original_verify = svc.verify_sealed_package
    blocked_error_caught = []

    def verify_with_concurrent_probe(p_id):
        assert conn.in_transaction, "Write transaction MUST be started before verification in consumption"
        conn2 = sqlite3.connect(str(db_path), timeout=0.05)
        conn2.row_factory = sqlite3.Row
        try:
            conn2.execute("UPDATE package_authorizations SET approval_status = 'REVOKED' WHERE id = ?;", (auth.id,))
        except sqlite3.OperationalError as exc:
            blocked_error_caught.append(str(exc))
        finally:
            conn2.close()
        return original_verify(p_id)

    svc.verify_sealed_package = verify_with_concurrent_probe  # type: ignore[method-assign]
    consumed_auth = svc.consume_package_authorization(token)

    assert consumed_auth.approval_status == "CONSUMED"
    assert len(blocked_error_caught) == 1
    assert "database is locked" in blocked_error_caught[0].lower()


# =============================================================================
# 4. Competing Write Attempt During Approval Revocation is Blocked
# =============================================================================

def test_competing_write_during_revocation_is_blocked(isolation_env):
    """Verify that a second connection attempting to mutate database during revoke_package_approval is blocked."""
    repo = isolation_env["repo"]
    conn = isolation_env["conn"]
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)
    auth = svc.approve_package(pkg_id, user_confirmation=True)

    original_get_auth = svc.package_repo.get_active_authorization_for_package
    blocked_error_caught = []

    def get_auth_with_probe(p_id):
        assert conn.in_transaction, "Write transaction MUST be started before reading active authorization"
        conn2 = sqlite3.connect(str(db_path), timeout=0.05)
        conn2.row_factory = sqlite3.Row
        try:
            conn2.execute("UPDATE package_authorizations SET approval_status = 'CONSUMED' WHERE id = ?;", (auth.id,))
        except sqlite3.OperationalError as exc:
            blocked_error_caught.append(str(exc))
        finally:
            conn2.close()
        return original_get_auth(p_id)

    svc.package_repo.get_active_authorization_for_package = get_auth_with_probe  # type: ignore[method-assign]
    rev_auth = svc.revoke_package_approval(pkg_id, reason="User withdrew consent", user_confirmation=True)

    assert rev_auth.approval_status == "REVOKED"
    assert len(blocked_error_caught) == 1
    assert "database is locked" in blocked_error_caught[0].lower()


# =============================================================================
# 5. Rollback Leaves Database Clean and Connection Usable
# =============================================================================

def test_rollback_leaves_database_clean_and_connection_usable(isolation_env):
    """Verify that a failed approval or consumption rolls back completely and leaves connection usable."""
    repo = isolation_env["repo"]
    conn = isolation_env["conn"]
    job = isolation_env["job"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)

    # Trigger failure midway through approval by adding trigger on application_events
    conn.execute("CREATE TRIGGER fail_audit_event BEFORE INSERT ON application_events BEGIN SELECT RAISE(ABORT, 'Simulated audit event failure'); END;")
    conn.commit()

    with pytest.raises(Exception) as exc:
        svc.approve_package(pkg_id, user_confirmation=True)
    assert "Simulated audit event failure" in str(exc.value)

    # 1. Verify nothing committed in package_authorizations
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM package_authorizations WHERE package_id = ?;", (pkg_id,))
    assert cur.fetchone()[0] == 0

    # 2. Package status is still SEALED, not APPROVED_FOR_SUBMISSION
    pkg_rec = svc.package_repo.get_package(pkg_id)
    assert pkg_rec.status == "SEALED"
    assert pkg_rec.approval_status is None

    # 3. Connection is not broken or in an uncommitted state
    assert not conn.in_transaction

    # Remove trigger and prove connection is fully usable for subsequent operations
    conn.execute("DROP TRIGGER fail_audit_event;")
    conn.commit()

    auth = svc.approve_package(pkg_id, user_confirmation=True)
    assert auth.approval_status == "APPROVED"
    assert not conn.in_transaction


# =============================================================================
# 6. Timeout / Lock-Busy Condition Handled Cleanly Without Corrupted State
# =============================================================================

def test_lock_busy_handled_cleanly(isolation_env):
    """Verify that if another connection holds an IMMEDIATE lock, operation cleanly raises PackageAuthorizationError."""
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    repo = isolation_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)

    # Conn1 holds RESERVED write lock
    conn1 = sqlite3.connect(str(db_path), timeout=0.05)
    conn1.execute("BEGIN IMMEDIATE;")

    # Conn2 via service attempts approve_package with short timeout
    conn2 = sqlite3.connect(str(db_path), timeout=0.05)
    conn2.row_factory = sqlite3.Row
    repo2 = CareerRepository(conn2, encryption_service=WindowsDPAPIEncryptionService())
    svc2 = ApplicationPackageService(repository=repo2)

    try:
        with pytest.raises(PackageAuthorizationError) as exc:
            svc2.approve_package(pkg_id, user_confirmation=True)
        assert "Database is currently locked by a concurrent operation" in str(exc.value)
    finally:
        conn2.close()
        conn1.rollback()
        conn1.close()

    # After conn1 releases lock, conn3 succeeds
    conn3 = sqlite3.connect(str(db_path), timeout=5.0)
    conn3.row_factory = sqlite3.Row
    repo3 = CareerRepository(conn3, encryption_service=WindowsDPAPIEncryptionService())
    svc3 = ApplicationPackageService(repository=repo3)
    try:
        auth = svc3.approve_package(pkg_id, user_confirmation=True)
        assert auth.approval_status == "APPROVED"
    finally:
        conn3.close()


# =============================================================================
# 7. Simultaneous Consumers: Exact Single Success
# =============================================================================

def test_simultaneous_consumers_exact_single_success(isolation_env):
    """Verify that two simultaneous consumers on separate connections result in exactly one successful consumption."""
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    repo = isolation_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)
    auth = svc.approve_package(pkg_id, user_confirmation=True)
    raw_token = auth.authorization_token

    results: list[PackageAuthorizationRecord] = []
    replays: list[str] = []
    locked_errors: list[str] = []

    barrier = threading.Barrier(2)

    def consumer_worker():
        w_conn = sqlite3.connect(str(db_path), timeout=5.0)
        w_conn.row_factory = sqlite3.Row
        w_repo = CareerRepository(w_conn, encryption_service=WindowsDPAPIEncryptionService())
        w_svc = ApplicationPackageService(repository=w_repo)
        try:
            barrier.wait(timeout=5.0)
            res = w_svc.consume_package_authorization(raw_token)
            results.append(res)
        except AuthorizationReplayError as e:
            replays.append(str(e))
        except PackageAuthorizationError as e:
            if "locked" in str(e).lower():
                locked_errors.append(str(e))
            else:
                replays.append(str(e))
        finally:
            w_conn.close()

    t1 = threading.Thread(target=consumer_worker)
    t2 = threading.Thread(target=consumer_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Exactly one consumer must have succeeded
    assert len(results) == 1, f"Expected exactly 1 successful consumption, got {len(results)}"
    assert (len(replays) + len(locked_errors)) == 1, "Expected second consumer to be rejected as replay or locked"

    # Verify database state
    conn = isolation_env["conn"]
    cur = conn.cursor()
    cur.execute("SELECT approval_status FROM package_authorizations WHERE id = ?;", (auth.id,))
    assert cur.fetchone()[0] == "CONSUMED"

    cur.execute(
        "SELECT COUNT(*) FROM application_events WHERE application_id = ? AND event_type = 'APPROVAL_CONSUMED';",
        (results[0].package_id,),
    )
    # Events check
    cur.execute("SELECT COUNT(*) FROM application_events WHERE event_type = 'APPROVAL_CONSUMED';")
    assert cur.fetchone()[0] == 1


# =============================================================================
# 8. Revocation and Consumption are Mutually Exclusive
# =============================================================================

def test_revocation_and_consumption_are_mutually_exclusive(isolation_env):
    """Verify that racing revocation and consumption never produce ambiguous or partial state."""
    db_path = isolation_env["db_path"]
    job = isolation_env["job"]
    repo = isolation_env["repo"]
    svc = ApplicationPackageService(repository=repo)

    pkg_id = _resolve_and_seal(svc, job.id)
    auth = svc.approve_package(pkg_id, user_confirmation=True)
    raw_token = auth.authorization_token

    outcome: dict[str, Any] = {}
    barrier = threading.Barrier(2)

    def revoker_worker():
        w_conn = sqlite3.connect(str(db_path), timeout=5.0)
        w_conn.row_factory = sqlite3.Row
        w_repo = CareerRepository(w_conn, encryption_service=WindowsDPAPIEncryptionService())
        w_svc = ApplicationPackageService(repository=w_repo)
        try:
            barrier.wait(timeout=5.0)
            res = w_svc.revoke_package_approval(pkg_id, reason="Racing revocation", user_confirmation=True)
            outcome["revocation"] = "SUCCESS"
        except Exception as exc:
            outcome["revocation"] = f"FAILED: {exc}"
        finally:
            w_conn.close()

    def consumer_worker():
        w_conn = sqlite3.connect(str(db_path), timeout=5.0)
        w_conn.row_factory = sqlite3.Row
        w_repo = CareerRepository(w_conn, encryption_service=WindowsDPAPIEncryptionService())
        w_svc = ApplicationPackageService(repository=w_repo)
        try:
            barrier.wait(timeout=5.0)
            res = w_svc.consume_package_authorization(raw_token)
            outcome["consumption"] = "SUCCESS"
        except Exception as exc:
            outcome["consumption"] = f"FAILED: {exc}"
        finally:
            w_conn.close()

    t_rev = threading.Thread(target=revoker_worker)
    t_con = threading.Thread(target=consumer_worker)
    t_rev.start()
    t_con.start()
    t_rev.join()
    t_con.join()

    # One succeeded and one failed
    rev_ok = (outcome.get("revocation") == "SUCCESS")
    con_ok = (outcome.get("consumption") == "SUCCESS")
    assert rev_ok != con_ok, f"Revocation and consumption cannot both succeed: {outcome}"

    # Database state must match the winning operation
    conn = isolation_env["conn"]
    cur = conn.cursor()
    cur.execute("SELECT approval_status FROM package_authorizations WHERE id = ?;", (auth.id,))
    final_status = cur.fetchone()[0]
    if rev_ok:
        assert final_status == "REVOKED"
    else:
        assert final_status == "CONSUMED"
