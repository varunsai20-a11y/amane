"""Encrypted repository for versioned application packages (Milestone 5E / 5E.1 / 5F).

Enforces zero plaintext candidate content in SQLite:
All manifest payloads, drafted letters, recruiter messages, answers, and attachment storage
paths are encrypted at rest using Windows DPAPI.

Historical Package Immutability:
Once created, package manifests, payloads, and attachments are strictly immutable.
Any edit (questions, letters, messages, attachments) creates a new monotonic version.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from typing import Any
import uuid

from amane.applications.manifest import (
    compute_canonical_manifest_hash,
    serialize_canonical_manifest,
)
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    ApplicationPackageRecord,
    PackageAttachmentRef,
    PackageAuthorizationRecord,
    PackageCoverLetter,
    PackageNotFoundError,
    PackageQuestionAnswer,
    PackageRecruiterMessage,
    PackageSealRecord,
    VALID_AUTHORIZATION_STATUSES,
    hash_authorization_token,
    VALID_PACKAGE_STATUSES,
    get_utc_now_iso,
)
from amane.vault.encryption import EncryptionService, default_encryption_service


CREATE_PACKAGES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS application_packages (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES job_postings(id) ON DELETE CASCADE,
    application_id TEXT REFERENCES applications(id) ON DELETE SET NULL,
    tailored_cv_metadata_id TEXT NOT NULL REFERENCES tailored_cv_metadata(id) ON DELETE CASCADE,
    package_version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'DRAFT',
    manifest_hash TEXT NOT NULL,
    encrypted_manifest_payload BLOB NOT NULL,
    encrypted_cover_letter BLOB,
    encrypted_recruiter_message BLOB,
    encrypted_answers BLOB,
    job_content_hash TEXT NOT NULL,
    master_cv_id TEXT NOT NULL,
    master_cv_version INTEGER NOT NULL,
    master_cv_content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    notes TEXT,
    sealed_at TEXT,
    seal_id TEXT,
    seal_hash TEXT,
    approval_id TEXT,
    approval_status TEXT
);

CREATE TABLE IF NOT EXISTS package_attachments (
    id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL REFERENCES application_packages(id) ON DELETE CASCADE,
    attachment_type TEXT NOT NULL CHECK (attachment_type IN ('TAILORED_CV_PDF', 'TAILORED_CV_DOCX', 'RESUME_PDF', 'RESUME_DOCX', 'COVER_LETTER_PDF', 'COVER_LETTER', 'PORTFOLIO', 'TRANSCRIPT', 'OTHER')),
    file_sha256 TEXT NOT NULL,
    storage_path_encrypted BLOB NOT NULL,
    file_name TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS package_seals (
    id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL REFERENCES application_packages(id) ON DELETE CASCADE,
    package_version INTEGER NOT NULL,
    sealed_manifest_hash TEXT NOT NULL,
    job_id TEXT NOT NULL,
    job_content_hash TEXT NOT NULL,
    master_cv_id TEXT NOT NULL,
    master_cv_version INTEGER NOT NULL,
    master_cv_content_hash TEXT NOT NULL,
    tailored_cv_id TEXT NOT NULL,
    schema_version INTEGER NOT NULL DEFAULT 7,
    generator_version TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    encrypted_seal_payload BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS package_authorizations (
    id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL REFERENCES application_packages(id) ON DELETE CASCADE,
    seal_id TEXT NOT NULL REFERENCES package_seals(id) ON DELETE CASCADE,
    package_version INTEGER NOT NULL,
    sealed_manifest_hash TEXT NOT NULL,
    authorization_token_hash TEXT UNIQUE NOT NULL,
    approval_status TEXT NOT NULL CHECK (approval_status IN ('PENDING', 'APPROVED', 'CONSUMED', 'REVOKED', 'EXPIRED')) DEFAULT 'APPROVED',
    approved_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    revoked_at TEXT,
    revocation_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_application_packages_job ON application_packages(job_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_application_packages_job_ver ON application_packages(job_id, package_version);
CREATE INDEX IF NOT EXISTS idx_application_packages_tcv ON application_packages(tailored_cv_metadata_id);
CREATE INDEX IF NOT EXISTS idx_package_attachments_pkg ON package_attachments(package_id);
CREATE INDEX IF NOT EXISTS idx_package_seals_pkg ON package_seals(package_id);
CREATE INDEX IF NOT EXISTS idx_package_seals_job ON package_seals(job_id);
CREATE INDEX IF NOT EXISTS idx_package_authorizations_pkg ON package_authorizations(package_id);
"""


class ApplicationPackageRepository:
    """Manages secure persistence and retrieval of application packages with DPAPI encryption."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        encryption_service: EncryptionService | None = None,
    ) -> None:
        self._conn = conn
        self._enc = encryption_service or default_encryption_service()
        self.ensure_schema()

    @contextmanager
    def _write_transaction(self):
        """Context manager that commits if standalone, or participates in an active outer transaction."""
        if not self._conn.in_transaction:
            with self._conn:
                yield
        else:
            yield

    def ensure_schema(self) -> None:
        """Create package tables and indexes idempotently with backward-compatible column upgrades."""
        # Check if table already exists with restrictive CHECK constraint
        try:
            cur = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='application_packages';"
            )
            row = cur.fetchone()
            if row and row[0] and "CHECK (status IN" in row[0] and "READY_FOR_SEALING" not in row[0]:
                self._conn.execute("PRAGMA foreign_keys=OFF;")
                self._conn.execute("ALTER TABLE application_packages RENAME TO _app_pkg_old;")
                self._conn.executescript(CREATE_PACKAGES_SCHEMA_SQL)
                cur_cols = self._conn.execute("PRAGMA table_info(_app_pkg_old);")
                old_cols = [c[1] for c in cur_cols.fetchall()]
                cols_str = ", ".join(old_cols)
                self._conn.execute(f"INSERT INTO application_packages ({cols_str}) SELECT {cols_str} FROM _app_pkg_old;")
                self._conn.execute("DROP TABLE _app_pkg_old;")
                self._conn.execute("PRAGMA foreign_keys=ON;")
            else:
                self._conn.executescript(CREATE_PACKAGES_SCHEMA_SQL)
        except Exception:
            self._conn.executescript(CREATE_PACKAGES_SCHEMA_SQL)

        # Ensure new columns exist on application_packages
        try:
            cur = self._conn.execute("PRAGMA table_info(application_packages);")
            existing_cols = {r[1] for r in cur.fetchall()}
            for col_name, col_def in [
                ("sealed_at", "TEXT"),
                ("seal_id", "TEXT"),
                ("seal_hash", "TEXT"),
                ("approval_id", "TEXT"),
                ("approval_status", "TEXT"),
            ]:
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE application_packages ADD COLUMN {col_name} {col_def};")
        except Exception:
            pass

        # Ensure package_authorizations has authorization_token_hash, hashes all legacy tokens, resolves duplicate active approvals, and creates unique active index
        try:
            cur = self._conn.execute("PRAGMA table_info(package_authorizations);")
            auth_cols = {r[1] for r in cur.fetchall()}
            if "authorization_token" in auth_cols or "authorization_token_hash" in auth_cols:
                with self._conn:
                    # 1. Rename column if needed
                    if "authorization_token" in auth_cols and "authorization_token_hash" not in auth_cols:
                        self._conn.execute(
                            "ALTER TABLE package_authorizations RENAME COLUMN authorization_token TO authorization_token_hash;"
                        )

                    # 2. Hash any legacy plaintext tokens (e.g. starting with 'tok_' or length != 64)
                    cur_rows = self._conn.execute(
                        "SELECT id, authorization_token_hash FROM package_authorizations;"
                    )
                    rows_to_update: list[tuple[str, str]] = []
                    for r in cur_rows.fetchall():
                        auth_row_id, raw_val = r[0], r[1]
                        if raw_val and (len(raw_val) != 64 or raw_val.startswith("tok_")):
                            rows_to_update.append((hash_authorization_token(raw_val), auth_row_id))
                    for new_hash, auth_row_id in rows_to_update:
                        self._conn.execute(
                            "UPDATE package_authorizations SET authorization_token_hash = ? WHERE id = ?;",
                            (new_hash, auth_row_id),
                        )

                    # 3. Transparently and deterministically resolve multiple active authorizations for the same package
                    cur_dups = self._conn.execute(
                        """
                        SELECT package_id, COUNT(*) as cnt
                        FROM package_authorizations
                        WHERE approval_status = 'APPROVED'
                        GROUP BY package_id
                        HAVING cnt > 1;
                        """
                    )
                    duplicate_pkgs = cur_dups.fetchall()
                    for dup in duplicate_pkgs:
                        pkg_id = dup[0]
                        cur_list = self._conn.execute(
                            """
                            SELECT id, approved_at, created_at
                            FROM package_authorizations
                            WHERE package_id = ? AND approval_status = 'APPROVED'
                            ORDER BY approved_at DESC, created_at DESC, id DESC;
                            """,
                            (pkg_id,),
                        )
                        auth_records = cur_list.fetchall()
                        # The newest record is the winning active approval
                        winning_id = auth_records[0][0]
                        now_iso = get_utc_now_iso()
                        for older in auth_records[1:]:
                            older_id = older[0]
                            self._conn.execute(
                                """
                                UPDATE package_authorizations
                                SET approval_status = 'REVOKED',
                                    revoked_at = ?,
                                    revocation_reason = 'Revoked during migration: superseded by newer legacy approval',
                                    updated_at = ?
                                WHERE id = ?;
                                """,
                                (now_iso, now_iso, older_id),
                            )
                        # Point package's approval_id to the winning authorization
                        self._conn.execute(
                            "UPDATE application_packages SET approval_id = ? WHERE id = ?;",
                            (winning_id, pkg_id),
                        )

                    # 4. Safely create partial unique index and hash index
                    self._conn.execute(
                        "CREATE UNIQUE INDEX IF NOT EXISTS idx_active_pkg_authorization ON package_authorizations(package_id) WHERE approval_status = 'APPROVED';"
                    )
                    self._conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_package_authorizations_tok_hash ON package_authorizations(authorization_token_hash);"
                    )
        except Exception:
            pass

    def _encrypt_bytes(self, data: bytes) -> bytes:
        return self._enc.encrypt(data)

    def _decrypt_bytes(self, enc_blob: bytes) -> bytes:
        return self._enc.decrypt(enc_blob)

    def _encrypt_str(self, text: str) -> bytes:
        return self._enc.encrypt(text.encode("utf-8"))

    def _decrypt_str(self, enc_blob: bytes | None) -> str | None:
        if enc_blob is None:
            return None
        return self._enc.decrypt(enc_blob).decode("utf-8")

    def _encrypt_obj(self, obj: Any) -> bytes:
        raw_json = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        return self._enc.encrypt(raw_json.encode("utf-8"))

    def _decrypt_obj(self, enc_blob: bytes | None) -> Any:
        if enc_blob is None:
            return None
        dec_bytes = self._enc.decrypt(enc_blob)
        return json.loads(dec_bytes.decode("utf-8"))

    def save_package(
        self,
        manifest: ApplicationPackageManifest,
        application_id: str | None = None,
        notes: str | None = None,
    ) -> ApplicationPackageRecord:
        """Persist a new immutable application package record atomically with encrypted payloads.

        Historical packages are immutable. If a package with manifest.package_id already exists,
        an ApplicationPackageError is raised to prevent in-place corruption of historical versions.
        """
        now = get_utc_now_iso()
        created_at = manifest.created_at or now
        updated_at = now
        manifest.created_at = created_at
        manifest.updated_at = updated_at

        # Ensure canonical manifest hash is computed and recorded
        manifest_hash = compute_canonical_manifest_hash(manifest)
        manifest.manifest_hash = manifest_hash

        # Encrypt payloads
        manifest_dict = manifest.to_dict()
        canonical_str = serialize_canonical_manifest(manifest_dict)
        enc_manifest = self._encrypt_str(canonical_str)

        enc_cl = self._encrypt_str(manifest.cover_letter.text) if manifest.cover_letter else None
        enc_rm = self._encrypt_str(manifest.recruiter_message.text) if manifest.recruiter_message else None
        enc_answers = (
            self._encrypt_obj([q.to_dict() for q in manifest.questions])
            if manifest.questions
            else None
        )

        # Check existing row: historical packages are strictly immutable
        cur = self._conn.execute(
            "SELECT id, application_id FROM application_packages WHERE id = ?;",
            (manifest.package_id,),
        )
        existing = cur.fetchone()
        if existing:
            raise ApplicationPackageError(
                f"Package '{manifest.package_id}' already exists and is immutable. "
                f"Historical application packages cannot be modified in-place; create a new package version instead."
            )

        resolved_app_id = application_id

        with self._write_transaction():
            self._conn.execute(
                """
                INSERT INTO application_packages (
                    id, job_id, application_id, tailored_cv_metadata_id,
                    package_version, status, manifest_hash,
                    encrypted_manifest_payload, encrypted_cover_letter,
                    encrypted_recruiter_message, encrypted_answers,
                    job_content_hash, master_cv_id, master_cv_version,
                    master_cv_content_hash, created_at, updated_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    manifest.package_id,
                    manifest.job_id,
                    resolved_app_id,
                    manifest.tailored_cv_id,
                    manifest.package_version,
                    manifest.status,
                    manifest_hash,
                    enc_manifest,
                    enc_cl,
                    enc_rm,
                    enc_answers,
                    manifest.job_content_hash,
                    manifest.master_cv_id,
                    manifest.master_cv_version,
                    manifest.master_cv_content_hash,
                    created_at,
                    updated_at,
                    notes,
                ),
            )

            # Insert package attachments
            for att in manifest.attachments:
                att_enc_path = self._encrypt_str(att.storage_path)
                self._conn.execute(
                    """
                    INSERT INTO package_attachments (
                        id, package_id, attachment_type, file_sha256,
                        storage_path_encrypted, file_name, file_size_bytes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"pka_{uuid.uuid4().hex[:12]}",
                        manifest.package_id,
                        att.attachment_type,
                        att.file_sha256,
                        att_enc_path,
                        att.file_name,
                        att.file_size_bytes,
                        att.created_at or now,
                    ),
                )

        return ApplicationPackageRecord(
            id=manifest.package_id,
            job_id=manifest.job_id,
            application_id=resolved_app_id,
            tailored_cv_metadata_id=manifest.tailored_cv_id,
            package_version=manifest.package_version,
            status=manifest.status,
            manifest_hash=manifest_hash,
            encrypted_manifest_payload=enc_manifest,
            encrypted_cover_letter=enc_cl,
            encrypted_recruiter_message=enc_rm,
            encrypted_answers=enc_answers,
            job_content_hash=manifest.job_content_hash,
            master_cv_id=manifest.master_cv_id,
            master_cv_version=manifest.master_cv_version,
            master_cv_content_hash=manifest.master_cv_content_hash,
            created_at=created_at,
            updated_at=updated_at,
            notes=notes,
            manifest=manifest,
        )

    def _row_to_package(
        self,
        row: sqlite3.Row,
        decrypt: bool = True,
    ) -> ApplicationPackageRecord:
        manifest_dec: ApplicationPackageManifest | None = None
        if decrypt:
            raw_json_str = self._decrypt_str(row["encrypted_manifest_payload"])
            if raw_json_str:
                data = json.loads(raw_json_str)
                # Reconstitute manifest attachments from table only if missing in the encrypted payload
                if not data.get("attachments"):
                    att_rows = self._conn.execute(
                        "SELECT * FROM package_attachments WHERE package_id = ? ORDER BY created_at ASC;",
                        (row["id"],),
                    ).fetchall()
                    attachments: list[PackageAttachmentRef] = []
                    for a_row in att_rows:
                        path_str = self._decrypt_str(a_row["storage_path_encrypted"]) or ""
                        attachments.append(
                            PackageAttachmentRef(
                                attachment_id=a_row["id"],
                                attachment_type=a_row["attachment_type"],
                                file_name=a_row["file_name"],
                                file_sha256=a_row["file_sha256"],
                                file_size_bytes=int(a_row["file_size_bytes"]),
                                storage_path=path_str,
                                created_at=a_row["created_at"],
                            )
                        )
                    data["attachments"] = [a.to_dict() for a in attachments]
                data["manifest_hash"] = row["manifest_hash"]
                if "status" not in data:
                    data["status"] = row["status"]
                data["package_version"] = row["package_version"]
                manifest_dec = ApplicationPackageManifest.from_dict(data)

        keys = row.keys() if hasattr(row, "keys") else []
        return ApplicationPackageRecord(
            id=row["id"],
            job_id=row["job_id"],
            application_id=row["application_id"],
            tailored_cv_metadata_id=row["tailored_cv_metadata_id"],
            package_version=row["package_version"],
            status=row["status"],
            manifest_hash=row["manifest_hash"],
            encrypted_manifest_payload=row["encrypted_manifest_payload"],
            encrypted_cover_letter=row["encrypted_cover_letter"],
            encrypted_recruiter_message=row["encrypted_recruiter_message"],
            encrypted_answers=row["encrypted_answers"],
            job_content_hash=row["job_content_hash"],
            master_cv_id=row["master_cv_id"],
            master_cv_version=row["master_cv_version"],
            master_cv_content_hash=row["master_cv_content_hash"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            notes=row["notes"],
            manifest=manifest_dec,
            sealed_at=row["sealed_at"] if "sealed_at" in keys else None,
            seal_id=row["seal_id"] if "seal_id" in keys else None,
            seal_hash=row["seal_hash"] if "seal_hash" in keys else None,
            approval_id=row["approval_id"] if "approval_id" in keys else None,
            approval_status=row["approval_status"] if "approval_status" in keys else None,
        )

    def get_package(
        self,
        package_id: str,
        decrypt: bool = True,
    ) -> ApplicationPackageRecord | None:
        """Retrieve a specific application package by ID."""
        cur = self._conn.execute(
            "SELECT * FROM application_packages WHERE id = ?;",
            (package_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_package(row, decrypt=decrypt)

    def get_latest_package_for_job(
        self,
        job_id: str,
        decrypt: bool = True,
    ) -> ApplicationPackageRecord | None:
        """Retrieve the most recent package version for a specific job."""
        cur = self._conn.execute(
            """
            SELECT * FROM application_packages
            WHERE job_id = ?
            ORDER BY package_version DESC, created_at DESC
            LIMIT 1;
            """,
            (job_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_package(row, decrypt=decrypt)

    def list_packages_for_job(
        self,
        job_id: str,
        decrypt: bool = False,
    ) -> list[ApplicationPackageRecord]:
        """List all package versions for a target job ordered monotonically."""
        cur = self._conn.execute(
            """
            SELECT * FROM application_packages
            WHERE job_id = ?
            ORDER BY package_version ASC;
            """,
            (job_id,),
        )
        return [self._row_to_package(r, decrypt=decrypt) for r in cur.fetchall()]

    def list_all_packages(
        self,
        decrypt: bool = False,
    ) -> list[ApplicationPackageRecord]:
        """List all application packages across all jobs."""
        cur = self._conn.execute(
            "SELECT * FROM application_packages ORDER BY updated_at DESC;"
        )
        return [self._row_to_package(r, decrypt=decrypt) for r in cur.fetchall()]

    def update_package_status(
        self,
        package_id: str,
        status: str,
        notes: str | None = None,
    ) -> None:
        """Update package lifecycle status flag without altering immutable manifest payloads."""
        if status not in VALID_PACKAGE_STATUSES:
            raise ApplicationPackageError(f"Invalid package status '{status}'. Valid statuses: {sorted(VALID_PACKAGE_STATUSES)}")

        with self._write_transaction():
            cur = self._conn.execute(
                "UPDATE application_packages SET status = ?, notes = COALESCE(?, notes), updated_at = ? WHERE id = ?;",
                (status, notes, get_utc_now_iso(), package_id),
            )
            if cur.rowcount == 0:
                raise PackageNotFoundError(f"Package '{package_id}' not found.")

    def update_package_seal(
        self,
        package_id: str,
        seal_id: str,
        seal_hash: str,
        sealed_at: str,
        status: str = "SEALED",
    ) -> None:
        """Link a cryptographic seal record to the package."""
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE application_packages
                SET status = ?, seal_id = ?, seal_hash = ?, sealed_at = ?, updated_at = ?
                WHERE id = ?;
                """,
                (status, seal_id, seal_hash, sealed_at, get_utc_now_iso(), package_id),
            )
            if cur.rowcount == 0:
                raise PackageNotFoundError(f"Package '{package_id}' not found.")

    def update_package_approval(
        self,
        package_id: str,
        approval_id: str,
        approval_status: str,
        status: str = "APPROVED_FOR_SUBMISSION",
    ) -> None:
        """Link an explicit user authorization grant to the package."""
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE application_packages
                SET status = ?, approval_id = ?, approval_status = ?, updated_at = ?
                WHERE id = ?;
                """,
                (status, approval_id, approval_status, get_utc_now_iso(), package_id),
            )
            if cur.rowcount == 0:
                raise PackageNotFoundError(f"Package '{package_id}' not found.")

    def delete_package(self, package_id: str) -> bool:
        """Delete an application package record and cascading attachments."""
        with self._write_transaction():
            cur = self._conn.execute(
                "DELETE FROM application_packages WHERE id = ?;",
                (package_id,),
            )
            return cur.rowcount > 0

    # -------------------------------------------------------------------------
    # Package Seals (Milestone 5F)
    # -------------------------------------------------------------------------

    def save_seal(self, seal: PackageSealRecord) -> PackageSealRecord:
        """Persist a package seal record atomically with DPAPI-encrypted payload."""
        with self._write_transaction():
            self._conn.execute(
                """
                INSERT INTO package_seals (
                    id, package_id, package_version, sealed_manifest_hash,
                    job_id, job_content_hash, master_cv_id, master_cv_version,
                    master_cv_content_hash, tailored_cv_id, schema_version,
                    generator_version, sealed_at, encrypted_seal_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    seal.id,
                    seal.package_id,
                    seal.package_version,
                    seal.sealed_manifest_hash,
                    seal.job_id,
                    seal.job_content_hash,
                    seal.master_cv_id,
                    seal.master_cv_version,
                    seal.master_cv_content_hash,
                    seal.tailored_cv_id,
                    seal.schema_version,
                    seal.generator_version,
                    seal.sealed_at,
                    seal.encrypted_seal_payload,
                ),
            )
        return seal

    def _row_to_seal(self, row: sqlite3.Row) -> PackageSealRecord:
        return PackageSealRecord(
            id=row["id"],
            package_id=row["package_id"],
            package_version=int(row["package_version"]),
            sealed_manifest_hash=row["sealed_manifest_hash"],
            job_id=row["job_id"],
            job_content_hash=row["job_content_hash"],
            master_cv_id=row["master_cv_id"],
            master_cv_version=int(row["master_cv_version"]),
            master_cv_content_hash=row["master_cv_content_hash"],
            tailored_cv_id=row["tailored_cv_id"],
            schema_version=int(row["schema_version"]),
            generator_version=row["generator_version"],
            sealed_at=row["sealed_at"],
            encrypted_seal_payload=row["encrypted_seal_payload"],
        )

    def get_seal(self, seal_id: str) -> PackageSealRecord | None:
        """Retrieve a package seal record by ID."""
        cur = self._conn.execute(
            "SELECT * FROM package_seals WHERE id = ?;",
            (seal_id,),
        )
        row = cur.fetchone()
        return self._row_to_seal(row) if row else None

    def get_latest_seal_for_package(self, package_id: str) -> PackageSealRecord | None:
        """Retrieve the seal record for a package."""
        cur = self._conn.execute(
            "SELECT * FROM package_seals WHERE package_id = ? ORDER BY sealed_at DESC LIMIT 1;",
            (package_id,),
        )
        row = cur.fetchone()
        return self._row_to_seal(row) if row else None

    # -------------------------------------------------------------------------
    # Package Authorizations (Milestone 5F)
    # -------------------------------------------------------------------------

    def save_authorization(self, auth: PackageAuthorizationRecord) -> PackageAuthorizationRecord:
        """Persist a package authorization grant storing ONLY the token hash."""
        with self._write_transaction():
            self._conn.execute(
            """
            INSERT INTO package_authorizations (
                id, package_id, seal_id, package_version,
                sealed_manifest_hash, authorization_token_hash,
                approval_status, approved_at, expires_at,
                consumed_at, revoked_at, revocation_reason,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                auth.id,
                auth.package_id,
                auth.seal_id,
                auth.package_version,
                auth.sealed_manifest_hash,
                auth.authorization_token_hash,
                auth.approval_status,
                auth.approved_at,
                auth.expires_at,
                auth.consumed_at,
                auth.revoked_at,
                auth.revocation_reason,
                auth.created_at,
                auth.updated_at,
            ),
        )
        return auth

    def _row_to_authorization(self, row: sqlite3.Row) -> PackageAuthorizationRecord:
        keys = row.keys() if hasattr(row, "keys") else []
        tok_hash = row["authorization_token_hash"] if "authorization_token_hash" in keys else row["authorization_token"]
        return PackageAuthorizationRecord(
            id=row["id"],
            package_id=row["package_id"],
            seal_id=row["seal_id"],
            package_version=int(row["package_version"]),
            sealed_manifest_hash=row["sealed_manifest_hash"],
            authorization_token_hash=tok_hash,
            approval_status=row["approval_status"],
            approved_at=row["approved_at"],
            expires_at=row["expires_at"],
            consumed_at=row["consumed_at"],
            revoked_at=row["revoked_at"],
            revocation_reason=row["revocation_reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            plaintext_token=None,
        )

    def get_authorization(self, auth_id: str) -> PackageAuthorizationRecord | None:
        """Retrieve an authorization record by ID."""
        cur = self._conn.execute(
            "SELECT * FROM package_authorizations WHERE id = ?;",
            (auth_id,),
        )
        row = cur.fetchone()
        return self._row_to_authorization(row) if row else None

    def get_authorization_by_token_hash(self, token_hash: str) -> PackageAuthorizationRecord | None:
        """Retrieve an authorization record by token hash."""
        cur = self._conn.execute(
            "SELECT * FROM package_authorizations WHERE authorization_token_hash = ?;",
            (token_hash,),
        )
        row = cur.fetchone()
        return self._row_to_authorization(row) if row else None

    def get_authorization_by_token(self, token: str) -> PackageAuthorizationRecord | None:
        """Retrieve an authorization record by plaintext token (safely hashed)."""
        tok_hash = hash_authorization_token(token)
        return self.get_authorization_by_token_hash(tok_hash)

    def consume_authorization_atomic(
        self,
        auth_id: str,
        now: str,
        package_id: str | None = None,
        package_version: int | None = None,
        seal_id: str | None = None,
        sealed_manifest_hash: str | None = None,
    ) -> bool:
        """Atomically transition authorization from APPROVED to CONSUMED with exact 5-point binding checks.

        Guarantees that two concurrent consumption attempts cannot both succeed, and that
        the authorization is strictly bound to the expected package and seal.
        Returns True if this transition succeeded, False otherwise.
        """
        where_clauses = [
            "id = ?",
            "approval_status = 'APPROVED'",
            "(expires_at IS NULL OR expires_at >= ?)",
        ]
        params: list[Any] = [now, now, auth_id, now]

        if package_id is not None:
            where_clauses.append("package_id = ?")
            params.append(package_id)
        if package_version is not None:
            where_clauses.append("package_version = ?")
            params.append(package_version)
        if seal_id is not None:
            where_clauses.append("seal_id = ?")
            params.append(seal_id)
        if sealed_manifest_hash is not None:
            where_clauses.append("sealed_manifest_hash = ?")
            params.append(sealed_manifest_hash)

        sql = f"""
        UPDATE package_authorizations
        SET approval_status = 'CONSUMED',
            consumed_at = ?,
            updated_at = ?
        WHERE {' AND '.join(where_clauses)};
        """
        with self._write_transaction():
            cur = self._conn.execute(sql, tuple(params))
            return cur.rowcount == 1

    def revoke_authorization_atomic(self, auth_id: str, reason: str, now: str) -> bool:
        """Atomically transition authorization from APPROVED to REVOKED.

        Guarantees that revocation racing with consumption has a deterministic result.
        Returns True if this revocation succeeded, False if already consumed/revoked.
        """
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE package_authorizations
                SET approval_status = 'REVOKED',
                    revoked_at = ?,
                    revocation_reason = ?,
                    updated_at = ?
                WHERE id = ?
                  AND approval_status = 'APPROVED';
                """,
                (now, reason, now, auth_id),
            )
            return cur.rowcount == 1

    def get_active_authorization_for_package(self, package_id: str) -> PackageAuthorizationRecord | None:
        """Retrieve the most recent active/approved authorization for a package."""
        cur = self._conn.execute(
            """
            SELECT * FROM package_authorizations
            WHERE package_id = ? AND approval_status = 'APPROVED'
            ORDER BY created_at DESC LIMIT 1;
            """,
            (package_id,),
        )
        row = cur.fetchone()
        return self._row_to_authorization(row) if row else None

    def update_authorization_status(
        self,
        auth_id: str,
        status: str,
        consumed_at: str | None = None,
        revoked_at: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Update authorization lifecycle state."""
        if status not in VALID_AUTHORIZATION_STATUSES:
            raise ApplicationPackageError(f"Invalid authorization status '{status}'. Valid: {sorted(VALID_AUTHORIZATION_STATUSES)}")

        now = get_utc_now_iso()
        with self._write_transaction():
            self._conn.execute(
            """
            UPDATE package_authorizations
            SET approval_status = ?,
                consumed_at = COALESCE(?, consumed_at),
                revoked_at = COALESCE(?, revoked_at),
                revocation_reason = COALESCE(?, revocation_reason),
                updated_at = ?
            WHERE id = ?;
            """,
            (status, consumed_at, revoked_at, reason, now, auth_id),
        )
