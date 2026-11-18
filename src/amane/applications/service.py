"""Application Package Assembly and Review Service (Milestone 5E / 5E.1 / 5F).

Orchestrates:
1. Assembly of all approved materials (tailored CV, ATS documents, cover letter, recruiter message, Q&A).
2. Grounded claim checking and rejection of unsupported assertions.
3. Cryptographic binding into canonical, versioned manifest.
4. DPAPI encrypted persistence (zero plaintext candidate content in SQLite).
5. Comprehensive validation of files, hashes, non-staleness, and missing mandatory inputs.
6. Safe review without submission authorization.
7. Strict historical package immutability: all edits branch into new monotonic versions.
8. Immutable package sealing, employer verification policy gating, and explicit interactive user authorization.
9. Single-use submission token issuance, 7-day expiration, and replay prevention.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import sqlite3
import os
from pathlib import Path
import secrets
from typing import Any
import uuid

from amane.applications.letters import draft_cover_letter, draft_recruiter_message
from amane.applications.manifest import compute_canonical_manifest_hash
from amane.applications.models import (
    ApplicationPackageError,
    ApplicationPackageManifest,
    ApplicationPackageRecord,
    AuthorizationReplayError,
    PackageAttachmentRef,
    PackageAuthorizationError,
    PackageAuthorizationRecord,
    PackageCoverLetter,
    PackageIntegrityError,
    PackageNotFoundError,
    PackageQuestionAnswer,
    PackageRecruiterMessage,
    PackageSealRecord,
    PackageSealVerificationResult,
    PackageValidationResult,
    get_utc_now_iso,
    hash_authorization_token,
)
from amane.applications.questions import initialize_package_questions, update_question_answer
from amane.applications.repository import ApplicationPackageRepository
from amane.applications.validator import ApplicationPackageValidator
from amane.export.service import CVExportService, is_reparse_point_or_symlink
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository, JobNotFoundError



@contextmanager
def immediate_transaction(conn: sqlite3.Connection):
    """Context manager for SQLite write serialization using BEGIN IMMEDIATE.

    Acquires a RESERVED lock immediately before any read or integrity-check queries,
    preventing concurrent writer connections from modifying records between validation
    and the final commit.

    If another connection holds a write lock, catches sqlite3.OperationalError (database locked/busy)
    and raises PackageAuthorizationError with a descriptive message.

    Guarantees that all operations inside the block commit as a single atomic unit,
    or roll back completely on any failure.
    """
    already_in_tx = conn.in_transaction
    if not already_in_tx:
        try:
            conn.execute("BEGIN IMMEDIATE;")
        except sqlite3.OperationalError as exc:
            raise PackageAuthorizationError(
                f"Database is currently locked by a concurrent operation: {exc}"
            ) from exc
    try:
        yield
        if not already_in_tx and conn.in_transaction:
            conn.commit()
    except Exception:
        if not already_in_tx and conn.in_transaction:
            try:
                conn.rollback()
            except Exception:
                pass
        raise


class ApplicationPackageService:
    """Service orchestrating application package assembly, validation, review, sealing, and approval."""

    def __init__(
        self,
        repository: CareerRepository,
        package_repository: ApplicationPackageRepository | None = None,
        validator: ApplicationPackageValidator | None = None,
        export_service: CVExportService | None = None,
    ) -> None:
        self.repository = repository
        self.package_repo = package_repository or ApplicationPackageRepository(repository._conn)
        self.validator = validator or ApplicationPackageValidator(repository)
        self.export_svc = export_service or CVExportService(repository=repository)

    def get_package(
        self,
        package_id: str,
        decrypt: bool = True,
    ) -> ApplicationPackageRecord | None:
        """Retrieve an application package record by ID."""
        return self.package_repo.get_package(package_id, decrypt=decrypt)

    def create_package(
        self,
        job_id: str,
        custom_notes: str | None = None,
    ) -> ApplicationPackageRecord:
        """Assemble a single versioned application package from approved materials for a job."""
        job = self.repository.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        if not job.is_active:
            raise PackageIntegrityError(f"Cannot assemble package for inactive job '{job.title}' ({job.id}).")

        # Verify active master CV
        master_cv = self.repository.get_master_cv()
        if master_cv is None:
            raise PackageIntegrityError("Cannot assemble package: no active master CV found in CV Vault.")

        master_doc = self.repository.get_cv_document(master_cv.id)
        master_cv_hash = master_doc.file_sha256 if master_doc else ""

        # Locate approved, non-stale tailored CV for this job
        tailored_cvs = self.repository.list_tailored_cvs(job_id=job.id, decrypt=True)
        approved_tcvs = [
            t for t in tailored_cvs
            if t.approval_state == "APPROVED" and not t.is_stale
        ]
        if not approved_tcvs:
            raise PackageIntegrityError(
                f"No approved, non-stale tailored CV found for job '{job.title}' ({job.id}). "
                f"Please generate and approve a tailored CV before assembling an application package."
            )

        # Use the latest approved tailored CV
        tcv = approved_tcvs[-1]

        # Check staleness explicitly
        is_stale, stale_reason = self.repository.check_tailored_cv_staleness(tcv.id)
        if is_stale:
            raise PackageIntegrityError(
                f"Cannot assemble package: approved tailored CV '{tcv.id}' is stale ({stale_reason})."
            )

        # Verify job content hash
        curr_job_hash = compute_job_matching_content_hash(job)
        if curr_job_hash != tcv.job_content_hash:
            raise PackageIntegrityError(
                f"Cannot assemble package: target job posting has changed since tailored CV was approved "
                f"(draft hash: {tcv.job_content_hash[:16]}..., current: {curr_job_hash[:16]}...)."
            )

        # Verify master CV version and hash
        if master_cv.id != tcv.master_cv_id or master_cv.version_number != tcv.master_cv_version:
            raise PackageIntegrityError(
                f"Cannot assemble package: master CV version changed since tailored CV was approved "
                f"(approved: v{tcv.master_cv_version}, vault: v{master_cv.version_number})."
            )
        if tcv.master_cv_content_hash and master_cv_hash != tcv.master_cv_content_hash:
            raise PackageIntegrityError(
                f"Cannot assemble package: master CV content hash changed since tailored CV was approved."
            )

        employer = self.repository.get_employer(job.employer_id) if job.employer_id else None
        emp_name = employer.name if employer else "Unknown Employer"

        # Locate or link application record
        app = None
        if tcv.application_id:
            app = self.repository.get_application(tcv.application_id)
        if not app:
            cur = self.repository._conn.execute(
                "SELECT * FROM applications WHERE job_id = ? ORDER BY created_at DESC LIMIT 1;",
                (job.id,),
            )
            row = cur.fetchone()
            app = self.repository._row_to_application(row) if row else None

        if app is None:
            # Create a PREPARING application if none exists
            app = self.repository.create_application(
                job_id=job.id,
                employer_id=job.employer_id,
                notes=custom_notes or "Created for application package assembly",
            )
        else:
            if app.status == "SAVED":
                self.repository.transition_application_status(app.id, "SHORTLISTED")
                self.repository.transition_application_status(app.id, "PREPARING")
            elif app.status == "SHORTLISTED":
                self.repository.transition_application_status(app.id, "PREPARING")

        # Collect exported attachments for this tailored CV from database
        attachments: list[PackageAttachmentRef] = []
        app_attachments = (
            self.repository.list_attachments(app.id)
            if (app and hasattr(self.repository, "list_attachments"))
            else []
        )
        for att in app_attachments:
            if getattr(att, "tailored_cv_id", None) == tcv.id:
                raw_p = getattr(att, "storage_path", None)
                if raw_p:
                    p = Path(raw_p)
                    if p.is_file() and not is_reparse_point_or_symlink(p):
                        attachments.append(
                            PackageAttachmentRef(
                                attachment_id=att.id,
                                attachment_type=att.attachment_type,
                                file_name=p.name,
                                file_sha256=att.file_sha256,
                                file_size_bytes=p.stat().st_size,
                                storage_path=str(p.resolve()),
                                created_at=att.created_at,
                            )
                        )
        if not attachments and hasattr(self.repository, "list_attachments_for_tailored_cv"):
            for att in self.repository.list_attachments_for_tailored_cv(tcv.id):
                raw_p = getattr(att, "storage_path", None)
                if raw_p:
                    p = Path(raw_p)
                    if p.is_file() and not is_reparse_point_or_symlink(p):
                        attachments.append(
                            PackageAttachmentRef(
                                attachment_id=att.id,
                                attachment_type=att.attachment_type,
                                file_name=p.name,
                                file_sha256=att.file_sha256,
                                file_size_bytes=p.stat().st_size,
                                storage_path=str(p.resolve()),
                                created_at=att.created_at,
                            )
                        )

        # If no attachments in repository table, check CVExportService artifacts
        if not attachments:
            try:
                exported_arts = self.export_svc.list_exports(tcv.id)
                for art in exported_arts:
                    p = Path(art.storage_path)
                    if p.is_file() and not is_reparse_point_or_symlink(p):
                        att_type = "TAILORED_CV_PDF" if art.format == "PDF" else "TAILORED_CV_DOCX"
                        attachments.append(
                            PackageAttachmentRef(
                                attachment_id=art.attachment_id,
                                attachment_type=att_type,
                                file_name=p.name,
                                file_sha256=art.file_sha256,
                                file_size_bytes=art.file_size_bytes,
                                storage_path=str(p.resolve()),
                                created_at=art.created_at,
                            )
                        )
            except Exception:
                pass

        # Grounded drafting
        tailored_profile = tcv.tailored_profile
        cover_letter = draft_cover_letter(tailored_profile, job, emp_name)
        recruiter_message = draft_recruiter_message(tailored_profile, job, emp_name)
        questions = initialize_package_questions(tailored_profile, job, emp_name)

        # Compute monotonic version number
        prev_pkgs = self.package_repo.list_packages_for_job(job.id, decrypt=False)
        package_version = max((p.package_version for p in prev_pkgs), default=0) + 1

        package_id = f"pkg_{uuid.uuid4().hex[:12]}"
        now = get_utc_now_iso()

        manifest = ApplicationPackageManifest(
            package_id=package_id,
            job_id=job.id,
            job_title=job.title,
            employer_name=emp_name,
            job_content_hash=curr_job_hash,
            master_cv_id=master_cv.id,
            master_cv_version=master_cv.version_number,
            master_cv_content_hash=master_cv_hash,
            tailored_cv_id=tcv.id,
            tailored_version_number=tcv.tailored_version_number,
            package_version=package_version,
            status="DRAFT",
            cover_letter=cover_letter,
            recruiter_message=recruiter_message,
            questions=questions,
            attachments=attachments,
            candidate_name=(getattr(tailored_profile, "name", None) or getattr(tailored_profile, "candidate_name", "")) if tailored_profile else "",
            candidate_email=(getattr(tailored_profile, "email", None) or getattr(tailored_profile, "candidate_email", "")) if tailored_profile else "",
            candidate_phone=(getattr(tailored_profile, "phone", None) or getattr(tailored_profile, "candidate_phone", "")) if tailored_profile else "",
            created_at=now,
            updated_at=now,
        )

        # Compute canonical hash
        manifest.manifest_hash = compute_canonical_manifest_hash(manifest)

        # Validate package
        val = self.validator.validate_package(manifest, check_disk_attachments=False)
        if val.is_ready_for_review:
            manifest.status = "READY_FOR_REVIEW"
            manifest.manifest_hash = compute_canonical_manifest_hash(manifest)

        # Save package to repository
        saved_pkg = self.package_repo.save_package(
            manifest=manifest,
            application_id=app.id if app else None,
            notes=custom_notes,
        )

        # Log application event
        if app:
            try:
                with self.repository._conn:
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'PAYLOAD_DRAFTED', ?, ?, ?);
                        """,
                        (
                            app.id,
                            manifest.manifest_hash,
                            f"Assembled Application Package v{package_version} ({package_id}).",
                            now,
                        ),
                    )
            except Exception:
                pass

        return saved_pkg

    def _resolve_package(
        self,
        package_id_or_job_id: str,
        decrypt: bool = True,
    ) -> ApplicationPackageRecord:
        """Resolve a package by package_id or target job_id."""
        pkg = self.package_repo.get_package(package_id_or_job_id, decrypt=decrypt)
        if pkg is not None:
            return pkg

        # Try job_id
        pkg = self.package_repo.get_latest_package_for_job(package_id_or_job_id, decrypt=decrypt)
        if pkg is not None:
            return pkg

        raise PackageNotFoundError(f"Application package for '{package_id_or_job_id}' not found.")

    def review_package(
        self,
        package_id_or_job_id: str,
    ) -> tuple[ApplicationPackageRecord, PackageValidationResult]:
        """Perform a thorough audit review of an application package without mutating historical records."""
        pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if pkg.manifest is None:
            raise ApplicationPackageError("Failed to decrypt package manifest payload.")

        val_result = self.validator.validate_package(pkg.manifest)
        return pkg, val_result

    def edit_question(
        self,
        package_id_or_job_id: str,
        question_id: str,
        answer_text: str,
        notes: str | None = None,
    ) -> ApplicationPackageRecord:
        """Edit a question answer, branching into a new immutable monotonic package version.

        Preserves all historical packages unchanged.
        """
        base_pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if base_pkg.manifest is None:
            raise ApplicationPackageError("Failed to decrypt base package manifest payload.")

        # Deep copy manifest data
        data = base_pkg.manifest.to_dict()

        # Compute next monotonic version number
        all_pkgs = self.package_repo.list_packages_for_job(base_pkg.job_id, decrypt=False)
        next_version = max((p.package_version for p in all_pkgs), default=0) + 1
        new_package_id = f"pkg_{uuid.uuid4().hex[:12]}"
        now = get_utc_now_iso()

        data["package_id"] = new_package_id
        data["package_version"] = next_version
        data["created_at"] = now
        data["updated_at"] = now

        # Update target question
        q_found = False
        for q in data.get("questions", []):
            if q["question_id"] == question_id:
                q["answer_text"] = answer_text
                q["classification"] = "ACCEPTED" if answer_text.strip() else "NEEDS_USER_INPUT"
                q["updated_at"] = now
                if notes:
                    q["notes"] = notes
                q_found = True
                break

        if not q_found:
            raise ApplicationPackageError(f"Question '{question_id}' not found in package.")

        new_manifest = ApplicationPackageManifest.from_dict(data)

        # Check if all mandatory questions resolved
        has_unresolved = any(
            q.is_mandatory and (q.classification == "NEEDS_USER_INPUT" or not q.answer_text or not q.answer_text.strip())
            for q in new_manifest.questions
        )
        new_manifest.status = "DRAFT" if has_unresolved else "READY_FOR_REVIEW"
        new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        val = self.validator.validate_package(new_manifest, check_disk_attachments=False)
        if not val.is_valid:
            new_manifest.status = "DRAFT"
            new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        saved_pkg = self.package_repo.save_package(
            manifest=new_manifest,
            application_id=base_pkg.application_id,
            notes=notes or base_pkg.notes,
        )

        if base_pkg.application_id:
            try:
                with self.repository._conn:
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'PAYLOAD_DRAFTED', ?, ?, ?);
                        """,
                        (
                            base_pkg.application_id,
                            new_manifest.manifest_hash,
                            f"Updated answer for question '{question_id}'. Created Package v{next_version} ({new_package_id}).",
                            now,
                        ),
                    )
            except Exception:
                pass

        return saved_pkg

    def edit_cover_letter(
        self,
        package_id_or_job_id: str,
        letter_text: str,
        notes: str | None = None,
    ) -> ApplicationPackageRecord:
        """Edit the draft cover letter, branching into a new immutable monotonic package version."""
        base_pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if base_pkg.manifest is None:
            raise ApplicationPackageError("Failed to decrypt base package manifest payload.")

        data = base_pkg.manifest.to_dict()
        all_pkgs = self.package_repo.list_packages_for_job(base_pkg.job_id, decrypt=False)
        next_version = max((p.package_version for p in all_pkgs), default=0) + 1
        new_package_id = f"pkg_{uuid.uuid4().hex[:12]}"
        now = get_utc_now_iso()

        data["package_id"] = new_package_id
        data["package_version"] = next_version
        data["created_at"] = now
        data["updated_at"] = now

        words = len(letter_text.strip().split())
        data["cover_letter"] = {
            "text": letter_text.strip(),
            "word_count": words,
            "claims": base_pkg.manifest.cover_letter.claims if base_pkg.manifest.cover_letter else [],
            "created_at": now,
        }

        new_manifest = ApplicationPackageManifest.from_dict(data)

        has_unresolved = any(
            q.is_mandatory and (q.classification == "NEEDS_USER_INPUT" or not q.answer_text or not q.answer_text.strip())
            for q in new_manifest.questions
        )
        new_manifest.status = "DRAFT" if has_unresolved else "READY_FOR_REVIEW"
        new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        val = self.validator.validate_package(new_manifest, check_disk_attachments=False)
        if not val.is_valid:
            new_manifest.status = "DRAFT"
            new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        saved_pkg = self.package_repo.save_package(
            manifest=new_manifest,
            application_id=base_pkg.application_id,
            notes=notes or base_pkg.notes,
        )

        if base_pkg.application_id:
            try:
                with self.repository._conn:
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'PAYLOAD_DRAFTED', ?, ?, ?);
                        """,
                        (
                            base_pkg.application_id,
                            new_manifest.manifest_hash,
                            f"Updated cover letter. Created Package v{next_version} ({new_package_id}).",
                            now,
                        ),
                    )
            except Exception:
                pass

        return saved_pkg

    def edit_recruiter_message(
        self,
        package_id_or_job_id: str,
        message_text: str,
        notes: str | None = None,
    ) -> ApplicationPackageRecord:
        """Edit the draft recruiter message, branching into a new immutable monotonic package version."""
        base_pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if base_pkg.manifest is None:
            raise ApplicationPackageError("Failed to decrypt base package manifest payload.")

        data = base_pkg.manifest.to_dict()
        all_pkgs = self.package_repo.list_packages_for_job(base_pkg.job_id, decrypt=False)
        next_version = max((p.package_version for p in all_pkgs), default=0) + 1
        new_package_id = f"pkg_{uuid.uuid4().hex[:12]}"
        now = get_utc_now_iso()

        data["package_id"] = new_package_id
        data["package_version"] = next_version
        data["created_at"] = now
        data["updated_at"] = now

        words = len(message_text.strip().split())
        data["recruiter_message"] = {
            "text": message_text.strip(),
            "word_count": words,
            "claims": base_pkg.manifest.recruiter_message.claims if base_pkg.manifest.recruiter_message else [],
            "created_at": now,
        }

        new_manifest = ApplicationPackageManifest.from_dict(data)

        has_unresolved = any(
            q.is_mandatory and (q.classification == "NEEDS_USER_INPUT" or not q.answer_text or not q.answer_text.strip())
            for q in new_manifest.questions
        )
        new_manifest.status = "DRAFT" if has_unresolved else "READY_FOR_REVIEW"
        new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        val = self.validator.validate_package(new_manifest, check_disk_attachments=False)
        if not val.is_valid:
            new_manifest.status = "DRAFT"
            new_manifest.manifest_hash = compute_canonical_manifest_hash(new_manifest)

        saved_pkg = self.package_repo.save_package(
            manifest=new_manifest,
            application_id=base_pkg.application_id,
            notes=notes or base_pkg.notes,
        )

        if base_pkg.application_id:
            try:
                with self.repository._conn:
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'PAYLOAD_DRAFTED', ?, ?, ?);
                        """,
                        (
                            base_pkg.application_id,
                            new_manifest.manifest_hash,
                            f"Updated recruiter outreach message. Created Package v{next_version} ({new_package_id}).",
                            now,
                        ),
                    )
            except Exception:
                pass

        return saved_pkg

    def validate_package(
        self,
        package_id_or_job_id: str,
    ) -> PackageValidationResult:
        """Validate an application package and return the detailed validation report."""
        pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if pkg.manifest is None:
            raise ApplicationPackageError("Failed to decrypt package manifest payload.")
        return self.validator.validate_package(pkg.manifest)

    def list_packages(
        self,
        job_id: str | None = None,
        decrypt: bool = False,
    ) -> list[ApplicationPackageRecord]:
        """List application packages for a job or across all jobs."""
        if job_id:
            return self.package_repo.list_packages_for_job(job_id, decrypt=decrypt)
        return self.package_repo.list_all_packages(decrypt=decrypt)

    # -------------------------------------------------------------------------
    # Package Sealing & Approval (Milestone 5F)
    # -------------------------------------------------------------------------

    def seal_package(
        self,
        package_id_or_job_id: str,
    ) -> PackageSealRecord:
        """Seal an immutable application package after verifying all integrity gates pass."""
        with immediate_transaction(self.repository._conn):
            pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
            if pkg.manifest is None:
                raise ApplicationPackageError("Failed to decrypt package manifest payload.")

            # If already sealed, return existing seal
            if pkg.status in ("SEALED", "APPROVED_FOR_SUBMISSION") and pkg.seal_id:
                existing_seal = self.package_repo.get_seal(pkg.seal_id)
                if existing_seal:
                    return existing_seal

            # Run complete validation checks
            val = self.validator.validate_package(pkg.manifest, check_disk_attachments=True)
            if not val.is_sealable:
                err_details = "; ".join(val.errors) if val.errors else "Package has unresolved mandatory questions."
                raise PackageIntegrityError(f"Package cannot be sealed: {err_details}")

            seal_id = f"seal_{uuid.uuid4().hex[:12]}"
            now = get_utc_now_iso()

            snapshot = {
                "seal_id": seal_id,
                "package_id": pkg.id,
                "package_version": pkg.package_version,
                "manifest_hash": pkg.manifest.manifest_hash,
                "job_id": pkg.job_id,
                "job_content_hash": pkg.job_content_hash,
                "master_cv_id": pkg.master_cv_id,
                "master_cv_version": pkg.master_cv_version,
                "master_cv_content_hash": pkg.master_cv_content_hash,
                "tailored_cv_id": pkg.tailored_cv_metadata_id,
                "sealed_at": now,
                "manifest": pkg.manifest.to_dict(),
            }
            enc_payload = self.package_repo._encrypt_obj(snapshot)

            seal = PackageSealRecord(
                id=seal_id,
                package_id=pkg.id,
                package_version=pkg.package_version,
                sealed_manifest_hash=pkg.manifest.manifest_hash,
                job_id=pkg.job_id,
                job_content_hash=pkg.job_content_hash,
                master_cv_id=pkg.master_cv_id,
                master_cv_version=pkg.master_cv_version,
                master_cv_content_hash=pkg.master_cv_content_hash,
                tailored_cv_id=pkg.tailored_cv_metadata_id,
                schema_version=7,
                generator_version=pkg.manifest.generator_version,
                sealed_at=now,
                encrypted_seal_payload=enc_payload,
            )

            self.package_repo.save_seal(seal)
            self.package_repo.update_package_seal(
                package_id=pkg.id,
                seal_id=seal.id,
                seal_hash=seal.sealed_manifest_hash,
                sealed_at=seal.sealed_at,
                status="SEALED",
            )
            if pkg.application_id:
                try:
                    app = self.repository.get_application(pkg.application_id)
                    if app and app.status == "PREPARING":
                        self.repository._conn.execute(
                            "UPDATE applications SET status = 'AWAITING_APPROVAL', updated_at = ? WHERE id = ?;",
                            (now, pkg.application_id),
                        )
                        self.repository._conn.execute(
                            """
                            INSERT INTO application_events (
                                application_id, event_type, from_status, to_status, details, created_at
                            ) VALUES (?, 'STATUS_CHANGE', 'PREPARING', 'AWAITING_APPROVAL', 'Application package sealed.', ?);
                            """,
                            (pkg.application_id, now),
                        )
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'PAYLOAD_DRAFTED', ?, ?, ?);
                        """,
                        (
                            pkg.application_id,
                            seal.sealed_manifest_hash,
                            f"Application package v{pkg.package_version} sealed ({seal.id}).",
                            now,
                        ),
                    )
                except Exception:
                    pass

        return seal

    def approve_package(
        self,
        package_id_or_job_id: str,
        user_confirmation: bool = False,
        notes: str | None = None,
    ) -> PackageAuthorizationRecord:
        """Explicitly authorize a sealed application package for submission.

        Requires explicit user confirmation (user_confirmation=True).
        Issues a single-use authorization token with a 7-day expiration.
        Strictly does NOT submit applications or transition application to APPLIED/SUBMISSION_SUCCESS.
        """
        if not user_confirmation:
            raise PackageAuthorizationError(
                "Explicit user confirmation is required to authorize an application package. "
                "Use the --confirm flag or pass user_confirmation=True."
            )

        with immediate_transaction(self.repository._conn):
            pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
            if pkg.manifest is None:
                raise ApplicationPackageError("Failed to decrypt package manifest payload.")

            if not pkg.seal_id or pkg.status not in ("SEALED", "APPROVED_FOR_SUBMISSION"):
                raise PackageIntegrityError(
                    f"Cannot approve package '{pkg.id}': package must be sealed before approval (current status: [{pkg.status}])."
                )

            if pkg.status == "AUTHORIZATION_CONSUMED":
                raise PackageAuthorizationError(
                    "Package authorization has already been consumed. Create a new package version for a new submission."
                )

            # Run sealed package verification to ensure source hashes, staleness, employer, and attachments still pass.
            # Notice: A prior authorization being expired or revoked must not prevent granting a fresh approval.
            ver_res = self.verify_sealed_package(pkg.id)
            critical_errors = [
                e for e in ver_res.errors
                if "package authorization expired" not in e.lower()
                and "package authorization was revoked" not in e.lower()
            ]
            if critical_errors or ver_res.is_stale or not ver_res.integrity_checks.get("seal_hash_intact", True):
                err_details = "; ".join(critical_errors or [ver_res.staleness_reason or "integrity check failed"])
                raise PackageIntegrityError(f"Cannot approve package: verification failed ({err_details})")

            seal = self.package_repo.get_seal(pkg.seal_id)
            if seal is None:
                raise PackageIntegrityError("Seal record not found for package.")

            now = get_utc_now_iso()
            now_dt = datetime.fromisoformat(now.replace("Z", "+00:00"))
            expires_at = (now_dt + timedelta(days=7)).isoformat()
            token = f"tok_{secrets.token_urlsafe(32)}"
            token_hash = hash_authorization_token(token)
            auth_id = f"auth_{uuid.uuid4().hex[:12]}"

            # 1. Revoke any prior active authorization for this package to prevent duplicates
            active_auth = self.package_repo.get_active_authorization_for_package(pkg.id)
            if active_auth:
                self.package_repo.update_authorization_status(
                    active_auth.id,
                    "REVOKED",
                    revoked_at=now,
                    reason="Superceded by new approval grant",
                )

            # 2. Create the new authorization with only token hash stored
            auth = PackageAuthorizationRecord(
                id=auth_id,
                package_id=pkg.id,
                seal_id=seal.id,
                package_version=pkg.package_version,
                sealed_manifest_hash=seal.sealed_manifest_hash,
                authorization_token_hash=token_hash,
                plaintext_token=token,
                approval_status="APPROVED",
                approved_at=now,
                expires_at=expires_at,
                created_at=now,
                updated_at=now,
            )
            self.package_repo.save_authorization(auth)

            # 3. Update package approval state atomically
            cur_pkg = self.repository._conn.execute(
                """
                UPDATE application_packages
                SET approval_id = ?,
                    approval_status = 'APPROVED',
                    status = 'APPROVED_FOR_SUBMISSION',
                    updated_at = ?
                WHERE id = ?
                  AND package_version = ?
                  AND seal_id = ?
                  AND status IN ('SEALED', 'APPROVED_FOR_SUBMISSION');
                """,
                (auth.id, now, pkg.id, pkg.package_version, seal.id),
            )
            if cur_pkg.rowcount != 1:
                raise PackageIntegrityError("Failed to update package approval: package state changed concurrently.")

            # 4. Update application approval state (strictly atomic, failure triggers rollback)
            if pkg.application_id:
                cur_app = self.repository._conn.execute(
                    "UPDATE applications SET approval_status = 'APPROVED', updated_at = ? WHERE id = ?;",
                    (now, pkg.application_id),
                )
                if cur_app.rowcount != 1:
                    raise PackageIntegrityError(f"Failed to update application '{pkg.application_id}' approval status.")

                # 5. Write audit event
                self.repository._conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, payload_snapshot_hash, details, created_at
                    ) VALUES (?, 'APPROVAL_GRANTED', ?, ?, ?);
                    """,
                    (
                        pkg.application_id,
                        seal.sealed_manifest_hash,
                        f"Application package v{pkg.package_version} approved by user. Single-use auth token issued (expires {expires_at}).",
                        now,
                    ),
                )

        return auth

    def revoke_package_approval(
        self,
        package_id_or_job_id: str,
        reason: str | None = None,
        user_confirmation: bool = False,
    ) -> PackageAuthorizationRecord:
        """Revoke active user authorization for an application package."""
        if not user_confirmation:
            raise PackageAuthorizationError(
                "Explicit user confirmation is required to revoke an application package approval. "
                "Use the --confirm flag or pass user_confirmation=True."
            )

        with immediate_transaction(self.repository._conn):
            pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
            auth = self.package_repo.get_active_authorization_for_package(pkg.id)
            if auth is None:
                if pkg.approval_id:
                    past_auth = self.package_repo.get_authorization(pkg.approval_id)
                    if past_auth and past_auth.approval_status == "CONSUMED":
                        raise PackageAuthorizationError("Cannot revoke authorization: it has already been consumed.")
                raise PackageAuthorizationError(f"No active approved authorization found for package '{pkg.id}'.")

            if auth.approval_status == "CONSUMED":
                raise PackageAuthorizationError("Cannot revoke authorization: it has already been consumed.")

            now = get_utc_now_iso()
            rev_reason = reason or "User revoked submission authorization"

            success = self.package_repo.revoke_authorization_atomic(
                auth_id=auth.id,
                reason=rev_reason,
                now=now,
            )
            if not success:
                cur_auth = self.package_repo.get_authorization(auth.id)
                if cur_auth and cur_auth.approval_status == "CONSUMED":
                    raise PackageAuthorizationError("Cannot revoke authorization: it has already been consumed.")
                raise PackageAuthorizationError(f"Cannot revoke authorization in status '{cur_auth.approval_status if cur_auth else 'UNKNOWN'}'.")

            self.package_repo.update_package_status(pkg.id, "REVOKED", notes=rev_reason)
            self.package_repo.update_package_approval(pkg.id, auth.id, "REVOKED", status="REVOKED")

            if pkg.application_id:
                cur_app = self.repository._conn.execute(
                    "UPDATE applications SET approval_status = 'INVALIDATED', updated_at = ? WHERE id = ?;",
                    (now, pkg.application_id),
                )
                self.repository._conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, payload_snapshot_hash, details, created_at
                    ) VALUES (?, 'APPROVAL_INVALIDATED', ?, ?, ?);
                    """,
                    (
                        pkg.application_id,
                        auth.sealed_manifest_hash,
                        f"Application package v{pkg.package_version} approval revoked. Reason: {rev_reason}",
                        now,
                    ),
                )

            res_auth = self.package_repo.get_authorization(auth.id)

        return res_auth  # type: ignore[return-value]

    def consume_package_authorization(
        self,
        authorization_token: str,
    ) -> PackageAuthorizationRecord:
        """Consume a single-use authorization token for handoff to submission workflow.

        Enforces strict replay prevention, token confidentiality, exact 5-point binding,
        and transactionally serialized seal re-verification and state transition.
        Does NOT mark submission successful or transition application to APPLIED.

        Note on Filesystem Race (TOCTOU):
        While SQLite database checks, authorization consumption, and package state transitions
        are atomic within SQLite's transaction boundary, attachments on the local filesystem
        cannot be locked transactionally with SQLite across separate process boundaries.
        Filesystem attachments are validated before commit, and downstream submission engines
        must independently verify attachment SHA-256 digests against the immutable manifest
        immediately prior to external dispatch.
        """
        token_hash = hash_authorization_token(authorization_token)
        now = get_utc_now_iso()
        expired_auth_expires_at: str | None = None

        with immediate_transaction(self.repository._conn):
            # 1. Inspect authorization record and verify expiration / replay / revocation under RESERVED lock
            auth = self.package_repo.get_authorization_by_token_hash(token_hash)
            if auth is None:
                raise PackageNotFoundError("Authorization token not found.")

            if auth.approval_status == "CONSUMED":
                raise AuthorizationReplayError(
                    f"Authorization token has already been consumed at {auth.consumed_at}. Replay rejected."
                )

            if auth.approval_status == "REVOKED":
                raise PackageAuthorizationError(
                    f"Authorization token has been revoked at {auth.revoked_at}: {auth.revocation_reason}"
                )

            if auth.expires_at and auth.expires_at < now:
                self.package_repo.update_authorization_status(auth.id, "EXPIRED")
                expired_auth_expires_at = auth.expires_at

            if expired_auth_expires_at is None:
                # 2. Revalidate exact 5-point binding against the current package and seal records inside transaction
                pkg = self.package_repo.get_package(auth.package_id, decrypt=True)
                if pkg is None:
                    raise PackageNotFoundError("Package bound to authorization token was not found.")

                seal = self.package_repo.get_seal(auth.seal_id)
                if seal is None:
                    raise PackageIntegrityError("Seal record bound to authorization was not found.")

                if pkg.id != auth.package_id:
                    raise PackageIntegrityError(f"Authorization token is bound to package '{auth.package_id}', but resolved package is '{pkg.id}'.")

                if pkg.package_version != auth.package_version:
                    raise PackageIntegrityError(
                        f"Authorization token is bound to package v{auth.package_version}, but package is currently v{pkg.package_version}."
                    )

                if pkg.seal_id != auth.seal_id or seal.id != auth.seal_id:
                    raise PackageIntegrityError(
                        f"Authorization token is bound to seal '{auth.seal_id}', but package seal is '{pkg.seal_id}'."
                    )

                if pkg.manifest_hash != auth.sealed_manifest_hash or seal.sealed_manifest_hash != auth.sealed_manifest_hash:
                    raise PackageIntegrityError(
                        "Authorization token manifest hash mismatch with package or seal manifest hash."
                    )

                if seal.package_id != auth.package_id or seal.package_version != auth.package_version:
                    raise PackageIntegrityError(
                        "Seal record package binding mismatch with authorization record."
                    )

                # 3. Source-integrity verification (job, master CV, tailored CV, disk attachments)
                res = self.verify_sealed_package(auth.package_id)
                if not res.is_valid:
                    errs = "; ".join(res.errors)
                    raise PackageIntegrityError(f"Cannot consume authorization: package verification failed ({errs})")

                # 4. Atomic conditional update on package_authorizations with exact 5-point binding criteria
                success = self.package_repo.consume_authorization_atomic(
                    auth_id=auth.id,
                    now=now,
                    package_id=auth.package_id,
                    package_version=auth.package_version,
                    seal_id=auth.seal_id,
                    sealed_manifest_hash=auth.sealed_manifest_hash,
                )
                if not success:
                    fresh = self.package_repo.get_authorization(auth.id)
                    if fresh:
                        if fresh.approval_status == "CONSUMED":
                            raise AuthorizationReplayError(
                                f"Authorization token has already been consumed at {fresh.consumed_at}. Replay rejected."
                            )
                        if fresh.approval_status == "REVOKED":
                            raise PackageAuthorizationError(
                                f"Authorization token has been revoked at {fresh.revoked_at}: {fresh.revocation_reason}"
                            )
                        if fresh.expires_at and fresh.expires_at < now:
                            raise PackageAuthorizationError(f"Authorization token expired at {fresh.expires_at} (current: {now}).")
                        if (
                            fresh.package_id != auth.package_id
                            or fresh.package_version != auth.package_version
                            or fresh.seal_id != auth.seal_id
                            or fresh.sealed_manifest_hash != auth.sealed_manifest_hash
                        ):
                            raise PackageIntegrityError("Authorization binding mutated concurrently.")
                    raise PackageAuthorizationError("Failed to atomically consume authorization token due to concurrent state change.")

                # 5. Conditional update on application_packages
                cur_p = self.repository._conn.execute(
                    """
                    UPDATE application_packages
                    SET status = 'AUTHORIZATION_CONSUMED',
                        approval_status = 'CONSUMED',
                        updated_at = ?
                    WHERE id = ?
                      AND package_version = ?
                      AND seal_id = ?
                      AND manifest_hash = ?
                      AND status IN ('SEALED', 'APPROVED_FOR_SUBMISSION');
                    """,
                    (
                        now,
                        auth.package_id,
                        auth.package_version,
                        auth.seal_id,
                        auth.sealed_manifest_hash,
                    ),
                )
                if cur_p.rowcount != 1:
                    raise PackageIntegrityError("Failed to update application package status: package state mutated concurrently.")

                # 6. Update applications table
                if pkg.application_id:
                    cur_app = self.repository._conn.execute(
                        "UPDATE applications SET approval_status = 'CONSUMED', updated_at = ? WHERE id = ?;",
                        (now, pkg.application_id),
                    )
                    if cur_app.rowcount != 1:
                        raise PackageIntegrityError(f"Failed to update application '{pkg.application_id}' approval status.")

                    # 7. Write audit event
                    self.repository._conn.execute(
                        """
                        INSERT INTO application_events (
                            application_id, event_type, payload_snapshot_hash, details, created_at
                        ) VALUES (?, 'APPROVAL_CONSUMED', ?, ?, ?);
                        """,
                        (
                            pkg.application_id,
                            auth.sealed_manifest_hash,
                            f"Single-use authorization token consumed for package v{auth.package_version}.",
                            now,
                        ),
                    )

            res_auth = self.package_repo.get_authorization(auth.id)

        if expired_auth_expires_at is not None:
            raise PackageAuthorizationError(f"Authorization token expired at {expired_auth_expires_at} (current: {now}).")

        return res_auth  # type: ignore[return-value]

    def verify_sealed_package(
        self,
        package_id_or_job_id: str,
    ) -> PackageSealVerificationResult:
        """Perform comprehensive cryptographic, staleness, employer verification, and authorization audit."""
        pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        if pkg.manifest is None:
            return PackageSealVerificationResult(
                is_valid=False,
                is_stale=False,
                is_expired=False,
                is_revoked=False,
                is_consumed=False,
                sealed_manifest_hash="",
                current_manifest_hash=pkg.manifest_hash,
                errors=["Failed to decrypt package manifest payload."],
            )

        if not pkg.seal_id:
            return PackageSealVerificationResult(
                is_valid=False,
                is_stale=False,
                is_expired=False,
                is_revoked=False,
                is_consumed=False,
                sealed_manifest_hash="",
                current_manifest_hash=pkg.manifest.manifest_hash,
                errors=["Package has not been sealed."],
            )

        seal = self.package_repo.get_seal(pkg.seal_id)
        if seal is None:
            return PackageSealVerificationResult(
                is_valid=False,
                is_stale=False,
                is_expired=False,
                is_revoked=False,
                is_consumed=False,
                sealed_manifest_hash="",
                current_manifest_hash=pkg.manifest.manifest_hash,
                errors=["Seal record not found in repository."],
            )

        val = self.validator.validate_package(pkg.manifest, check_disk_attachments=True)
        errors = list(val.errors)
        warnings = list(val.warnings)
        integrity_checks = dict(val.integrity_checks)

        # 1. Manifest Hash Verification against Seal
        current_hash = pkg.manifest.manifest_hash
        is_seal_intact = (seal.sealed_manifest_hash == current_hash)
        integrity_checks["seal_hash_intact"] = is_seal_intact
        if not is_seal_intact:
            errors.append(
                f"Seal hash mismatch: recorded seal {seal.sealed_manifest_hash[:16]}..., current manifest {current_hash[:16]}..."
            )

        # 2. Job Staleness Check
        job = self.repository.get_job_posting(seal.job_id)
        curr_job_hash = compute_job_matching_content_hash(job) if job else ""
        job_match = (curr_job_hash == seal.job_content_hash)
        integrity_checks["job_content_current"] = job_match
        is_stale = False
        staleness_reason: str | None = None

        if not job or not job.is_active:
            is_stale = True
            staleness_reason = "Target job posting is missing or no longer active."
            errors.append(staleness_reason)
        elif not job_match:
            is_stale = True
            staleness_reason = f"Target job content changed since package was sealed (seal: {seal.job_content_hash[:16]}..., current: {curr_job_hash[:16]}...)."
            errors.append(staleness_reason)

        # 3. Master CV Staleness Check
        master_cv = self.repository.get_master_cv()
        mcv_doc = self.repository.get_cv_document(master_cv.id) if master_cv else None
        curr_mcv_hash = mcv_doc.file_sha256 if mcv_doc else ""
        mcv_match = (
            master_cv is not None
            and master_cv.version_number == seal.master_cv_version
            and curr_mcv_hash == seal.master_cv_content_hash
        )
        integrity_checks["master_cv_current"] = mcv_match
        if not master_cv:
            is_stale = True
            staleness_reason = "Active master CV not found in CV Vault."
            errors.append(staleness_reason)
        elif not mcv_match:
            is_stale = True
            staleness_reason = "Master CV version or content changed since package was sealed."
            errors.append(staleness_reason)

        # 4. Tailored CV Staleness Check
        is_tcv_stale, tcv_stale_reason = self.repository.check_tailored_cv_staleness(seal.tailored_cv_id)
        if is_tcv_stale:
            is_stale = True
            staleness_reason = f"Tailored CV is stale: {tcv_stale_reason}"
            errors.append(staleness_reason)

        # 5. Authorization Status Check (if any)
        auth = self.package_repo.get_active_authorization_for_package(pkg.id)
        if not auth and pkg.approval_id:
            auth = self.package_repo.get_authorization(pkg.approval_id)

        is_expired = False
        is_revoked = False
        is_consumed = False
        now = get_utc_now_iso()

        if auth:
            if auth.approval_status == "REVOKED":
                is_revoked = True
                errors.append(f"Package authorization was revoked: {auth.revocation_reason or 'No reason provided'}")
            elif auth.approval_status == "CONSUMED":
                is_consumed = True
                warnings.append("Package authorization has already been consumed.")
            elif auth.expires_at and auth.expires_at < now:
                is_expired = True
                errors.append(f"Package authorization expired at {auth.expires_at}.")

        is_valid = (len(errors) == 0) and is_seal_intact and (not is_stale) and (not is_expired) and (not is_revoked)

        return PackageSealVerificationResult(
            is_valid=is_valid,
            is_stale=is_stale,
            is_expired=is_expired,
            is_revoked=is_revoked,
            is_consumed=is_consumed,
            sealed_manifest_hash=seal.sealed_manifest_hash,
            current_manifest_hash=current_hash,
            approval_status=auth.approval_status if auth else None,
            expires_at=auth.expires_at if auth else None,
            staleness_reason=staleness_reason,
            errors=errors,
            warnings=warnings,
            integrity_checks=integrity_checks,
        )

    def get_package_status(
        self,
        package_id_or_job_id: str,
    ) -> dict[str, Any]:
        """Retrieve complete lifecycle, sealing, approval, and verification status for a package."""
        pkg = self._resolve_package(package_id_or_job_id, decrypt=True)
        seal = self.package_repo.get_seal(pkg.seal_id) if pkg.seal_id else None
        auth = self.package_repo.get_active_authorization_for_package(pkg.id)
        if not auth and pkg.approval_id:
            auth = self.package_repo.get_authorization(pkg.approval_id)

        ver = self.verify_sealed_package(pkg.id) if pkg.seal_id else None

        return {
            "package_id": pkg.id,
            "job_id": pkg.job_id,
            "package_version": pkg.package_version,
            "status": pkg.status,
            "manifest_hash": pkg.manifest_hash,
            "sealed": seal is not None,
            "seal_id": seal.id if seal else None,
            "seal_hash": seal.sealed_manifest_hash if seal else None,
            "sealed_at": seal.sealed_at if seal else None,
            "approved": auth is not None and auth.approval_status == "APPROVED",
            "approval_id": auth.id if auth else None,
            "approval_status": auth.approval_status if auth else None,
            "approved_at": auth.approved_at if auth else None,
            "expires_at": auth.expires_at if auth else None,
            "is_valid": ver.is_valid if ver else False,
            "is_stale": ver.is_stale if ver else False,
            "is_expired": ver.is_expired if ver else False,
            "is_revoked": ver.is_revoked if ver else False,
            "is_consumed": ver.is_consumed if ver else False,
            "errors": ver.errors if ver else [],
            "warnings": ver.warnings if ver else [],
        }
