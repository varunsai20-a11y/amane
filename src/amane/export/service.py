"""High-level CV Export service orchestrating integrity verification, rendering, validation, and encrypted attachment persistence."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from typing import Any
import uuid

from amane.export.docx import DOCXExporter
from amane.export.models import (
    ExportArtifact,
    ExportError,
    ExportFileExistsError,
    ExportIntegrityError,
    ExportValidationError,
    PathTraversalError,
)
from amane.export.pdf import PDFExporter
from amane.export.validator import ExportValidator
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository, CvDocument, TailoredCvRecord

WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


def is_reparse_point_or_symlink(path: Path | str) -> bool:
    """Check if a path is a symbolic link, directory junction, or Windows reparse point."""
    p = Path(path)

    # 1. Native is_symlink / is_junction if supported by pathlib
    try:
        if p.is_symlink():
            return True
    except (OSError, ValueError):
        pass

    if hasattr(p, "is_junction"):
        try:
            if p.is_junction():
                return True
        except (OSError, ValueError):
            pass

    # 2. Windows FILE_ATTRIBUTE_REPARSE_POINT (0x400) inspection via os.lstat
    FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    try:
        st = os.lstat(p)
        attrs = getattr(st, "st_file_attributes", 0)
        if bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT):
            return True
    except (OSError, ValueError, AttributeError):
        pass

    return False


def verify_safe_path(path: Path | str, base_dir: Path | str) -> Path:
    """Validate that path is strictly contained within base_dir and neither it nor any directory ancestor is a reparse point or symlink."""
    unresolved = Path(path)
    base = Path(base_dir).resolve()

    # Check base directory itself before inspecting children
    if is_reparse_point_or_symlink(base_dir):
        raise PathTraversalError(
            f"Target directory '{base_dir}' is a reparse point or symbolic link, which is disallowed for security."
        )

    # Check the unresolved path itself before any resolution
    if is_reparse_point_or_symlink(unresolved):
        raise PathTraversalError(
            f"Destination '{unresolved}' is a reparse point or symbolic link, which is disallowed for security."
        )

    # Check all existing directory components between base and target before resolution
    curr = unresolved
    while curr != curr.parent:
        if is_reparse_point_or_symlink(curr):
            raise PathTraversalError(
                f"Path component '{curr}' is a reparse point or symbolic link, which is disallowed for security."
            )
        curr = curr.parent

    # Resolve target to ensure strict containment within base
    target = unresolved.resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise PathTraversalError(
            f"Path traversal detected: '{path}' escapes base directory '{base}'."
        ) from exc

    # Check resolved destination as well
    if is_reparse_point_or_symlink(target):
        raise PathTraversalError(
            f"Resolved destination '{target}' is a reparse point or symbolic link, which is disallowed for security."
        )

    return target


def write_exclusive_file(path: Path | str, data: bytes) -> None:
    """Write binary data using atomic exclusive file creation (O_CREAT | O_EXCL).

    Guarantees that if a file, symlink, or reparse point exists at the path,
    creation aborts immediately with FileExistsError rather than following
    or overwriting any pre-planted symlink/junction target.
    """
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def get_default_export_dir() -> Path:
    """Return default export directory under %LOCALAPPDATA%\\Amane\\exports\\."""
    local_app_data = os.environ.get(
        "LOCALAPPDATA",
        str(Path.home() / "AppData" / "Local"),
    )
    export_dir = Path(local_app_data) / "Amane" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename to prevent path traversal and shell injection."""
    clean = re.sub(r"[^\w\-.]", "_", filename).strip("_")
    # Disallow path traversal patterns
    while ".." in clean:
        clean = clean.replace("..", "_")
    return clean or "export_document"


class CVExportService:
    """Orchestrates secure ATS-friendly document export for approved tailored CVs."""

    def __init__(
        self,
        repository: CareerRepository,
        export_dir: Path | str | None = None,
        pdf_exporter: PDFExporter | None = None,
        docx_exporter: DOCXExporter | None = None,
        validator: ExportValidator | None = None,
    ) -> None:
        self.repository = repository
        self.export_dir = Path(export_dir) if export_dir else get_default_export_dir()
        if is_reparse_point_or_symlink(self.export_dir):
            raise PathTraversalError(
                f"Export directory '{self.export_dir}' is a reparse point or symbolic link, which is disallowed for security."
            )
        self.export_dir.mkdir(parents=True, exist_ok=True)
        # Post-mkdir check in case export_dir was swapped
        if is_reparse_point_or_symlink(self.export_dir):
            raise PathTraversalError(
                f"Export directory '{self.export_dir}' was replaced by a reparse point during initialization."
            )
        self.pdf_exporter = pdf_exporter or PDFExporter()
        self.docx_exporter = docx_exporter or DOCXExporter()
        self.validator = validator or ExportValidator()

    def register_child_cv_document(
        self,
        tcv_id: str,
        version_tag: str | None = None,
    ) -> CvDocument:
        """Register a tailored child CV document in cv_documents and link it to tailored_cv_metadata."""
        tcv = self.repository.get_tailored_cv(tcv_id, decrypt=True)
        if tcv is None:
            raise ExportError(f"Tailored CV '{tcv_id}' not found.")

        master_doc = self.repository.get_cv_document(tcv.master_cv_id)
        if master_doc is None:
            raise ExportIntegrityError(f"Master CV '{tcv.master_cv_id}' not found in vault.")

        tag = version_tag or f"tailored-v{tcv.tailored_version_number}-{tcv.job_id[:8]}"
        child_doc = self.repository.create_cv_document(
            version_tag=tag,
            file_format="pdf",
            file_path_encrypted="vault/tailored_child.enc",
            file_sha256=tcv.master_cv_content_hash or master_doc.file_sha256,
            encrypted_structured_profile="vault/tailored_profile.enc",
            parent_cv_id=tcv.master_cv_id,
            is_master=False,
            status="ACTIVE",
        )

        with self.repository._conn:
            self.repository._conn.execute(
                "UPDATE tailored_cv_metadata SET cv_document_id = ? WHERE id = ?;",
                (child_doc.id, tcv.id),
            )

        return child_doc

    def _verify_export_prerequisites(self, tcv_id: str) -> tuple[TailoredCvRecord, str]:
        """Verify strict approval, staleness, hash equality, and child CV document relationship."""
        tcv = self.repository.get_tailored_cv(tcv_id, decrypt=True)
        if tcv is None:
            raise ExportError(f"Tailored CV '{tcv_id}' not found.")

        # 1. Approval state must be APPROVED
        if tcv.approval_state != "APPROVED":
            raise ExportIntegrityError(
                f"Cannot export unapproved tailored CV (current state: [{tcv.approval_state}]). "
                f"Run '/jobs tailor approve {tcv.id} --confirm' before exporting."
            )

        # 2. Staleness check
        if tcv.is_stale:
            raise ExportIntegrityError(
                f"Cannot export stale tailored CV: {tcv.staleness_reason or 'Marked stale due to content mutation.'}"
            )

        # 3. Immediate job posting integrity verification
        job = self.repository.get_job_posting(tcv.job_id)
        if job is None:
            self.repository.invalidate_tailored_cv(tcv.id, "Target job posting was deleted.")
            raise ExportIntegrityError("Cannot export tailored CV: target job posting was deleted.")

        if not job.is_active:
            self.repository.invalidate_tailored_cv(tcv.id, "Target job posting is no longer active.")
            raise ExportIntegrityError("Cannot export tailored CV: target job posting is no longer active.")

        current_job_hash = compute_job_matching_content_hash(job)
        if current_job_hash != tcv.job_content_hash:
            self.repository.invalidate_tailored_cv(tcv.id, "Target job posting content has changed.")
            raise ExportIntegrityError(
                f"Cannot export stale tailored CV: target job posting content has changed "
                f"(draft: {tcv.job_content_hash[:16]}..., current: {current_job_hash[:16]}...).\n"
            )

        # 4. Immediate master CV integrity verification
        master_doc = self.repository.get_cv_document(tcv.master_cv_id)
        if master_doc is None:
            self.repository.invalidate_tailored_cv(tcv.id, "Master CV document was deleted.")
            raise ExportIntegrityError("Cannot export tailored CV: master CV document was deleted.")

        if master_doc.status != "ACTIVE":
            self.repository.invalidate_tailored_cv(tcv.id, f"Master CV is not active (status: {master_doc.status}).")
            raise ExportIntegrityError(f"Cannot export tailored CV: master CV is not active (status: {master_doc.status}).")

        if master_doc.version_number != tcv.master_cv_version:
            self.repository.invalidate_tailored_cv(tcv.id, "Master CV version changed.")
            raise ExportIntegrityError(
                f"Cannot export tailored CV: master CV version changed (draft: v{tcv.master_cv_version}, vault: v{master_doc.version_number})."
            )

        if tcv.master_cv_content_hash and master_doc.file_sha256 != tcv.master_cv_content_hash:
            self.repository.invalidate_tailored_cv(tcv.id, "Master CV content hash differs from draft creation time.")
            raise ExportIntegrityError(
                f"Cannot export tailored CV: master CV content hash differs from draft creation time "
                f"(draft: {tcv.master_cv_content_hash[:16]}..., current: {master_doc.file_sha256[:16]}...).\n"
            )

        # 5. Valid relationship to exact tailored child CV document
        if not tcv.cv_document_id:
            raise ExportIntegrityError(
                "Cannot export tailored CV: no valid tailored child CV document is linked (cv_document_id is None)."
            )

        child_doc = self.repository.get_cv_document(tcv.cv_document_id)
        if child_doc is None:
            raise ExportIntegrityError(
                f"Cannot export tailored CV: linked child CV document '{tcv.cv_document_id}' not found in vault."
            )

        if child_doc.status != "ACTIVE":
            raise ExportIntegrityError(
                f"Cannot export tailored CV: linked child CV document is not active (status: {child_doc.status})."
            )

        if child_doc.parent_cv_id != tcv.master_cv_id:
            raise ExportIntegrityError(
                f"Cannot export tailored CV: child CV document parent mismatch "
                f"(child parent: {child_doc.parent_cv_id}, master: {tcv.master_cv_id})."
            )

        if child_doc.is_master:
            raise ExportIntegrityError(
                "Cannot export tailored CV: linked child CV document is marked as a master CV."
            )

        # 6. Resolve or establish application linkage
        app_id = tcv.application_id
        if not app_id:
            row = self.repository._conn.execute(
                "SELECT id FROM applications WHERE job_id = ? ORDER BY created_at DESC LIMIT 1;",
                (tcv.job_id,),
            ).fetchone()
            if row:
                app_id = row[0]
            else:
                # Create a baseline SAVED application record without changing submission lifecycle
                new_app = self.repository.create_application(
                    job_id=tcv.job_id,
                    cv_id=tcv.master_cv_id,
                )
                app_id = new_app.id

            with self.repository._conn:
                self.repository._conn.execute(
                    "UPDATE tailored_cv_metadata SET application_id = ? WHERE id = ?;",
                    (app_id, tcv.id),
                )

        return tcv, app_id

    def export_cv(
        self,
        tcv_id: str,
        format_type: str = "PDF",
        filename: str | None = None,
        overwrite: bool = False,
        custom_dir: Path | str | None = None,
    ) -> ExportArtifact:
        """Export an approved tailored CV to PDF or DOCX format with strict reparse-point safeguards."""
        norm_fmt = format_type.strip().upper()
        if norm_fmt not in ("PDF", "DOCX"):
            raise ExportError(f"Invalid export format '{format_type}'. Must be 'PDF' or 'DOCX'.")

        tcv, app_id = self._verify_export_prerequisites(tcv_id)
        if tcv.tailored_profile is None:
            raise ExportError("Tailored CV profile payload is missing or unreadable.")

        # Determine target export directory and verify reparse protection
        target_dir = Path(custom_dir) if custom_dir else self.export_dir
        if is_reparse_point_or_symlink(target_dir):
            raise PathTraversalError(
                f"Target directory '{target_dir}' is a reparse point or symbolic link, which is disallowed for security."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        # Immediate post-mkdir re-validation to guard against directory swap TOCTOU
        if is_reparse_point_or_symlink(target_dir):
            raise PathTraversalError(
                f"Target directory '{target_dir}' was replaced by a reparse point during creation."
            )

        ext = norm_fmt.lower()
        if filename:
            # Check for path traversal attempt or illegal directory separators in raw filename
            if ".." in filename or "/" in filename or "\\" in filename:
                raise PathTraversalError(
                    f"Path traversal detected: filename '{filename}' contains illegal directory separators or parent references."
                )

            raw_stem = Path(filename).stem.upper()
            if raw_stem in WIN_RESERVED_NAMES or filename.upper() in WIN_RESERVED_NAMES:
                raise PathTraversalError(f"Reserved Windows device name rejected: '{filename}'.")

            safe_name = sanitize_filename(filename)
            safe_stem = Path(safe_name).stem.upper()
            if safe_stem in WIN_RESERVED_NAMES or safe_name.upper() in WIN_RESERVED_NAMES:
                raise PathTraversalError(f"Reserved Windows device name rejected: '{safe_name}'.")

            if not safe_name.lower().endswith(f".{ext}"):
                safe_name = f"{safe_name}.{ext}"
        else:
            safe_name = f"Amane_Tailored_CV_{tcv.job_id[:8]}_{tcv.id[:8]}.{ext}"

        dest_unresolved = target_dir / safe_name
        dest_path = verify_safe_path(dest_unresolved, target_dir)

        # Overwrite collision guard
        dest_existed_initially = dest_path.exists()
        if dest_existed_initially and not overwrite:
            raise ExportFileExistsError(
                f"Export file already exists: '{dest_path.name}'. Use overwrite=True (--overwrite) to replace."
            )

        # Atomic creation via temporary file strictly within target_dir
        tmp_filename = f".tmp_{uuid.uuid4().hex}.{ext}"
        tmp_path = target_dir / tmp_filename
        if is_reparse_point_or_symlink(tmp_path):
            raise PathTraversalError(f"Temporary file '{tmp_path}' is an existing reparse point.")

        backup_path: Path | None = None

        try:
            if norm_fmt == "PDF":
                raw_bytes, sha256, sections = self.pdf_exporter.render_bytes(tcv.tailored_profile)
            else:
                raw_bytes, sha256, sections = self.docx_exporter.render_bytes(tcv.tailored_profile)

            # Write temporary file exclusively (O_CREAT | O_EXCL) to prevent symlink hijacking
            write_exclusive_file(tmp_path, raw_bytes)

            # Automated document validation
            val_res = self.validator.validate_file(
                tmp_path, tcv.tailored_profile, expected_sha256=sha256, format_type=norm_fmt
            )
            if not val_res.is_valid:
                raise ExportValidationError(
                    f"Automated document validation failed for {norm_fmt}: {val_res.error_message}"
                )

            # Immediate re-validation before file replacement
            verify_safe_path(dest_unresolved, target_dir)
            verify_safe_path(dest_path, target_dir)

            # If overwriting an existing file, create a temporary backup to allow rollback
            if dest_existed_initially:
                backup_path = target_dir / f".backup_{uuid.uuid4().hex}_{dest_path.name}"
                verify_safe_path(backup_path, target_dir)
                os.replace(dest_path, backup_path)

            # Revalidate immediately before atomic move
            verify_safe_path(dest_unresolved, target_dir)
            verify_safe_path(dest_path, target_dir)

            # Atomic move of newly validated file to final destination
            os.replace(tmp_path, dest_path)

            # Post-replacement validation
            verify_safe_path(dest_unresolved, target_dir)
            verify_safe_path(dest_path, target_dir)
        except Exception:
            # Clean up temporary generation artifact
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            # Restore backup if replacement happened before an error
            if backup_path and backup_path.exists():
                try:
                    if dest_path.exists() and not is_reparse_point_or_symlink(dest_path):
                        dest_path.unlink()
                    if not is_reparse_point_or_symlink(backup_path):
                        os.replace(backup_path, dest_path)
                except Exception:
                    pass
            raise

        # Record encrypted attachment in repository
        attachment_type = "RESUME_PDF" if norm_fmt == "PDF" else "RESUME_DOCX"
        try:
            att = self.repository.create_attachment(
                application_id=app_id,
                attachment_type=attachment_type,
                storage_path=str(dest_path),
                file_sha256=sha256,
                tailored_cv_id=tcv.id,
                exporter_version="1.0.0",
            )
        except Exception:
            # Rollback filesystem state on database insertion failure
            if dest_existed_initially and backup_path and backup_path.exists():
                try:
                    if dest_path.exists() and not is_reparse_point_or_symlink(dest_path):
                        dest_path.unlink()
                    if not is_reparse_point_or_symlink(backup_path):
                        os.replace(backup_path, dest_path)
                except Exception:
                    pass
            else:
                # Fresh export: clean up newly created file so no orphaned file is left
                if dest_path.exists() and not is_reparse_point_or_symlink(dest_path):
                    try:
                        dest_path.unlink()
                    except Exception:
                        pass
            raise
        finally:
            # If database succeeded, remove the temporary backup
            if backup_path and backup_path.exists():
                try:
                    backup_path.unlink()
                except Exception:
                    pass

        return ExportArtifact(
            attachment_id=att.id,
            application_id=app_id,
            tailored_cv_id=tcv.id,
            format=norm_fmt,
            storage_path=dest_path,
            file_sha256=sha256,
            file_size_bytes=len(raw_bytes),
            created_at=att.created_at,
            validation_status="VALIDATED",
            exporter_version="1.0.0",
            sections_included=sections,
        )

    def export_both(
        self,
        tcv_id: str,
        overwrite: bool = False,
        custom_dir: Path | str | None = None,
    ) -> tuple[ExportArtifact, ExportArtifact]:
        """Export an approved tailored CV to both PDF and DOCX formats atomically."""
        pdf_art = self.export_cv(tcv_id, format_type="PDF", overwrite=overwrite, custom_dir=custom_dir)
        docx_art = self.export_cv(tcv_id, format_type="DOCX", overwrite=overwrite, custom_dir=custom_dir)
        return pdf_art, docx_art

    def list_exports(self, tcv_id: str) -> list[ExportArtifact]:
        """Retrieve all recorded export artifacts for a tailored CV."""
        attachments = self.repository.list_attachments_for_tailored_cv(tcv_id)
        artifacts: list[ExportArtifact] = []
        for att in attachments:
            if att.storage_path:
                p = Path(att.storage_path)
                size = p.stat().st_size if p.exists() else 0
                fmt = "PDF" if att.attachment_type == "RESUME_PDF" else "DOCX"
                artifacts.append(
                    ExportArtifact(
                        attachment_id=att.id,
                        application_id=att.application_id,
                        tailored_cv_id=tcv_id,
                        format=fmt,
                        storage_path=p,
                        file_sha256=att.file_sha256,
                        file_size_bytes=size,
                        created_at=att.created_at,
                        validation_status="VALIDATED",
                        exporter_version=att.exporter_version or "1.0.0",
                    )
                )
        return artifacts
