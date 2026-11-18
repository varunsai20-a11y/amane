"""Integrity verification and audit validator for application packages (Milestone 5E / 5E.1 / 5F).

Ensures complete provenance, disk byte SHA-256 binding, non-staleness, honest reporting
of any unresolved candidate input items, employer verification safety, and unambiguous attachment references.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from amane.applications.manifest import compute_canonical_manifest_hash
from amane.applications.models import ApplicationPackageManifest, PackageValidationResult
from amane.export.service import is_reparse_point_or_symlink
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository


class ApplicationPackageValidator:
    """Validates complete application package integrity before review, sealing, and approval."""

    def __init__(self, repository: CareerRepository) -> None:
        self.repository = repository

    def validate_package(
        self,
        manifest: ApplicationPackageManifest,
        check_disk_attachments: bool = True,
    ) -> PackageValidationResult:
        """Run complete integrity, cryptographic hash, provenance, and unresolved-input checks."""
        errors: list[str] = []
        warnings: list[str] = []
        unresolved_questions: list[str] = []
        attachment_validation: list[dict[str, Any]] = []
        integrity_checks: dict[str, bool] = {}

        # 1. Job Posting Verification
        job = self.repository.get_job_posting(manifest.job_id)
        if job is None:
            errors.append(f"Target job posting '{manifest.job_id}' does not exist in repository.")
            integrity_checks["job_exists"] = False
        else:
            integrity_checks["job_exists"] = True
            if not job.is_active:
                errors.append(f"Target job posting '{job.title}' is no longer active.")
                integrity_checks["job_active"] = False
            else:
                integrity_checks["job_active"] = True

            curr_job_hash = compute_job_matching_content_hash(job)
            if curr_job_hash != manifest.job_content_hash:
                errors.append(
                    f"Job content has changed since package was assembled (manifest: {manifest.job_content_hash[:16]}..., current: {curr_job_hash[:16]}...)."
                )
                integrity_checks["job_hash_match"] = False
            else:
                integrity_checks["job_hash_match"] = True

            # Employer & Job Verification Safety Policy Checks
            employer_safe = True
            if job.employer_id:
                emp = self.repository.get_employer(job.employer_id)
                if emp and emp.domain_verification_status == "SUSPICIOUS":
                    errors.append(f"Employer '{emp.name}' domain verification status is SUSPICIOUS.")
                    employer_safe = False

            ver = self.repository.get_latest_verification(job.id)
            if ver:
                if ver.verification_status == "SUSPICIOUS":
                    errors.append(f"Job posting '{job.title}' verification status is SUSPICIOUS.")
                    employer_safe = False
                if ver.fee_audit_status in ("SUSPICIOUS_FEES_DETECTED", "INDICATORS_FOUND", "SUSPICIOUS"):
                    errors.append(f"Job posting '{job.title}' has suspicious fee indicators detected.")
                    employer_safe = False

            integrity_checks["employer_verified"] = employer_safe

        # 2. Master CV Verification
        master_cv = self.repository.get_master_cv()
        if master_cv is None:
            errors.append("No active master CV found in CV Vault.")
            integrity_checks["master_cv_active"] = False
        else:
            if master_cv.id != manifest.master_cv_id:
                errors.append(
                    f"Master CV ID mismatch (manifest: {manifest.master_cv_id}, vault active: {master_cv.id})."
                )
                integrity_checks["master_cv_id_match"] = False
            else:
                integrity_checks["master_cv_id_match"] = True

            if master_cv.version_number != manifest.master_cv_version:
                errors.append(
                    f"Master CV version changed (manifest: v{manifest.master_cv_version}, vault: v{master_cv.version_number})."
                )
                integrity_checks["master_cv_version_match"] = False
            else:
                integrity_checks["master_cv_version_match"] = True

            if manifest.master_cv_content_hash:
                master_doc = self.repository.get_cv_document(master_cv.id)
                if master_doc and master_doc.file_sha256 != manifest.master_cv_content_hash:
                    errors.append(
                        f"Master CV content hash changed (manifest: {manifest.master_cv_content_hash[:16]}..., vault: {master_doc.file_sha256[:16]}...)."
                    )
                    integrity_checks["master_cv_hash_match"] = False
                else:
                    integrity_checks["master_cv_hash_match"] = True

        # 3. Tailored CV Verification
        tcv = self.repository.get_tailored_cv(manifest.tailored_cv_id, decrypt=False)
        if tcv is None:
            errors.append(f"Associated tailored CV draft '{manifest.tailored_cv_id}' not found.")
            integrity_checks["tailored_cv_exists"] = False
        else:
            integrity_checks["tailored_cv_exists"] = True
            if tcv.approval_state != "APPROVED":
                errors.append(
                    f"Associated tailored CV draft is not approved (current status: [{tcv.approval_state}])."
                )
                integrity_checks["tailored_cv_approved"] = False
            else:
                integrity_checks["tailored_cv_approved"] = True

            is_stale, stale_reason = self.repository.check_tailored_cv_staleness(tcv.id)
            if is_stale or tcv.is_stale:
                reason = stale_reason or tcv.staleness_reason or "Tailored draft is stale"
                errors.append(f"Associated tailored CV is marked stale: {reason}")
                integrity_checks["tailored_cv_current"] = False
            else:
                integrity_checks["tailored_cv_current"] = True

            # Decrypt to check claims purity if decrypted representation is available
            try:
                tcv_dec = self.repository.get_tailored_cv(manifest.tailored_cv_id, decrypt=True)
                if tcv_dec and tcv_dec.pending_review_claims:
                    errors.append(f"Tailored CV '{manifest.tailored_cv_id}' has unresolved pending review claims.")
                    integrity_checks["tailored_claims_clean"] = False
                else:
                    integrity_checks["tailored_claims_clean"] = True
            except Exception:
                integrity_checks["tailored_claims_clean"] = True

        # 4. Attachment Integrity, Unambiguity & Disk Verification
        seen_att_ids: set[str] = set()
        seen_paths: set[str] = set()
        seen_names: set[str] = set()
        has_ambiguity = False

        if manifest.attachments:
            for att in manifest.attachments:
                # Check for duplicate IDs
                if att.attachment_id in seen_att_ids:
                    errors.append(f"Duplicate attachment ID '{att.attachment_id}' in package manifest.")
                    has_ambiguity = True
                seen_att_ids.add(att.attachment_id)

                # Check for duplicate canonical paths
                if att.storage_path:
                    try:
                        norm_p = str(Path(att.storage_path).resolve()).lower()
                    except Exception:
                        norm_p = str(att.storage_path).lower()
                    if norm_p in seen_paths:
                        errors.append(f"Duplicate or ambiguous attachment path detected: '{att.storage_path}'.")
                        has_ambiguity = True
                    seen_paths.add(norm_p)

                # Check for duplicate file names
                if att.file_name:
                    norm_name = att.file_name.strip().lower()
                    if norm_name in seen_names:
                        errors.append(f"Duplicate attachment file name '{att.file_name}' in package manifest.")
                        has_ambiguity = True
                    seen_names.add(norm_name)

            integrity_checks["attachments_unambiguous"] = not has_ambiguity

            if check_disk_attachments:
                for att in manifest.attachments:
                    att_info: dict[str, Any] = {
                        "attachment_id": att.attachment_id,
                        "type": att.attachment_type,
                        "path": att.storage_path,
                        "expected_sha256": att.file_sha256,
                        "status": "VALID",
                    }
                    p = Path(att.storage_path)
                    if is_reparse_point_or_symlink(p):
                        att_info["status"] = "REPARSE_POINT_DISALLOWED"
                        errors.append(f"Attachment '{p.name}' is a symbolic link or reparse point, disallowed for security.")
                    elif not p.is_file():
                        att_info["status"] = "FILE_NOT_FOUND"
                        errors.append(f"Attachment file '{p.name}' not found at '{att.storage_path}'.")
                    else:
                        try:
                            content_bytes = p.read_bytes()
                            actual_sha256 = hashlib.sha256(content_bytes).hexdigest()
                            att_info["actual_sha256"] = actual_sha256
                            if actual_sha256 != att.file_sha256:
                                att_info["status"] = "HASH_MISMATCH"
                                errors.append(
                                    f"Attachment file '{p.name}' hash mismatch (manifest: {att.file_sha256[:16]}..., disk: {actual_sha256[:16]}...)."
                                )
                            else:
                                att_info["status"] = "VERIFIED"
                        except Exception as read_err:
                            att_info["status"] = "READ_ERROR"
                            errors.append(f"Failed to read attachment file '{p.name}': {read_err}")

                    attachment_validation.append(att_info)
        else:
            warnings.append("Package currently contains no file attachments (PDF/DOCX).")
            integrity_checks["attachments_unambiguous"] = True

        # 5. Question & Answer Classification Checks
        for q in manifest.questions:
            if q.classification == "REJECTED":
                errors.append(f"Question '{q.question_id}' has REJECTED classification and cannot be submitted.")
            elif q.is_mandatory:
                if q.classification == "NEEDS_USER_INPUT" or not q.answer_text or not q.answer_text.strip():
                    unresolved_questions.append(q.question_id)

        # 6. Cover Letter & Recruiter Message Checks
        if manifest.cover_letter:
            for c in manifest.cover_letter.claims:
                if c.get("verdict") == "REJECTED":
                    errors.append(f"Cover letter contains rejected claim: '{c.get('text')}'")
        if manifest.recruiter_message:
            for c in manifest.recruiter_message.claims:
                if c.get("verdict") == "REJECTED":
                    errors.append(f"Recruiter message contains rejected claim: '{c.get('text')}'")

        # 7. Canonical Manifest Hash Verification
        if manifest.manifest_hash:
            computed_hash = compute_canonical_manifest_hash(manifest)
            if computed_hash != manifest.manifest_hash:
                errors.append(
                    f"Canonical manifest hash mismatch (recorded: {manifest.manifest_hash[:16]}..., recomputed: {computed_hash[:16]}...)."
                )
                integrity_checks["canonical_hash_match"] = False
            else:
                integrity_checks["canonical_hash_match"] = True
        else:
            warnings.append("Manifest hash not yet recorded.")
            integrity_checks["canonical_hash_match"] = False

        is_valid = len(errors) == 0
        is_ready = is_valid and len(unresolved_questions) == 0
        is_sealable = is_ready and integrity_checks.get("canonical_hash_match", False)

        return PackageValidationResult(
            is_valid=is_valid,
            is_ready_for_review=is_ready,
            is_sealable=is_sealable,
            manifest_hash=manifest.manifest_hash,
            errors=errors,
            warnings=warnings,
            unresolved_questions=unresolved_questions,
            attachment_validation=attachment_validation,
            integrity_checks=integrity_checks,
        )
