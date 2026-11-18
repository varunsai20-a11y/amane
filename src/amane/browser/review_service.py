"""Amane Form Review Service - Supervised form value resolution, user review, and DPAPI snapshot sealing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import uuid
from typing import Any

from amane.applications.models import ApplicationPackageManifest
from amane.browser.inspector import FormInspector
from amane.browser.mapper import FormMapper
from amane.browser.models import InspectedField, InspectedForm
from amane.browser.review import (
    FormFieldReviewItem,
    FormReviewSnapshot,
    SnapshotAttachmentRef,
    VALID_REVIEW_STATUSES,
    generate_seal_token,
    verify_seal_token,
)
from amane.vault.models import CandidateProfile


def get_utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FormReviewService:
    """Manages the supervised candidate review workflow for inspected browser forms."""

    def __init__(
        self,
        package: ApplicationPackageManifest | None = None,
        candidate_profile: CandidateProfile | None = None,
        encryption_service: Any = None,
    ) -> None:
        self.package = package
        self.candidate_profile = candidate_profile
        self.encryption_service = encryption_service

    def create_initial_review_snapshot(self, form: InspectedForm) -> FormReviewSnapshot:
        """Inspects form, generates deterministic mappings, resolves values from approved sources, and builds snapshot."""
        mapper = FormMapper(package=self.package, candidate_profile=self.candidate_profile)
        proposals = mapper.propose_mappings(form)
        props_by_id = {p.field_id: p for p in proposals}

        items: list[FormFieldReviewItem] = []
        for field in form.fields:
            prop = props_by_id.get(field.field_id)
            item = self._resolve_field_item(field, prop)
            items.append(item)

        form_struct_hash = self._compute_form_structure_hash(form)
        snapshot_id = f"snap_{uuid.uuid4().hex[:12]}"
        created_at = get_utc_now_iso()

        # Build attachment refs from approved package if available
        attachments: list[SnapshotAttachmentRef] = []
        if self.package and self.package.attachments:
            for att in self.package.attachments:
                attachments.append(
                    SnapshotAttachmentRef(
                        attachment_id=att.attachment_id,
                        attachment_type=att.attachment_type,
                        file_name=att.file_name,
                        storage_path=att.storage_path,
                        file_sha256=att.file_sha256,
                        file_size_bytes=att.file_size_bytes,
                    )
                )

        snapshot = FormReviewSnapshot(
            snapshot_id=snapshot_id,
            package_id=self.package.package_id if self.package else "pkg_unbound",
            package_version=self.package.package_version if self.package else 1,
            package_manifest_hash=self.package.manifest_hash if self.package else "",
            form_id=form.form_id,
            form_action_url=form.action_url,
            form_http_method=form.http_method,
            form_structure_hash=form_struct_hash,
            items=items,
            attachments=attachments,
            created_at_utc=created_at,
            is_fully_validated=False,
            is_sealed=False,
            sealed_at_utc=None,
            seal_token=None,
        )
        snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
        snapshot.form_values_hash = snapshot.compute_canonical_hash()
        return snapshot

    def confirm_field(self, snapshot: FormReviewSnapshot, field_id: str) -> FormReviewSnapshot:
        """User explicitly confirms a proposed mapping and resolved value."""
        if snapshot.is_sealed:
            raise ValueError(f"Cannot modify sealed snapshot '{snapshot.snapshot_id}'. It is immutable.")

        for item in snapshot.items:
            if item.field_id == field_id:
                if item.is_sensitive:
                    raise ValueError(f"Cannot confirm sensitive field '{field_id}'.")
                if (item.confidence == "AMBIGUOUS" or len(item.ambiguity_warnings) > 0) and not item.is_user_provided:
                    raise ValueError(f"Cannot confirm ambiguous field '{field_id}' without explicit value correction.")
                if item.resolved_value is None:
                    raise ValueError(f"Cannot confirm field '{field_id}' with no resolved value.")
                item.review_status = "USER_CONFIRMED"
                snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
                snapshot.form_values_hash = snapshot.compute_canonical_hash()
                return snapshot
        raise KeyError(f"Field '{field_id}' not found in review snapshot.")

    def confirm_all_fields(self, snapshot: FormReviewSnapshot) -> FormReviewSnapshot:
        """User explicitly confirms all pending AUTO_MATCHED fields in a single audited action."""
        if snapshot.is_sealed:
            raise ValueError(f"Cannot modify sealed snapshot '{snapshot.snapshot_id}'. It is immutable.")

        for item in snapshot.items:
            if item.is_sensitive:
                continue
            if item.review_status == "AUTO_MATCHED" and item.resolved_value is not None:
                item.review_status = "USER_CONFIRMED"

        snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
        snapshot.form_values_hash = snapshot.compute_canonical_hash()
        return snapshot

    def correct_field_mapping(
        self,
        snapshot: FormReviewSnapshot,
        field_id: str,
        new_package_field: str,
    ) -> FormReviewSnapshot:
        """User corrects a mapping to point to another package field."""
        if snapshot.is_sealed:
            raise ValueError(f"Cannot modify sealed snapshot '{snapshot.snapshot_id}'. It is immutable.")

        for item in snapshot.items:
            if item.field_id == field_id:
                if item.is_sensitive:
                    raise ValueError(f"Cannot map sensitive field '{field_id}'.")
                item.proposed_package_field = new_package_field
                val, prov, sha = self._lookup_package_value(new_package_field)
                item.resolved_value = val
                item.source_provenance = prov
                if sha:
                    item.attachment_sha256 = sha
                item.review_status = "NEEDS_REVIEW"
                item.confidence = "PROBABLE"
                item.ambiguity_warnings = []
                item.is_user_provided = False
                snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
                snapshot.form_values_hash = snapshot.compute_canonical_hash()
                return snapshot
        raise KeyError(f"Field '{field_id}' not found in review snapshot.")

    def set_explicit_user_value(
        self,
        snapshot: FormReviewSnapshot,
        field_id: str,
        user_value: str,
    ) -> FormReviewSnapshot:
        """User manually inputs a custom answer. Marked clearly as user-provided, not CV-derived."""
        if snapshot.is_sealed:
            raise ValueError(f"Cannot modify sealed snapshot '{snapshot.snapshot_id}'. It is immutable.")

        for item in snapshot.items:
            if item.field_id == field_id:
                if item.is_sensitive:
                    raise ValueError(f"Cannot enter values for sensitive field '{field_id}'.")
                item.resolved_value = user_value
                item.source_provenance = "user_explicit_input"
                item.review_status = "USER_CONFIRMED"
                item.is_user_provided = True
                snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
                snapshot.form_values_hash = snapshot.compute_canonical_hash()
                return snapshot
        raise KeyError(f"Field '{field_id}' not found in review snapshot.")

    def reject_field(self, snapshot: FormReviewSnapshot, field_id: str, reason: str = "") -> FormReviewSnapshot:
        """User rejects an incorrect mapping proposal."""
        if snapshot.is_sealed:
            raise ValueError(f"Cannot modify sealed snapshot '{snapshot.snapshot_id}'. It is immutable.")

        for item in snapshot.items:
            if item.field_id == field_id:
                item.review_status = "REJECTED"
                item.resolved_value = None
                item.source_provenance = None
                if reason:
                    item.ambiguity_warnings.append(f"User rejected mapping: {reason}")
                snapshot.is_fully_validated = self.validate_snapshot(snapshot)["is_valid"]
                snapshot.form_values_hash = snapshot.compute_canonical_hash()
                return snapshot
        raise KeyError(f"Field '{field_id}' not found in review snapshot.")

    def validate_snapshot(self, snapshot: FormReviewSnapshot) -> dict[str, Any]:
        """Validates that all required fields are explicitly confirmed and no fields remain unreviewed.

        Rules:
        - AUTO_MATCHED is not user approval: required fields must be USER_CONFIRMED.
        - Optional fields may remain UNMATCHED or REJECTED, but cannot remain AUTO_MATCHED or NEEDS_REVIEW.
        - Sensitive fields cannot be USER_CONFIRMED or auto-filled.
        """
        unresolved_required: list[str] = []
        unreviewed_items: list[str] = []
        sensitive_violations: list[str] = []

        for item in snapshot.items:
            if item.is_sensitive:
                if item.review_status == "USER_CONFIRMED" or item.resolved_value is not None:
                    sensitive_violations.append(f"{item.field_id} ('{item.label}')")
                continue

            if item.is_required:
                if item.review_status != "USER_CONFIRMED" or not item.resolved_value:
                    unresolved_required.append(f"{item.field_id} ('{item.label}') [{item.review_status}]")

            if item.review_status in ("AUTO_MATCHED", "NEEDS_REVIEW"):
                unreviewed_items.append(f"{item.field_id} ('{item.label}') [{item.review_status}]")

        is_valid = (
            len(unresolved_required) == 0
            and len(unreviewed_items) == 0
            and len(sensitive_violations) == 0
        )
        return {
            "is_valid": is_valid,
            "unresolved_required": unresolved_required,
            "unreviewed_items": unreviewed_items,
            "unconfirmed_count": len(unreviewed_items),
            "sensitive_violations": sensitive_violations,
        }

    def verify_snapshot_freshness(
        self,
        snapshot: FormReviewSnapshot,
        current_form: InspectedForm | None = None,
        package_service: Any = None,
    ) -> dict[str, Any]:
        """Verifies package existence, version, manifest hash, attachment content hashes, and form structure."""
        reasons: list[str] = []

        # 1. Package existence and integrity
        pkg_svc = package_service
        if pkg_svc and snapshot.package_id and snapshot.package_id != "pkg_unbound":
            try:
                pkg_record = pkg_svc.get_package(snapshot.package_id, decrypt=True)
                if pkg_record is None:
                    reasons.append(f"Application package '{snapshot.package_id}' not found in repository.")
                else:
                    if pkg_record.package_version != snapshot.package_version:
                        reasons.append(
                            f"Package version mismatch: snapshot has v{snapshot.package_version}, repository has v{pkg_record.package_version}."
                        )
                    if (
                        pkg_record.manifest
                        and snapshot.package_manifest_hash
                        and pkg_record.manifest.manifest_hash != snapshot.package_manifest_hash
                    ):
                        reasons.append(
                            f"Package content changed: manifest hash {pkg_record.manifest.manifest_hash} != {snapshot.package_manifest_hash}."
                        )
            except Exception as e:
                reasons.append(f"Failed to inspect package in repository: {e}")

        # 2. Attachments verification on disk
        for att in snapshot.attachments:
            if not att.storage_path or not os.path.exists(att.storage_path):
                reasons.append(f"Attachment file missing on disk: '{att.storage_path}' ({att.file_name}).")
                continue

            try:
                with open(att.storage_path, "rb") as f:
                    disk_sha = hashlib.sha256(f.read()).hexdigest()
                if disk_sha != att.file_sha256:
                    reasons.append(
                        f"Attachment content hash mismatch for '{att.file_name}': expected {att.file_sha256}, disk has {disk_sha}."
                    )
            except Exception as e:
                reasons.append(f"Failed to verify attachment '{att.file_name}': {e}")

        # 3. Form structure verification
        if current_form is not None:
            curr_struct_hash = self._compute_form_structure_hash(current_form)
            if curr_struct_hash != snapshot.form_structure_hash:
                reasons.append(
                    f"Target form structure changed: expected {snapshot.form_structure_hash}, current form has {curr_struct_hash}."
                )

        is_fresh = len(reasons) == 0
        return {
            "is_fresh": is_fresh,
            "reasons": reasons,
        }

    def seal_snapshot(
        self,
        snapshot: FormReviewSnapshot,
        package_service: Any = None,
        current_form: InspectedForm | None = None,
    ) -> FormReviewSnapshot:
        """Seals the review snapshot with a Windows DPAPI-protected seal, making it strictly immutable."""
        if snapshot.is_sealed:
            raise ValueError(f"Snapshot '{snapshot.snapshot_id}' is already sealed.")

        # 1. Validation check
        val_res = self.validate_snapshot(snapshot)
        if not val_res["is_valid"]:
            error_parts: list[str] = []
            if val_res["unresolved_required"]:
                error_parts.append(f"unresolved required: {val_res['unresolved_required']}")
            if val_res["unreviewed_items"]:
                error_parts.append(f"unconfirmed/pending items: {val_res['unreviewed_items']}")
            if val_res["sensitive_violations"]:
                error_parts.append(f"sensitive field violations: {val_res['sensitive_violations']}")
            raise ValueError(f"Cannot seal snapshot: validation failed: {'; '.join(error_parts)}")

        # 2. Freshness check
        freshness = self.verify_snapshot_freshness(snapshot, current_form=current_form, package_service=package_service)
        if not freshness["is_fresh"]:
            raise ValueError(f"Cannot seal snapshot: freshness check failed: {'; '.join(freshness['reasons'])}")

        # 3. Seal and sign
        snapshot.is_fully_validated = True
        snapshot.is_sealed = True
        snapshot.sealed_at_utc = get_utc_now_iso()
        snapshot.form_values_hash = snapshot.compute_canonical_hash()
        snapshot.seal_token = generate_seal_token(snapshot, self.encryption_service)
        return snapshot

    def verify_snapshot_seal(self, snapshot: FormReviewSnapshot) -> dict[str, Any]:
        """Cryptographically verifies that the sealed snapshot has not been tampered with and is authentic."""
        if not snapshot.is_sealed:
            return {"is_verified": False, "reason": "Snapshot is not marked sealed."}

        if not snapshot.seal_token:
            return {"is_verified": False, "reason": "Seal token is missing from snapshot."}

        # 1. Check canonical unkeyed hash
        if not snapshot.verify_integrity():
            return {
                "is_verified": False,
                "reason": "Canonical form_values_hash does not match recomputed hash (values were tampered).",
            }

        # 2. Check Windows DPAPI seal token
        valid_token = verify_seal_token(snapshot, self.encryption_service)
        if not valid_token:
            return {
                "is_verified": False,
                "reason": "Cryptographic DPAPI seal verification failed. Snapshot was modified or seal token was forged.",
            }

        return {"is_verified": True, "reason": "Cryptographic seal and integrity verified."}

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------
    def _resolve_field_item(self, field: InspectedField, prop: Any) -> FormFieldReviewItem:
        options_list = [{"value": opt.value, "text": opt.text} for opt in field.options] if field.options else []

        # Detect sensitive fields
        is_sensitive = (
            field.input_type == "password"
            or bool(
                re.search(
                    r"\b(password|passwd|pin|ssn|social security|credit card|cvv|bank account|routing number|secret|otp)\b",
                    f"{field.label} {field.name or ''}",
                    re.IGNORECASE,
                )
            )
            or (prop is not None and any("sensitive" in ev.lower() for ev in prop.matching_evidence))
        )

        if is_sensitive:
            return FormFieldReviewItem(
                field_id=field.field_id,
                label=field.label,
                element_tag=field.element_tag,
                input_type=field.input_type,
                dom_selector=field.dom_selector,
                is_required=field.is_required,
                proposed_package_field=None,
                resolved_value=None,
                source_provenance=None,
                source_package_id=self.package.package_id if self.package else None,
                source_package_version=self.package.package_version if self.package else None,
                review_status="UNMATCHED",
                confidence="UNMATCHED",
                matching_evidence=["Excluded sensitive security or financial credential field."],
                ambiguity_warnings=["Sensitive field detected; automated mapping strictly prohibited."],
                is_sensitive=True,
                is_user_provided=False,
                attachment_sha256=None,
                options=options_list,
                max_length=field.max_length,
                min_length=field.min_length,
                pattern=field.pattern,
                min_value=field.min_value,
                max_value=field.max_value,
            )

        if prop is None or prop.confidence == "UNMATCHED":
            return FormFieldReviewItem(
                field_id=field.field_id,
                label=field.label,
                element_tag=field.element_tag,
                input_type=field.input_type,
                dom_selector=field.dom_selector,
                is_required=field.is_required,
                proposed_package_field=None,
                resolved_value=None,
                source_provenance=None,
                source_package_id=self.package.package_id if self.package else None,
                source_package_version=self.package.package_version if self.package else None,
                review_status="UNMATCHED",
                confidence="UNMATCHED",
                matching_evidence=prop.matching_evidence if prop else ["No matching rule."],
                ambiguity_warnings=prop.ambiguity_warnings if prop else [],
                is_sensitive=False,
                is_user_provided=False,
                attachment_sha256=None,
                options=options_list,
                max_length=field.max_length,
                min_length=field.min_length,
                pattern=field.pattern,
                min_value=field.min_value,
                max_value=field.max_value,
            )

        val, prov, sha = self._lookup_package_value(prop.proposed_package_field)

        # Classification rules:
        # EXACT with high-confidence candidate info is AUTO_MATCHED, but still requires explicit user review
        # AMBIGUOUS or unconfirmed fields are NEEDS_REVIEW
        if prop.confidence == "EXACT" and val is not None and not prop.requires_user_review:
            status = "AUTO_MATCHED"
        elif prop.confidence in ("PROBABLE", "AMBIGUOUS") or val is None or prop.requires_user_review:
            status = "NEEDS_REVIEW"
        else:
            status = "NEEDS_REVIEW"

        return FormFieldReviewItem(
            field_id=field.field_id,
            label=field.label,
            element_tag=field.element_tag,
            input_type=field.input_type,
            dom_selector=field.dom_selector,
            is_required=field.is_required,
            proposed_package_field=prop.proposed_package_field,
            resolved_value=val,
            source_provenance=prov,
            source_package_id=self.package.package_id if self.package else None,
            source_package_version=self.package.package_version if self.package else None,
            review_status=status,
            confidence=prop.confidence,
            matching_evidence=prop.matching_evidence,
            ambiguity_warnings=prop.ambiguity_warnings,
            is_sensitive=False,
            is_user_provided=False,
            attachment_sha256=sha,
            options=options_list,
            max_length=field.max_length,
            min_length=field.min_length,
            pattern=field.pattern,
            min_value=field.min_value,
            max_value=field.max_value,
        )

    def _lookup_package_value(self, package_field: str | None) -> tuple[str | None, str | None, str | None]:
        # Returns: (resolved_value, source_provenance, attachment_sha256)
        if not package_field:
            return None, None, None

        # 1. Candidate Name
        if package_field == "candidate_name":
            if self.package and self.package.candidate_name:
                return self.package.candidate_name, "approved_package.candidate_name", None
            if self.candidate_profile and self.candidate_profile.name.value:
                return self.candidate_profile.name.value, "candidate_profile.name", None

        if package_field == "candidate_name.first":
            full = (
                (self.package.candidate_name if self.package else "")
                or (self.candidate_profile.name.value if self.candidate_profile else "")
            )
            if full:
                parts = full.strip().split()
                return parts[0], "approved_package.candidate_name.first", None

        if package_field == "candidate_name.last":
            full = (
                (self.package.candidate_name if self.package else "")
                or (self.candidate_profile.name.value if self.candidate_profile else "")
            )
            if full:
                parts = full.strip().split()
                return parts[-1] if len(parts) > 1 else "", "approved_package.candidate_name.last", None

        # 2. Candidate Email
        if package_field == "candidate_email":
            if self.package and self.package.candidate_email:
                return self.package.candidate_email, "approved_package.candidate_email", None
            if self.candidate_profile and self.candidate_profile.email.value:
                return self.candidate_profile.email.value, "candidate_profile.email", None

        # 3. Candidate Phone
        if package_field == "candidate_phone":
            if self.package and self.package.candidate_phone:
                return self.package.candidate_phone, "approved_package.candidate_phone", None
            if self.candidate_profile and self.candidate_profile.phone.value:
                return self.candidate_profile.phone.value, "candidate_profile.phone", None

        # 4. Attachments (CV / Cover Letter)
        if package_field == "attachments.tailored_cv_pdf":
            if self.package and self.package.attachments:
                for att in self.package.attachments:
                    if att.attachment_type == "TAILORED_CV_PDF":
                        return att.storage_path, f"approved_package.attachment[{att.file_name}]", att.file_sha256
                first = self.package.attachments[0]
                return first.storage_path, f"approved_package.attachment[{first.file_name}]", first.file_sha256

        if package_field == "attachments.cover_letter_pdf":
            if self.package and self.package.attachments:
                for att in self.package.attachments:
                    if att.attachment_type == "COVER_LETTER_PDF":
                        return att.storage_path, f"approved_package.attachment[{att.file_name}]", att.file_sha256

        # 5. Cover Letter Text
        if package_field == "cover_letter.text":
            if self.package and self.package.cover_letter:
                return self.package.cover_letter.text, "approved_package.cover_letter.text", None

        # 6. Education Fields
        if package_field == "education.institution":
            if self.candidate_profile and self.candidate_profile.education.value:
                edu_list = self.candidate_profile.education.value
                if edu_list and isinstance(edu_list, list) and len(edu_list) > 0:
                    inst = edu_list[0].get("institution") or edu_list[0].get("college")
                    if inst:
                        return str(inst), "candidate_profile.education[0].institution", None

        if package_field == "education.degree":
            if self.candidate_profile and self.candidate_profile.degree.value:
                return self.candidate_profile.degree.value, "candidate_profile.degree", None

        if package_field == "education.graduation_year":
            if self.candidate_profile and self.candidate_profile.graduation_year.value:
                return str(self.candidate_profile.graduation_year.value), "candidate_profile.graduation_year", None

        # 7. URLs
        if package_field == "candidate_urls.linkedin":
            if self.candidate_profile and self.candidate_profile.linkedin_url.value:
                return self.candidate_profile.linkedin_url.value, "candidate_profile.linkedin_url", None

        if package_field == "candidate_urls.github":
            if self.candidate_profile and self.candidate_profile.github_url.value:
                return self.candidate_profile.github_url.value, "candidate_profile.github_url", None

        if package_field == "candidate_urls.portfolio":
            if self.candidate_profile and self.candidate_profile.portfolio_url.value:
                return self.candidate_profile.portfolio_url.value, "candidate_profile.portfolio_url", None

        # 8. Q&A
        if package_field.startswith("questions."):
            qid = package_field.split(".", 1)[1]
            if self.package and self.package.questions:
                for q in self.package.questions:
                    if q.question_id == qid and q.answer_text:
                        return q.answer_text, f"approved_package.question[{qid}]", None

        return None, None, None

    def _compute_form_structure_hash(self, form: InspectedForm) -> str:
        form_dict = {
            "form_id": form.form_id,
            "action_url": form.action_url,
            "http_method": form.http_method,
            "fields": [
                {
                    "field_id": f.field_id,
                    "name": f.name,
                    "tag": f.element_tag,
                    "type": f.input_type,
                    "required": f.is_required,
                }
                for f in sorted(form.fields, key=lambda x: x.field_id)
            ],
        }
        raw_bytes = json.dumps(form_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw_bytes).hexdigest()
