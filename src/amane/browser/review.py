"""Amane Form Review Subsystem - Supervised Form Mapping Preview & CLI Approval.

Deterministic resolution of candidate package values, provenance tracking,
confidence scoring, and immutable DPAPI-sealed FormReviewSnapshot generation.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any

from amane.browser.models import InspectedField, InspectedForm

VALID_REVIEW_STATUSES = frozenset(
    {"AUTO_MATCHED", "NEEDS_REVIEW", "USER_CONFIRMED", "UNMATCHED", "REJECTED"}
)


def _get_default_encryption_service() -> Any:
    try:
        from amane.vault.encryption import WindowsDPAPIEncryptionService
        return WindowsDPAPIEncryptionService()
    except Exception:
        return None


@dataclass
class SnapshotAttachmentRef:
    """Cryptographic identity and content hash for an attachment bound to the form review."""

    attachment_id: str
    attachment_type: str
    file_name: str
    storage_path: str
    file_sha256: str
    file_size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SnapshotAttachmentRef:
        return cls(**data)


@dataclass
class FormFieldReviewItem:
    """Represents a single form field's resolved candidate value, review status, and provenance."""

    field_id: str
    label: str
    element_tag: str
    input_type: str
    dom_selector: str
    is_required: bool
    proposed_package_field: str | None
    resolved_value: str | None
    source_provenance: str | None  # e.g., 'candidate_profile.email', 'approved_package.candidate_name', 'user_explicit_input'
    source_package_id: str | None
    source_package_version: int | None
    review_status: str = "NEEDS_REVIEW"  # 'AUTO_MATCHED', 'NEEDS_REVIEW', 'USER_CONFIRMED', 'UNMATCHED', 'REJECTED'
    confidence: str = "PROBABLE"  # 'EXACT', 'PROBABLE', 'AMBIGUOUS', 'UNMATCHED'
    matching_evidence: list[str] = field(default_factory=list)
    ambiguity_warnings: list[str] = field(default_factory=list)
    is_sensitive: bool = False
    is_user_provided: bool = False
    attachment_sha256: str | None = None
    options: list[dict[str, str]] = field(default_factory=list)
    max_length: int | None = None
    min_length: int | None = None
    pattern: str | None = None
    min_value: str | None = None
    max_value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FormFieldReviewItem:
        if "min_value" not in data or "max_value" not in data:
            raise ValueError(
                f"Incompatible review snapshot schema for field '{data.get('field_id', 'unknown')}': "
                "missing mandatory 'min_value' or 'max_value' constraint fields. "
                "Legacy snapshots must be migrated via migrate_legacy_snapshot() or re-inspected."
            )
        return cls(**data)


def migrate_legacy_snapshot(data: dict[str, Any]) -> dict[str, Any]:
    """Explicitly migrates legacy review snapshots to schema v2 with min/max constraints.

    Safety Invariant:
    Because legacy snapshots lacked min/max constraints and were sealed under an older
    canonical hash, the migrated snapshot is intentionally marked unsealed (is_sealed=False,
    seal_token=None) to require re-review and re-sealing before execution.
    """
    clean = dict(data)
    items = []
    for it in clean.get("items", []):
        it_copy = dict(it)
        if "min_value" not in it_copy:
            it_copy["min_value"] = None
        if "max_value" not in it_copy:
            it_copy["max_value"] = None
        items.append(it_copy)
    clean["items"] = items
    clean["is_sealed"] = False
    clean["seal_token"] = None
    clean["sealed_at_utc"] = None
    return clean


@dataclass
class FormReviewSnapshot:
    """Canonical, immutable snapshot of reviewed form fields and resolved values.

    Guarantees:
    - Canonical deterministic JSON serialization (keys sorted, compact separators).
    - SHA-256 form_values_hash over canonical serialization.
    - Sensitive values excluded from hash or masked.
    - Windows DPAPI-protected seal token binding snapshot to package, attachments, and user confirmation.
    - Any modification invalidates previous hash and fails cryptographic verification.
    - Strict immutability once sealed.
    """

    snapshot_id: str
    package_id: str
    package_version: int
    form_id: str
    form_action_url: str
    form_http_method: str
    form_structure_hash: str
    package_manifest_hash: str = ""
    items: list[FormFieldReviewItem] = field(default_factory=list)
    attachments: list[SnapshotAttachmentRef] = field(default_factory=list)
    created_at_utc: str = ""
    is_fully_validated: bool = False
    form_values_hash: str = ""
    is_sealed: bool = False
    sealed_at_utc: str | None = None
    seal_token: str | None = None
    seal_algorithm: str = "WINDOWS_DPAPI_SHA256"

    def to_canonical_dict(self) -> dict[str, Any]:
        """Produces a deterministic, normalized dictionary for canonical hashing."""
        return {
            "snapshot_id": self.snapshot_id,
            "package_id": self.package_id,
            "package_version": self.package_version,
            "package_manifest_hash": self.package_manifest_hash,
            "form_id": self.form_id,
            "form_action_url": self.form_action_url,
            "form_http_method": self.form_http_method,
            "form_structure_hash": self.form_structure_hash,
            "created_at_utc": self.created_at_utc,
            "is_fully_validated": self.is_fully_validated,
            "items": [
                {
                    "field_id": item.field_id,
                    "label": item.label,
                    "element_tag": item.element_tag,
                    "input_type": item.input_type,
                    "dom_selector": item.dom_selector,
                    "is_required": item.is_required,
                    "proposed_package_field": item.proposed_package_field,
                    "resolved_value": item.resolved_value if not item.is_sensitive else "[EXCLUDED]",
                    "source_provenance": item.source_provenance,
                    "source_package_id": item.source_package_id,
                    "source_package_version": item.source_package_version,
                    "review_status": item.review_status,
                    "confidence": item.confidence,
                    "is_user_provided": item.is_user_provided,
                    "is_sensitive": item.is_sensitive,
                    "attachment_sha256": item.attachment_sha256,
                    "options": sorted(item.options, key=lambda x: str(x.get("value", ""))),
                    "max_length": item.max_length,
                    "min_length": item.min_length,
                    "pattern": item.pattern,
                    "min_value": item.min_value,
                    "max_value": item.max_value,
                }
                for item in sorted(self.items, key=lambda x: x.field_id)
            ],
            "attachments": [
                {
                    "attachment_id": att.attachment_id,
                    "attachment_type": att.attachment_type,
                    "file_name": att.file_name,
                    "storage_path": att.storage_path,
                    "file_sha256": att.file_sha256,
                }
                for att in sorted(self.attachments, key=lambda x: x.attachment_id)
            ],
        }

    def compute_canonical_hash(self) -> str:
        """Calculates deterministic SHA-256 hash over canonical JSON encoding."""
        canonical_json = json.dumps(
            self.to_canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical_json).hexdigest()

    def verify_integrity(self) -> bool:
        """Verifies that the current canonical hash matches the recorded form_values_hash."""
        return bool(self.form_values_hash) and self.form_values_hash == self.compute_canonical_hash()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["items"] = [item.to_dict() for item in self.items]
        d["attachments"] = [att.to_dict() for att in self.attachments]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FormReviewSnapshot:
        data_copy = dict(data)
        items_data = data_copy.pop("items", [])
        items = [FormFieldReviewItem.from_dict(it) for it in items_data]
        attachments_data = data_copy.pop("attachments", [])
        attachments = [SnapshotAttachmentRef.from_dict(at) for at in attachments_data]
        return cls(items=items, attachments=attachments, **data_copy)


def generate_seal_token(snapshot: FormReviewSnapshot, encryption_service: Any = None) -> str:
    """Generates a Windows DPAPI-encrypted seal payload binding the entire review state."""
    enc_svc = encryption_service or _get_default_encryption_service()
    if enc_svc is None:
        raise RuntimeError("No encryption service available to generate DPAPI seal token.")

    seal_payload = {
        "seal_version": 1,
        "seal_type": "AMANE_SUPERVISED_FORM_REVIEW_SEAL",
        "snapshot_id": snapshot.snapshot_id,
        "form_values_hash": snapshot.compute_canonical_hash(),
        "form_structure_hash": snapshot.form_structure_hash,
        "package_id": snapshot.package_id,
        "package_version": snapshot.package_version,
        "package_manifest_hash": snapshot.package_manifest_hash,
        "sealed_at_utc": snapshot.sealed_at_utc or "",
        "total_fields": len(snapshot.items),
        "user_confirmed_fields": [it.field_id for it in snapshot.items if it.review_status == "USER_CONFIRMED"],
        "attachment_hashes": {att.file_name: att.file_sha256 for att in snapshot.attachments},
    }
    raw_bytes = json.dumps(seal_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ciphertext = enc_svc.encrypt(raw_bytes, optional_entropy=b"AmaneFormReviewSeal_Entropy_v1")
    return base64.b64encode(ciphertext).decode("ascii")


def verify_seal_token(snapshot: FormReviewSnapshot, encryption_service: Any = None) -> bool:
    """Decrypts seal_token via Windows DPAPI and verifies exact match against the canonical hash and bound identifiers."""
    if not snapshot.is_sealed or not snapshot.seal_token:
        return False

    enc_svc = encryption_service or _get_default_encryption_service()
    if enc_svc is None:
        return False

    try:
        ciphertext = base64.b64decode(snapshot.seal_token.encode("ascii"))
        raw_bytes = enc_svc.decrypt(ciphertext, optional_entropy=b"AmaneFormReviewSeal_Entropy_v1")
        payload = json.loads(raw_bytes.decode("utf-8"))

        if payload.get("seal_type") != "AMANE_SUPERVISED_FORM_REVIEW_SEAL":
            return False
        if payload.get("snapshot_id") != snapshot.snapshot_id:
            return False
        if payload.get("form_values_hash") != snapshot.compute_canonical_hash():
            return False
        if payload.get("form_values_hash") != snapshot.form_values_hash:
            return False
        if payload.get("package_id") != snapshot.package_id:
            return False
        if payload.get("package_version") != snapshot.package_version:
            return False
        if payload.get("package_manifest_hash") != snapshot.package_manifest_hash:
            return False
        if payload.get("form_structure_hash") != snapshot.form_structure_hash:
            return False
        return True
    except Exception:
        return False
