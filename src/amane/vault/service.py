"""High-level CV Vault service orchestrating ingestion, encryption, versioning, and profile review."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
import uuid

from amane.storage.career_repository import CareerRepository, CvDocument
from amane.vault.encryption import EncryptionService, WindowsDPAPIEncryptionService
from amane.vault.extractor import extract_candidate_profile
from amane.vault.models import CandidateProfile
from amane.vault.parser import parse_document
from amane.vault.storage import VaultStorage, get_default_vault_dir


class VaultServiceError(Exception):
    """Base error for CV vault service operations."""


class CVVaultService:
    """Service providing secure CV vault ingestion, cryptographic storage, and profile management."""

    def __init__(
        self,
        repository: CareerRepository,
        vault_storage: VaultStorage | None = None,
        encryption_service: EncryptionService | None = None,
        vault_dir: Path | str | None = None,
    ) -> None:
        self.repository = repository
        self.encryption_service = encryption_service or WindowsDPAPIEncryptionService()
        self.vault_storage = vault_storage or VaultStorage(
            vault_dir=vault_dir,
            encryption_service=self.encryption_service,
        )

    def import_cv(
        self,
        file_path: Path | str,
        version_tag: str | None = None,
        is_master: bool = True,
        parent_cv_id: str | None = None,
    ) -> tuple[CvDocument, CandidateProfile]:
        """Import a candidate CV document into the vault.

        Validates format and magic bytes, extracts text and structured profile,
        encrypts original file and profile JSON via DPAPI, and stores in vault
        and SQLite repository with version linkage.
        """
        # 1. Validate & extract document text locally
        extracted_text, file_fmt, raw_bytes = parse_document(file_path)

        # 2. Compute cryptographic SHA-256 of the original file
        file_sha = hashlib.sha256(raw_bytes).hexdigest()

        # 3. Encrypt and store original file in vault
        doc_storage_uri = self.vault_storage.store_document(raw_bytes, file_sha)

        # 4. Generate CV ID and extract structured profile
        cv_id = str(uuid.uuid4())
        profile = extract_candidate_profile(extracted_text, cv_id=cv_id)

        # 5. Encrypt and store profile in vault
        prof_storage_uri = self.vault_storage.store_profile(profile.to_dict())

        # 6. Determine version number and version tag
        version_num = 1
        effective_parent_id = parent_cv_id

        current_master = self.repository.get_master_cv()
        if effective_parent_id:
            parent_doc = self.repository.get_cv_document(effective_parent_id)
            if parent_doc:
                version_num = parent_doc.version_number + 1
        elif current_master and is_master:
            version_num = current_master.version_number + 1
            effective_parent_id = current_master.id

        if not version_tag or not version_tag.strip():
            version_tag = f"v{version_num}.0"

        # 7. Record in repository (demotes previous master if is_master=True)
        cv_doc = self.repository.create_cv_document(
            cv_id=cv_id,
            version_tag=version_tag.strip(),
            version_number=version_num,
            parent_cv_id=effective_parent_id,
            is_master=is_master,
            file_format=file_fmt,
            file_path_encrypted=doc_storage_uri,
            file_sha256=file_sha,
            encrypted_structured_profile=prof_storage_uri,
            status="ACTIVE",
        )

        return cv_doc, profile

    def get_cv_document(self, cv_id: str) -> tuple[CvDocument, CandidateProfile] | None:
        """Retrieve a CV document and its decrypted candidate profile."""
        doc = self.repository.get_cv_document(cv_id)
        if doc is None:
            return None

        profile_data = self.vault_storage.load_profile(doc.encrypted_structured_profile)
        profile = CandidateProfile.from_dict(profile_data)
        return doc, profile

    def get_master_cv(self) -> tuple[CvDocument, CandidateProfile] | None:
        """Retrieve the current active master CV and its decrypted candidate profile."""
        doc = self.repository.get_master_cv()
        if doc is None:
            return None

        profile_data = self.vault_storage.load_profile(doc.encrypted_structured_profile)
        profile = CandidateProfile.from_dict(profile_data)
        return doc, profile

    def verify_cv_integrity(self, cv_id: str) -> bool:
        """Verify the integrity of a stored CV by decrypting and checking SHA-256."""
        doc = self.repository.get_cv_document(cv_id)
        if doc is None:
            return False

        try:
            # Load and verify document hash post-decryption
            self.vault_storage.load_document(doc.file_path_encrypted, doc.file_sha256)
            # Load and verify profile JSON deserialization post-decryption
            self.vault_storage.load_profile(doc.encrypted_structured_profile)
            return True
        except Exception:
            return False

    def update_profile_field(
        self,
        cv_id: str,
        field_name: str,
        new_value: Any,
        mark_verified: bool = True,
    ) -> CandidateProfile:
        """Update a specific candidate profile field with user correction provenance."""
        result = self.get_cv_document(cv_id)
        if result is None:
            raise VaultServiceError(f"CV document '{cv_id}' not found.")

        doc, profile = result
        profile.update_field(
            field_name=field_name,
            value=new_value,
            source="user_correction",
            confidence=1.0,
            user_verified=mark_verified,
        )

        # Re-encrypt and persist updated profile in vault
        self.vault_storage.update_profile(doc.encrypted_structured_profile, profile.to_dict())
        return profile

    def verify_profile_fields(
        self, cv_id: str, field_names: list[str] | None = None
    ) -> CandidateProfile:
        """Mark specified (or all non-empty) profile fields as user-verified."""
        result = self.get_cv_document(cv_id)
        if result is None:
            raise VaultServiceError(f"CV document '{cv_id}' not found.")

        doc, profile = result
        if field_names:
            for fname in field_names:
                profile.mark_verified(fname)
        else:
            profile.mark_verified()

        # Re-encrypt and persist
        self.vault_storage.update_profile(doc.encrypted_structured_profile, profile.to_dict())
        return profile

    def list_cv_versions(self) -> list[CvDocument]:
        """List all CV document records in the vault."""
        return self.repository.list_cv_versions()

    def get_vault_status(self) -> dict[str, Any]:
        """Get summary status of the vault, master CV, and encryption configuration."""
        master = self.repository.get_master_cv()
        all_versions = self.repository.list_cv_versions()

        return {
            "vault_dir": str(self.vault_storage.vault_dir),
            "encryption_type": type(self.encryption_service).__name__,
            "total_versions": len(all_versions),
            "master_cv": {
                "id": master.id,
                "version_tag": master.version_tag,
                "version_number": master.version_number,
                "file_format": master.file_format,
                "sha256_prefix": master.file_sha256[:12] + "...",
                "created_at": master.created_at,
            }
            if master
            else None,
        }
