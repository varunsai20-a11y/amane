"""Amane secure CV Vault package."""

from amane.vault.encryption import (
    DecryptionError,
    EncryptionError,
    EncryptionService,
    EncryptionUnavailableError,
    MockEncryptionService,
    WindowsDPAPIEncryptionService,
)
from amane.vault.extractor import extract_candidate_profile
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from amane.vault.parser import (
    DocumentLimitExceededError,
    DocumentValidationError,
    EncryptedDocumentError,
    MalformedDocumentError,
    UnsupportedFormatError,
    parse_document,
    validate_document_file,
    validate_docx_archive,
)
from amane.vault.service import CVVaultService, VaultServiceError
from amane.vault.storage import VaultIntegrityError, VaultStorage, VaultStorageError, get_default_vault_dir

__all__ = [
    "CandidateProfile",
    "CVVaultService",
    "DecryptionError",
    "DocumentLimitExceededError",
    "DocumentValidationError",
    "EncryptedDocumentError",
    "EncryptionError",
    "EncryptionService",
    "EncryptionUnavailableError",
    "FieldProvenance",
    "MalformedDocumentError",
    "MockEncryptionService",
    "ProfileField",
    "UnsupportedFormatError",
    "VaultIntegrityError",
    "VaultServiceError",
    "VaultStorage",
    "VaultStorageError",
    "WindowsDPAPIEncryptionService",
    "extract_candidate_profile",
    "get_default_vault_dir",
    "parse_document",
    "validate_document_file",
    "validate_docx_archive",
]
