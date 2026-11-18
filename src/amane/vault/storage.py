"""Vault storage manager for encrypted documents and profiles on local disk.

Stores all artifacts encrypted under %LOCALAPPDATA%\\Amane\\vault\\.
Restricts filesystem permissions to current Windows user and SYSTEM.
Never writes plaintext data to temporary or persistent files.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import uuid

from amane.vault.encryption import EncryptionService, WindowsDPAPIEncryptionService


class VaultStorageError(Exception):
    """Base exception for vault storage failures."""


class VaultIntegrityError(VaultStorageError):
    """Raised when decrypted payload fails cryptographic hash verification."""


def get_default_vault_dir() -> Path:
    """Return the default vault directory path on local disk.

    Uses %LOCALAPPDATA%\\Amane\\vault if LOCALAPPDATA is set and non-empty.
    Otherwise falls back safely to ~/.amane/vault.
    """
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "vault"
    return Path.home() / ".amane" / "vault"


def apply_windows_vault_permissions(vault_path: Path) -> bool:
    """Restrict vault directory permissions to current Windows user and SYSTEM using icacls.

    Returns True if successfully applied, False if skipped (e.g. non-Windows) or failed.
    """
    if sys.platform != "win32":
        return False

    username = os.environ.get("USERNAME")
    if not username:
        return False

    try:
        # /inheritance:r removes inherited permissions
        # /grant:r gives full access only to current user and SYSTEM
        cmd = [
            "icacls",
            str(vault_path),
            "/inheritance:r",
            "/grant:r",
            f"{username}:(OI)(CI)F",
            "SYSTEM:(OI)(CI)F",
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


class VaultStorage:
    """Manages reading and writing encrypted artifacts in the local vault."""

    def __init__(
        self,
        vault_dir: Path | str | None = None,
        encryption_service: EncryptionService | None = None,
        enforce_permissions: bool = True,
    ) -> None:
        self.vault_dir = Path(vault_dir).resolve() if vault_dir else get_default_vault_dir()
        self.encryption_service = encryption_service or WindowsDPAPIEncryptionService()

        # Initialize directory and permissions
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        if enforce_permissions:
            apply_windows_vault_permissions(self.vault_dir)

    def store_document(self, raw_bytes: bytes, file_sha256: str) -> str:
        """Encrypt and store an original document in the vault.

        Returns:
            str: Relative vault URI / internal storage identifier (e.g. 'vault://doc_...enc')
        """
        if not raw_bytes:
            raise VaultStorageError("Cannot store empty document.")

        # Verify hash before storing
        computed_sha = hashlib.sha256(raw_bytes).hexdigest()
        if computed_sha.lower() != file_sha256.lower():
            raise VaultIntegrityError("Document sha256 does not match bytes being stored.")

        # Encrypt bytes using DPAPI
        encrypted_bytes = self.encryption_service.encrypt(raw_bytes)

        # Generate content-addressed, non-PII filename
        file_id = f"doc_{file_sha256[:16]}_{uuid.uuid4().hex[:8]}.enc"
        target_path = self.vault_dir / file_id
        target_path.write_bytes(encrypted_bytes)

        return f"vault://{file_id}"

    def load_document(self, storage_uri: str, expected_sha256: str) -> bytes:
        """Read and decrypt an original document from the vault, verifying hash integrity.

        Returns:
            bytes: Decrypted original document bytes directly in memory.
        """
        filename = storage_uri.removeprefix("vault://")
        target_path = self.vault_dir / filename
        if not target_path.exists():
            raise FileNotFoundError(f"Vault document not found: {filename}")

        encrypted_bytes = target_path.read_bytes()
        decrypted_bytes = self.encryption_service.decrypt(encrypted_bytes)

        # Cryptographic integrity check post-decryption
        actual_sha = hashlib.sha256(decrypted_bytes).hexdigest()
        if actual_sha.lower() != expected_sha256.lower():
            raise VaultIntegrityError(
                f"Decrypted document integrity check failed. Expected: {expected_sha256}, Actual: {actual_sha}."
            )

        return decrypted_bytes

    def store_profile(self, profile_data: dict[str, Any]) -> str:
        """Encrypt and store a structured candidate profile in the vault.

        Returns:
            str: Relative vault URI / internal storage identifier (e.g. 'vault://prof_...enc')
        """
        raw_json_bytes = json.dumps(profile_data, sort_keys=True).encode("utf-8")
        encrypted_bytes = self.encryption_service.encrypt(raw_json_bytes)

        file_id = f"prof_{uuid.uuid4().hex}.enc"
        target_path = self.vault_dir / file_id
        target_path.write_bytes(encrypted_bytes)

        return f"vault://{file_id}"

    def load_profile(self, storage_uri: str) -> dict[str, Any]:
        """Read and decrypt a structured candidate profile from the vault into memory."""
        filename = storage_uri.removeprefix("vault://")
        target_path = self.vault_dir / filename
        if not target_path.exists():
            raise FileNotFoundError(f"Vault profile not found: {filename}")

        encrypted_bytes = target_path.read_bytes()
        decrypted_bytes = self.encryption_service.decrypt(encrypted_bytes)

        try:
            return json.loads(decrypted_bytes.decode("utf-8"))
        except Exception as exc:
            raise VaultStorageError(f"Failed to deserialize decrypted profile JSON: {exc}") from exc

    def update_profile(self, storage_uri: str, profile_data: dict[str, Any]) -> None:
        """Overwrite an existing encrypted profile file with updated data."""
        filename = storage_uri.removeprefix("vault://")
        target_path = self.vault_dir / filename
        if not target_path.exists():
            raise FileNotFoundError(f"Vault profile not found: {filename}")

        raw_json_bytes = json.dumps(profile_data, sort_keys=True).encode("utf-8")
        encrypted_bytes = self.encryption_service.encrypt(raw_json_bytes)
        target_path.write_bytes(encrypted_bytes)
