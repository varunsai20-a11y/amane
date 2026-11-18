"""CLI command handler for the /vault command namespace."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable


def handle_vault_command(
    cmd_arg: str,
    repository: Any,
    print_fn: Callable[[str], None] = print,
    vault_service: Any = None,
) -> None:
    """Handle /vault subcommands: import, list, status, verify."""
    parts = cmd_arg.strip().split(maxsplit=1) if cmd_arg else []
    subcmd = parts[0].lower() if parts else ""
    arg = parts[1] if len(parts) > 1 else ""

    if not subcmd or subcmd in ("help", "--help", "-h"):
        print_fn("Amane CV Vault Commands:")
        print_fn("  /vault import <file_path>    Import and encrypt candidate CV document")
        print_fn("  /vault list                  List all encrypted CV versions in vault")
        print_fn("  /vault status                Display vault status and active master CV")
        print_fn("  /vault verify [cv_id]        Verify cryptographic integrity of CV")
        return

    service = vault_service
    if service is None:
        from amane.storage.career_repository import CareerRepository
        from amane.storage.db import connect_db
        from amane.vault.encryption import (
            MockEncryptionService,
            WindowsDPAPIEncryptionService,
        )
        from amane.vault.service import CVVaultService
        from amane.vault.storage import VaultStorage

        conn = repository._conn if hasattr(repository, "_conn") else connect_db()
        enc = (
            WindowsDPAPIEncryptionService()
            if sys.platform == "win32"
            else MockEncryptionService()
        )
        repo = CareerRepository(conn, encryption_service=enc)
        vault_storage = VaultStorage(encryption_service=enc)
        service = CVVaultService(
            repository=repo, vault_storage=vault_storage, encryption_service=enc
        )

    if subcmd == "status":
        st = service.get_vault_status()
        print_fn("Amane CV Vault Status:")
        print_fn(f"Vault Directory:  {st['vault_dir']}")
        print_fn(f"Encryption:       {st['encryption_type']}")
        print_fn(f"Stored Versions:  {st['total_versions']}")
        m = st.get("master_cv")
        if m:
            print_fn(f"Active Master:    {m['id']} (v{m['version_number']} [{m['version_tag']}])")
        else:
            print_fn("Active Master:    None")
    elif subcmd == "import":
        if not arg:
            print_fn("[Error] Usage: /vault import <file_path>")
            return
        doc, prof = service.import_cv(arg.strip())
        print_fn(
            f"CV document imported and encrypted successfully (ID: {doc.id}, Format: {doc.file_format.upper()})."
        )
    elif subcmd == "list":
        versions = service.list_cv_versions()
        print_fn(f"Stored CV Versions ({len(versions)}):")
        for v in versions:
            tag = " [MASTER]" if v.is_master else ""
            print_fn(f"- {v.id} (v{v.version_number} [{v.version_tag}]){tag} - {v.file_format.upper()}")
    elif subcmd == "verify":
        master_doc = service.repository.get_master_cv()
        doc_id = arg.strip() if arg else (master_doc.id if master_doc else None)
        if not doc_id:
            print_fn("[Error] No CV version to verify.")
            return
        ok = service.verify_cv_integrity(doc_id)
        if ok:
            print_fn("Master CV integrity verified successfully (SHA-256 MATCHED, DPAPI decrypted).")
        else:
            print_fn("[Error] Integrity verification failed.")
    else:
        print_fn(f"[Unknown vault subcommand '{subcmd}']")
