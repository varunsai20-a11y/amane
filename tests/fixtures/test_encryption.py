"""Use the actual platform cipher with test-only key ownership."""

import os
import sys

import pytest


def disposable_encryption(monkeypatch):
    if sys.platform == "win32":
        from amane.vault.encryption import WindowsDPAPIEncryptionService

        return WindowsDPAPIEncryptionService()
    if sys.platform == "linux":
        from amane.vault.linux_encryption import SecretServiceEncryption

        service = SecretServiceEncryption()
        key = os.urandom(32)
        monkeypatch.setattr(service, "_key", lambda *, create: key)
        return service
    pytest.skip("No vault encryption fixture for this platform.")
