"""Windows DPAPI encryption service and abstract encryption interface.

Provides local-first, current-user data protection using Windows Crypt32 DPAPI.
Fails closed with no fallback to unencrypted plaintext storage.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import sys
from typing import Protocol, runtime_checkable


class EncryptionError(Exception):
    """Base exception for cryptographic failures."""


class EncryptionUnavailableError(EncryptionError):
    """Raised when the requested encryption provider is not available on the current platform."""


class DecryptionError(EncryptionError):
    """Raised when ciphertext cannot be decrypted or was corrupted."""


@runtime_checkable
class EncryptionService(Protocol):
    """Protocol defining byte-level encryption and decryption operations."""

    def encrypt(self, plaintext: bytes, optional_entropy: bytes | None = None) -> bytes:
        """Encrypt plaintext bytes into ciphertext."""
        ...

    def decrypt(self, ciphertext: bytes, optional_entropy: bytes | None = None) -> bytes:
        """Decrypt ciphertext bytes back into plaintext."""
        ...


# Windows DPAPI native types and constants
class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


CRYPTPROTECT_UI_FORBIDDEN = 0x01


class WindowsDPAPIEncryptionService:
    """Windows-native DPAPI encryption service using Crypt32.dll.

    Protects data using the current Windows user credentials.
    Fails closed if running on a non-Windows platform or if native calls fail.
    Never logs plaintext or decrypted bytes in exceptions.
    """

    def __init__(self, description: str = "Amane CV Vault") -> None:
        if sys.platform != "win32":
            raise EncryptionUnavailableError(
                f"Windows DPAPI is only supported on Windows platforms (current: '{sys.platform}')."
            )

        try:
            self._crypt32 = ctypes.windll.crypt32
            self._kernel32 = ctypes.windll.kernel32
        except Exception as exc:
            raise EncryptionUnavailableError(
                f"Failed to load Windows Crypt32 or Kernel32 libraries: {exc}"
            ) from exc

        self.description = description

    def encrypt(self, plaintext: bytes, optional_entropy: bytes | None = None) -> bytes:
        """Encrypt plaintext bytes using Windows CryptProtectData."""
        if not isinstance(plaintext, (bytes, bytearray)):
            raise EncryptionError("Plaintext must be bytes or bytearray.")

        if len(plaintext) == 0:
            return b""

        raw_in = bytes(plaintext)
        in_buf = ctypes.create_string_buffer(raw_in, len(raw_in))
        blob_in = _DATA_BLOB(
            len(raw_in),
            ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)),
        )
        blob_out = _DATA_BLOB()

        # Optional entropy
        blob_entropy: _DATA_BLOB | None = None
        p_entropy = None
        if optional_entropy:
            entropy_buf = ctypes.create_string_buffer(optional_entropy, len(optional_entropy))
            blob_entropy = _DATA_BLOB(
                len(optional_entropy),
                ctypes.cast(entropy_buf, ctypes.POINTER(ctypes.c_ubyte)),
            )
            p_entropy = ctypes.byref(blob_entropy)

        try:
            res = self._crypt32.CryptProtectData(
                ctypes.byref(blob_in),
                self.description,
                p_entropy,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                ctypes.byref(blob_out),
            )
            if res == 0:
                err_code = ctypes.GetLastError()
                raise EncryptionError(f"CryptProtectData failed with Windows error code {err_code}.")

            ciphertext = ctypes.string_at(blob_out.pbData, blob_out.cbData)
            return bytes(ciphertext)
        finally:
            if blob_out.pbData:
                self._kernel32.LocalFree(blob_out.pbData)

    def decrypt(self, ciphertext: bytes, optional_entropy: bytes | None = None) -> bytes:
        """Decrypt ciphertext bytes using Windows CryptUnprotectData."""
        if not isinstance(ciphertext, (bytes, bytearray)):
            raise DecryptionError("Ciphertext must be bytes or bytearray.")

        if len(ciphertext) == 0:
            return b""

        raw_in = bytes(ciphertext)
        in_buf = ctypes.create_string_buffer(raw_in, len(raw_in))
        blob_in = _DATA_BLOB(
            len(raw_in),
            ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)),
        )
        blob_out = _DATA_BLOB()

        p_entropy = None
        if optional_entropy:
            entropy_buf = ctypes.create_string_buffer(optional_entropy, len(optional_entropy))
            blob_entropy = _DATA_BLOB(
                len(optional_entropy),
                ctypes.cast(entropy_buf, ctypes.POINTER(ctypes.c_ubyte)),
            )
            p_entropy = ctypes.byref(blob_entropy)

        try:
            res = self._crypt32.CryptUnprotectData(
                ctypes.byref(blob_in),
                None,
                p_entropy,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                ctypes.byref(blob_out),
            )
            if res == 0:
                err_code = ctypes.GetLastError()
                raise DecryptionError(f"CryptUnprotectData failed with Windows error code {err_code}.")

            plaintext = ctypes.string_at(blob_out.pbData, blob_out.cbData)
            return bytes(plaintext)
        finally:
            if blob_out.pbData:
                self._kernel32.LocalFree(blob_out.pbData)


def default_encryption_service() -> EncryptionService:
    """Use the operating system's credential protection for persisted data."""
    if sys.platform == "win32":
        return WindowsDPAPIEncryptionService()
    if sys.platform == "linux":
        from amane.vault.linux_encryption import SecretServiceEncryption

        return SecretServiceEncryption()
    raise EncryptionUnavailableError(f"Amane vault encryption is unavailable on {sys.platform}.")


class MockEncryptionService:
    """Portable deterministic encryption service for offline unit tests.

    Uses a simulated fixed-key XOR transformation with magic byte envelope.
    DO NOT use in production.
    """

    MAGIC_HEADER = b"AMANE_MOCK_ENC_V1:"

    def __init__(self, key_byte: int = 0x5A) -> None:
        self.key_byte = key_byte

    def encrypt(self, plaintext: bytes, optional_entropy: bytes | None = None) -> bytes:
        if not isinstance(plaintext, (bytes, bytearray)):
            raise EncryptionError("Plaintext must be bytes or bytearray.")
        if len(plaintext) == 0:
            return b""
        entropy_byte = optional_entropy[0] if optional_entropy else 0
        xor_key = (self.key_byte ^ entropy_byte) & 0xFF
        transformed = bytes(b ^ xor_key for b in plaintext)
        return self.MAGIC_HEADER + transformed

    def decrypt(self, ciphertext: bytes, optional_entropy: bytes | None = None) -> bytes:
        if not isinstance(ciphertext, (bytes, bytearray)):
            raise DecryptionError("Ciphertext must be bytes or bytearray.")
        if len(ciphertext) == 0:
            return b""
        if not ciphertext.startswith(self.MAGIC_HEADER):
            raise DecryptionError("Invalid mock ciphertext: missing magic header.")
        payload = ciphertext[len(self.MAGIC_HEADER):]
        entropy_byte = optional_entropy[0] if optional_entropy else 0
        xor_key = (self.key_byte ^ entropy_byte) & 0xFF
        return bytes(b ^ xor_key for b in payload)
