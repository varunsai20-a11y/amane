"""Linux authenticated encryption backed by the user's Secret Service collection."""

from hashlib import sha256
import os

from amane.paths import data_dir
from amane.vault.encryption import DecryptionError, EncryptionUnavailableError


class SecretServiceEncryption:
    _HEADER = b"AMANE_AES_GCM_V1\x00"

    def _key(self, *, create: bool) -> bytes:
        try:
            import fcntl
            import secretstorage
            from secretstorage.collection import get_collection_by_alias

            root = data_dir().resolve()
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            account = sha256(os.fsencode(root)).hexdigest()
            marker = root / ".vault-key-initialized"
            fd = os.open(root / ".vault-key.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "rb+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with secretstorage.dbus_init() as connection:
                    collection = get_collection_by_alias(connection, "default")
                    collection.ensure_not_locked()
                    attributes = {"application": "amane", "vault": account}
                    items = list(collection.search_items(attributes))
                    if len(items) > 1:
                        raise EncryptionUnavailableError("Secret Service has multiple Amane vault keys.")
                    if items:
                        key = items[0].get_secret()
                    else:
                        if not create or marker.exists():
                            raise EncryptionUnavailableError("Amane's vault key is missing from Secret Service.")
                        key = os.urandom(32)
                        item = collection.create_item("Amane Vault", attributes, key,
                                                      content_type="application/octet-stream")
                        if item.get_secret() != key:
                            raise EncryptionUnavailableError("Secret Service did not persist Amane's vault key.")
                if len(key) != 32:
                    raise EncryptionUnavailableError("Secret Service returned an invalid Amane vault key.")
                if not marker.exists():
                    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    os.close(fd)
                return key
        except EncryptionUnavailableError:
            raise
        except Exception as exc:
            raise EncryptionUnavailableError(
                "Amane's vault requires an unlocked Secret Service keyring."
            ) from exc

    def encrypt(self, plaintext: bytes, optional_entropy: bytes | None = None) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(12)
        cipher = AESGCM(self._key(create=True))
        return self._HEADER + nonce + cipher.encrypt(nonce, plaintext, self._HEADER + (optional_entropy or b""))

    def decrypt(self, ciphertext: bytes, optional_entropy: bytes | None = None) -> bytes:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not ciphertext.startswith(self._HEADER) or len(ciphertext) < len(self._HEADER) + 28:
            raise DecryptionError("Invalid Amane vault ciphertext format.")
        start = len(self._HEADER)
        cipher = AESGCM(self._key(create=False))
        try:
            return cipher.decrypt(
                ciphertext[start:start + 12],
                ciphertext[start + 12:],
                self._HEADER + (optional_entropy or b""),
            )
        except InvalidTag as exc:
            raise DecryptionError("Amane vault ciphertext authentication failed.") from exc
