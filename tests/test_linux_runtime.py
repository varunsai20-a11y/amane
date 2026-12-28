import asyncio
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import AsyncMock

import pytest

from amane.agent.file_access import AgentFileAccess, FileAccessError
from amane.browser.linux_session import LinuxBrowserSession
from amane.paths import data_dir


@pytest.mark.skipif(sys.platform != "linux", reason="Linux directory-handle and symlink behavior")
def test_linux_file_access_cannot_follow_aliases(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "private.txt"
    outside.write_text("private")
    (root / "link").symlink_to(outside)
    access = AgentFileAccess((str(root),))

    for path in (outside, root / "link", root / ".." / "private.txt"):
        with pytest.raises(FileAccessError):
            access.file(str(path))

    draft = root / "draft.txt"
    access.file(str(draft), content="draft")
    assert access.file(str(draft)) == "draft"
    with pytest.raises(FileAccessError):
        access.file(str(draft), content="overwrite")
    assert access.listing(str(root)) == [{"name": "draft.txt", "is_dir": False, "size_bytes": 5}]
    access.delete(str(draft))
    assert not draft.exists()
    assert outside.read_text() == "private"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux XDG handling")
def test_linux_xdg_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert data_dir() == tmp_path / "amane"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Secret Service integration")
def test_linux_vault_fails_closed_without_previous_key(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import secretstorage
    from secretstorage import collection

    from amane.vault.encryption import DecryptionError, EncryptionUnavailableError
    from amane.vault.linux_encryption import SecretServiceEncryption

    class Collection:
        locked = False
        item = None

        def ensure_not_locked(self):
            if self.locked:
                raise RuntimeError("Keyring locked")

        def search_items(self, attributes):
            return [self.item] if self.item is not None else []

        def create_item(self, label, attributes, key, **options):
            self.item = SimpleNamespace(get_secret=lambda: key)
            return self.item

    keyring = Collection()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(secretstorage, "dbus_init", nullcontext)
    monkeypatch.setattr(collection, "get_collection_by_alias", lambda *_: keyring)
    ciphertext = SecretServiceEncryption().encrypt(b"sealed career data", b"context")
    vault = SecretServiceEncryption()
    assert vault.decrypt(ciphertext, b"context") == b"sealed career data"
    with pytest.raises(DecryptionError):
        vault.decrypt(ciphertext, b"wrong context")
    keyring.locked = True
    with pytest.raises(EncryptionUnavailableError):
        vault.decrypt(ciphertext, b"context")
    keyring.locked = False
    keyring.item = None
    with pytest.raises(EncryptionUnavailableError):
        vault.encrypt(b"replacement data")
    assert keyring.item is None


def test_cancelled_browser_start_releases_the_profile(monkeypatch):
    from playwright import async_api
    from types import SimpleNamespace

    async def scenario():
        reached = asyncio.Event()
        profiles = []

        async def launch(profile, **options):
            profiles.append(Path(profile))
            assert options["chromium_sandbox"] is True
            assert options["accept_downloads"] is False
            reached.set()
            await asyncio.Future()

        class Playwright:
            exit = AsyncMock()

            async def __aenter__(self):
                return SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=launch))

            async def __aexit__(self, *args):
                await self.exit()

        playwright = Playwright()
        monkeypatch.setattr(async_api, "async_playwright", lambda: playwright)
        session = LinuxBrowserSession()
        task = asyncio.create_task(session.start())
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        playwright.exit.assert_awaited_once()
        assert profiles and not profiles[0].exists()

    asyncio.run(scenario())



def test_linux_chromium_executable_override(monkeypatch, tmp_path):
    binary = tmp_path / "verified-chrome"
    binary.touch(mode=0o700)
    monkeypatch.setenv("AMANE_CHROMIUM_EXECUTABLE", str(binary))
    assert LinuxBrowserSession().browser_path == str(binary)
    monkeypatch.setenv("AMANE_CHROMIUM_EXECUTABLE", "chrome")
    with pytest.raises(ValueError, match="absolute executable file"):
        LinuxBrowserSession()
    assert LinuxBrowserSession(str(binary)).browser_path == str(binary)
