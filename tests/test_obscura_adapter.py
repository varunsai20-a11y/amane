import asyncio
from pathlib import Path
import sys

import pytest

from amane.browser.obscura import MAX_OUTPUT, ObscuraFetchError, ObscuraTextReader
from amane.discovery.base import DiscoverySecurityError


def test_obscura_command_isolated_and_opt_in(tmp_path):
    binary = tmp_path / "obscura"
    binary.touch()
    reader = ObscuraTextReader(binary, {"example.com"})
    if sys.platform != "linux" or not Path("/usr/bin/bwrap").is_file():
        pytest.skip("Linux Bubblewrap integration")
    command = reader._command("https://example.com/jobs")
    assert command[-8:] == ["/obscura", "fetch", "https://example.com/jobs", "--dump", "text", "--quiet", "--timeout", "11"]
    assert "--clearenv" in command
    assert "--die-with-parent" in command
    assert "--stealth" not in command
    assert "--allow-private-network" not in command
    assert str(Path.home()) not in command


def test_obscura_rejects_non_allowlisted_and_private_targets():
    reader = ObscuraTextReader(Path("/missing/obscura"), {"example.com", "127.0.0.1"})
    for url in ("https://outside.example/", "https://127.0.0.1/", "https://user@example.com/"):
        with pytest.raises(DiscoverySecurityError):
            asyncio.run(reader.fetch(url))


def test_obscura_text_and_output_limit(monkeypatch):
    reader = ObscuraTextReader(Path("/missing/obscura"), {"example.com"})
    monkeypatch.setattr(reader, "_command", lambda url: [sys.executable, "-c", "print('test fixture')"])
    assert asyncio.run(reader.fetch("https://example.com/")) == "test fixture"
    monkeypatch.setattr(reader, "_command", lambda url: [sys.executable, "-c", f"print('x' * {MAX_OUTPUT + 1})"])
    with pytest.raises(ObscuraFetchError, match="output limit"):
        asyncio.run(reader.fetch("https://example.com/"))


def test_obscura_timeout_stops_owned_child(monkeypatch, tmp_path):
    marker = tmp_path / "pid"
    reader = ObscuraTextReader(Path("/missing/obscura"), {"example.com"}, timeout=2)
    source = f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
    monkeypatch.setattr(reader, "_command", lambda url: [sys.executable, "-c", source])
    with pytest.raises(ObscuraFetchError, match="deadline"):
        asyncio.run(reader.fetch("https://example.com/"))
    if sys.platform == "linux":
        assert not Path("/proc", marker.read_text()).exists()
