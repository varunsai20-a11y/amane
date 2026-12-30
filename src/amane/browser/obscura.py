"""Optional, bounded public text retrieval through an isolated Obscura CLI."""

import asyncio
import contextlib
from pathlib import Path
import sys

from amane.browser.routing import BrowserUnavailable, UnsupportedDocument
from amane.discovery.network import validate_target_url

MAX_OUTPUT = 256 * 1024


class ObscuraFetchError(RuntimeError):
    """An attempted request failed. Do not retry it with a different engine."""


class ObscuraTextReader:
    """Run one explicitly configured binary with no personal paths mounted."""

    def __init__(self, executable: Path, allowed_hosts: set[str], timeout: int = 12):
        self.executable = Path(executable)
        if not self.executable.is_absolute() or not allowed_hosts:
            raise ValueError("Obscura requires an absolute executable path and explicit public hosts.")
        if type(timeout) is not int or not 2 <= timeout <= 30:
            raise ValueError("Obscura timeout must be between 2 and 30 seconds.")
        self.allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self.timeout = timeout

    def _command(self, url: str) -> list[str]:
        sandbox = Path("/usr/bin/bwrap")
        if sys.platform != "linux" or not sandbox.is_file() or not self.executable.is_file():
            raise BrowserUnavailable("The isolated Obscura backend is unavailable.")
        return [
            str(sandbox), "--unshare-all", "--share-net", "--die-with-parent", "--new-session",
            "--clearenv", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", "/etc", "--dir", "/etc/ssl",
            "--ro-bind", "/etc/resolv.conf", "/etc/resolv.conf",
            "--ro-bind", "/etc/ssl/certs", "/etc/ssl/certs",
            "--ro-bind", str(self.executable), "/obscura", "--chdir", "/tmp", "--",
            "/obscura", "fetch", url, "--dump", "text", "--quiet",
            "--timeout", str(max(1, self.timeout - 1)),
        ]

    async def fetch(self, url: str) -> str:
        # Obscura still applies its default private address checks to its own fetches.
        parsed = validate_target_url(url, allowed_hosts=set(self.allowed_hosts),
                                     allow_dns_resolution=False)
        if parsed.port not in (None, 443) or parsed.fragment:
            raise ValueError("Only standard public HTTPS targets without fragments are supported.")
        command = self._command(parsed.geturl())
        proc = None
        try:
            async with asyncio.timeout(self.timeout):
                proc = await asyncio.create_subprocess_exec(
                    *command, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                )
                output = bytearray()
                while chunk := await proc.stdout.read(16384):
                    output.extend(chunk)
                    if len(output) > MAX_OUTPUT:
                        raise ObscuraFetchError("Obscura exceeded its text output limit.")
                if await proc.wait() != 0:
                    raise ObscuraFetchError("Obscura could not complete the public request.")
                text = output.decode("utf-8", errors="replace").strip()
                if not text:
                    raise UnsupportedDocument("Obscura returned no readable text.")
                return text
        except TimeoutError:
            raise ObscuraFetchError("Obscura exceeded its request deadline.") from None
        finally:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                # Drain the closed child pipe so asyncio can reap the process.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.communicate(), 1)
