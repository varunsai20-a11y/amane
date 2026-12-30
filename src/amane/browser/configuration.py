"""Persist public-browser configuration independently of launcher environment."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from amane.paths import config_dir

_HOST = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?\Z")


@dataclass(frozen=True)
class BrowserConfiguration:
    obscura: str = ""
    chromium: str = ""
    public_hosts: str = ""

    @classmethod
    def load(cls):
        try:
            data = json.loads((config_dir() / "browser.json").read_text(encoding="utf-8"))
            return cls(**{key: data[key] for key in ("obscura", "chromium", "public_hosts")
                          if isinstance(data.get(key), str)})
        except (AttributeError, OSError, ValueError):
            return cls()

    def effective(self):
        return BrowserConfiguration(
            os.environ.get("AMANE_OBSCURA_EXECUTABLE", self.obscura),
            os.environ.get("AMANE_CHROMIUM_EXECUTABLE", self.chromium),
            os.environ.get("AMANE_PUBLIC_WEB_HOSTS", self.public_hosts),
        )

    @property
    def hosts(self):
        return {part.strip().lower() for part in self.public_hosts.split(";") if part.strip()}

    @staticmethod
    def available(executable):
        path = Path(executable)
        return bool(executable) and path.is_absolute() and path.is_file() and os.access(path, os.X_OK)

    def save(self):
        for binary in (self.obscura, self.chromium):
            if binary and not self.available(binary):
                raise ValueError("Browser paths must point to absolute executable files.")
        if any("." not in host or not _HOST.fullmatch(host) for host in self.hosts):
            raise ValueError("Enter public hostnames separated by semicolons.")
        destination = config_dir() / "browser.json"
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                    prefix=".browser-", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(asdict(self), stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
