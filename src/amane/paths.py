"""Locations for native application data, configuration, and state."""

import os
from pathlib import Path
import sys


def _location(xdg_variable: str, xdg_default: Path, windows_default: str) -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        return Path(base) / "Amane" if base else Path.home() / windows_default
    base = Path(os.environ.get(xdg_variable, ""))
    return (base if base.is_absolute() else xdg_default) / "amane"


def data_dir(*, windows_default: str = ".amane") -> Path:
    return _location("XDG_DATA_HOME", Path.home() / ".local/share", windows_default)


def config_dir(*, windows_default: str = ".amane") -> Path:
    return _location("XDG_CONFIG_HOME", Path.home() / ".config", windows_default)


def state_dir(*, windows_default: str = ".amane") -> Path:
    return _location("XDG_STATE_HOME", Path.home() / ".local/state", windows_default)
