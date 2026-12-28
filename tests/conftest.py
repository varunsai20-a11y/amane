"""Keep regression tests out of the user's Amane database and preferences."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import pytest


def pytest_configure(config):
    # Isolate before test collection: several legacy probes resolve paths at import.
    from amane.paths import config_dir, data_dir, state_dir

    home = Path.home()
    data_roots = {
        data_dir(), home / ".local/share/amane", home / ".amane", home / "AppData/Local/Amane",
    }
    preferences_roots = data_roots | {
        config_dir(), state_dir(), home / ".config/amane", home / ".local/state/amane",
    }
    protected = {
        (root / name).resolve()
        for root in data_roots
        for name in ("amane.db", "amane.db-wal", "amane.db-shm", "amane.db-journal")
    } | {
        (root / name).resolve()
        for root in preferences_roots
        for name in ("companion_settings.json", "avatar_profiles.json")
    }

    active = True

    def guard(event, args):
        if not active or not args:
            return
        if event in {"open", "sqlite3.connect", "os.remove"}:
            paths = args[:1]
        elif event == "os.rename":
            paths = args[:2]
        else:
            return
        for path in paths:
            if not isinstance(path, (str, bytes)):
                continue
            value = os.fsdecode(path)
            if value.startswith("file:") and event == "sqlite3.connect":
                value = unquote(urlsplit(value).path)
            if value and value != ":memory:" and Path(value).resolve() in protected:
                raise PermissionError("A regression test tried to access live Amane data.")

    sys.addaudithook(guard)
    private = TemporaryDirectory(prefix="amane-pytest-")
    patch = pytest.MonkeyPatch()
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    display = os.environ.get("WAYLAND_DISPLAY")
    if runtime and display and not Path(display).is_absolute():
        patch.setenv("WAYLAND_DISPLAY", str(Path(runtime) / display))
    for variable in ("LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME",
                     "XDG_CACHE_HOME", "XDG_RUNTIME_DIR"):
        target = Path(private.name) / variable.lower()
        target.mkdir(mode=0o700)
        patch.setenv(variable, str(target))
    for variable in ("AMANE_TAVILY_API_KEY", "AMANE_ENDLESS_SEARCH_KEY"):
        patch.delenv(variable, raising=False)

    def cleanup():
        nonlocal active
        active = False
        patch.undo()
        private.cleanup()

    config.add_cleanup(cleanup)
