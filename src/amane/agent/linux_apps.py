"""Cinnamon application discovery and explicitly approved program launches."""

from configparser import ConfigParser, Error
import os
from pathlib import Path


APP_COMMANDS = {
    "calc": ("kcalc", "gnome-calculator"),
    "calculator": ("kcalc", "gnome-calculator"),
    "kcalc": ("kcalc",),
    "gnome-calculator": ("gnome-calculator",),
    "notepad": ("kwrite", "kate", "xed"),
    "text editor": ("kwrite", "kate", "xed"),
    "kwrite": ("kwrite",),
    "kate": ("kate",),
    "xed": ("xed",),
    "explorer": ("dolphin", "nemo"),
    "files": ("dolphin", "nemo"),
    "dolphin": ("dolphin",),
    "nemo": ("nemo",),
}


def desktop_entries(query: str) -> list[dict[str, str]]:
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    roots = [data_home if data_home.is_absolute() else Path.home() / ".local/share"]
    roots.extend(Path(path) for path in (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
                 if Path(path).is_absolute())
    seen = set()
    result = []
    for root in roots:
        directory = root / "applications"
        for path in sorted(directory.rglob("*.desktop")):
            entry_id = "-".join(path.relative_to(directory).parts)
            if entry_id in seen:
                continue
            seen.add(entry_id)
            config = ConfigParser(interpolation=None, strict=False)
            try:
                config.read(path, encoding="utf-8")
                entry = config["Desktop Entry"]
                name = entry.get("Name", "")
                if (entry.get("Type") != "Application" or entry.getboolean("Hidden", fallback=False)
                        or entry.getboolean("NoDisplay", fallback=False)):
                    continue
            except (Error, OSError, UnicodeError, KeyError, ValueError):
                continue
            if name and (query in name.lower() or query in entry_id.lower()):
                result.append({"name": name, "shortcut_path": str(path)})
                if len(result) == 100:
                    return result
    return result
