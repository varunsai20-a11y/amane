"""Install a Cinnamon application menu entry for the current Amane checkout."""

import argparse
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autostart", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    pixi = shutil.which("pixi")
    if pixi is None:
        parser.error("Pixi must be on PATH.")
    data = Path(os.environ.get("XDG_DATA_HOME", ""))
    config = Path(os.environ.get("XDG_CONFIG_HOME", ""))
    applications = (data if data.is_absolute() else Path.home() / ".local/share") / "applications"
    startup = (config if config.is_absolute() else Path.home() / ".config") / "autostart"
    manifest = root / "pyproject.toml"
    # Escape desktop-entry values and the reserved characters in quoted Exec arguments.
    def exec_argument(value):
        escaped = "".join("\\" + char if char in '\\"$`' else char for char in str(value))
        return '"' + escaped.replace("\\", "\\\\").replace("%", "%%") + '"'

    command = f"{exec_argument(pixi)} run --manifest-path {exec_argument(manifest)} companion"
    entry = (
        "[Desktop Entry]\nType=Application\nName=Amane\n"
        f"Exec={command}\nTerminal=false\nCategories=Utility;\n"
    )
    for directory in [applications, startup] if args.autostart else [applications]:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "amane.desktop"
        target.write_text(entry, encoding="utf-8")
        print(target)


if __name__ == "__main__":
    main()
