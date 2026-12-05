"""Script to create or update the Amane Desktop Shortcut on Windows.

Creates an 'Amane.lnk' shortcut on the user's Windows Desktop pointing to
the standalone windowless pythonw launcher with the custom Amane icon.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[1]


def get_desktop_dir() -> Path:
    """Return the Windows Desktop directory path."""
    if sys.platform == "win32":
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        # CSIDL_DESKTOP = 0x0000
        result = ctypes.windll.shell32.SHGetFolderPathW(None, 0x0000, None, 0, buf)
        if result == 0 and buf.value:
            desktop = Path(buf.value)
            if desktop.is_dir():
                return desktop

    # Fallbacks
    userprofile = os.environ.get("USERPROFILE")
    if userprofile:
        onedrive_desktop = Path(userprofile) / "OneDrive" / "Desktop"
        if onedrive_desktop.is_dir():
            return onedrive_desktop
        local_desktop = Path(userprofile) / "Desktop"
        if local_desktop.is_dir():
            return local_desktop

    return Path.home() / "Desktop"


def create_shortcut(
    shortcut_path: Path,
    target_path: Path,
    arguments: str = "",
    working_directory: Path | None = None,
    icon_location: Path | None = None,
    description: str = "Amane Desktop Companion",
) -> bool:
    """Create a Windows .lnk shortcut using WScript.Shell via PowerShell."""
    shortcut_path = Path(shortcut_path).resolve()
    target_path = Path(target_path).resolve()
    work_dir = Path(working_directory).resolve() if working_directory else target_path.parent
    icon_loc = str(Path(icon_location).resolve()) if icon_location and Path(icon_location).is_file() else ""

    ps_script = (
        f"$ws = New-Object -ComObject WScript.Shell\n"
        f"$s = $ws.CreateShortcut('{shortcut_path}')\n"
        f"$s.TargetPath = '{target_path}'\n"
        f"$s.Arguments = '{arguments}'\n"
        f"$s.WorkingDirectory = '{work_dir}'\n"
        f"$s.Description = '{description}'\n"
    )
    if icon_loc:
        ps_script += f"$s.IconLocation = '{icon_loc},0'\n"
    ps_script += "$s.Save()\n"

    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            check=True,
        )
        return shortcut_path.is_file()
    except subprocess.CalledProcessError as e:
        print(f"[Error] Failed to create shortcut: {e.stderr}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Amane Desktop Shortcut")
    parser.add_argument(
        "--desktop-dir",
        type=Path,
        default=None,
        help="Custom desktop directory (default: system Desktop)",
    )
    args = parser.parse_args()

    root = get_project_root()
    pythonw = root / ".pixi" / "envs" / "default" / "pythonw.exe"
    launcher_entry = root / "src" / "amane" / "desktop" / "launcher.py"
    icon = root / "amane_icon.ico"

    if not pythonw.is_file():
        python = root / ".pixi" / "envs" / "default" / "python.exe"
        if python.is_file():
            pythonw = python
        else:
            pythonw = Path(sys.executable)

    desktop_dir = args.desktop_dir or get_desktop_dir()
    desktop_dir.mkdir(parents=True, exist_ok=True)
    shortcut_path = desktop_dir / "Amane.lnk"

    print(f"Creating Amane Desktop Shortcut:")
    print(f"  Shortcut Path:     {shortcut_path}")
    print(f"  Target Executable: {pythonw}")
    print(f"  Arguments:         \"{launcher_entry}\"")
    print(f"  Working Directory: {root}")
    print(f"  Icon Location:     {icon}")

    ok = create_shortcut(
        shortcut_path=shortcut_path,
        target_path=pythonw,
        arguments=f'"{launcher_entry}"',
        working_directory=root,
        icon_location=icon if icon.is_file() else None,
        description="Amane Desktop Companion - Personal AI Assistant (Alt+A)",
    )

    if ok:
        print("\n[Success] Amane Desktop Shortcut created successfully!")
        print("Double-click the shortcut on your Desktop to launch Amane.")
        return 0
    else:
        print("\n[Error] Failed to create desktop shortcut.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
