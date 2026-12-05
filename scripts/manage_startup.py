"""Script to manage Amane Windows Startup integration.

Controls whether Amane starts automatically when the user logs into Windows.
Provides --status, --enable, and --disable commands.
Startup shortcut location:
%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Startup\\Amane.lnk
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[1]


def get_startup_dir() -> Path:
    """Return the Windows Startup folder directory path."""
    if sys.platform == "win32":
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        # CSIDL_STARTUP = 0x0007
        result = ctypes.windll.shell32.SHGetFolderPathW(None, 0x0007, None, 0, buf)
        if result == 0 and buf.value:
            startup = Path(buf.value)
            if startup.is_dir():
                return startup

    # Fallback to APPDATA environment variable
    appdata = os.environ.get("APPDATA")
    if appdata:
        p = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        if p.is_dir():
            return p

    return Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def get_startup_shortcut_path() -> Path:
    """Return path to Amane.lnk in the Windows Startup folder."""
    return get_startup_dir() / "Amane.lnk"


def is_startup_enabled() -> bool:
    """Check if Amane is configured to start on Windows logon."""
    return get_startup_shortcut_path().is_file()


def enable_startup() -> bool:
    """Create Amane shortcut in Windows Startup folder."""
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

    startup_dir = get_startup_dir()
    startup_dir.mkdir(parents=True, exist_ok=True)
    shortcut_path = startup_dir / "Amane.lnk"

    ps_script = (
        f"$ws = New-Object -ComObject WScript.Shell\n"
        f"$s = $ws.CreateShortcut('{shortcut_path}')\n"
        f"$s.TargetPath = '{pythonw}'\n"
        f"$s.Arguments = '\"{launcher_entry}\"'\n"
        f"$s.WorkingDirectory = '{root}'\n"
        f"$s.Description = 'Amane Desktop Companion (Windows Startup)'\n"
    )
    if icon.is_file():
        ps_script += f"$s.IconLocation = '{icon},0'\n"
    ps_script += "$s.Save()\n"

    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            check=True,
        )
        enabled = shortcut_path.is_file()
        if enabled:
            print(f"[Success] Amane Windows Startup enabled.")
            print(f"Shortcut created at: {shortcut_path}")
        return enabled
    except subprocess.CalledProcessError as e:
        print(f"[Error] Failed to enable startup: {e.stderr}", file=sys.stderr)
        return False


def disable_startup() -> bool:
    """Remove Amane shortcut from Windows Startup folder."""
    shortcut_path = get_startup_shortcut_path()
    if shortcut_path.is_file():
        try:
            shortcut_path.unlink()
            print("[Success] Amane Windows Startup disabled.")
            print(f"Removed shortcut: {shortcut_path}")
            return True
        except OSError as e:
            print(f"[Error] Failed to remove startup shortcut: {e}", file=sys.stderr)
            return False
    else:
        print("Amane Windows Startup is already disabled (no shortcut found).")
        return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage Amane Windows Startup Integration"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--status",
        action="store_true",
        help="Check whether Amane is configured to start on Windows logon",
    )
    group.add_argument(
        "--enable",
        action="store_true",
        help="Enable Amane to launch automatically when you log into Windows",
    )
    group.add_argument(
        "--disable",
        action="store_true",
        help="Disable Amane from launching automatically on Windows logon",
    )

    args = parser.parse_args(argv)

    if args.status:
        enabled = is_startup_enabled()
        status_str = "ENABLED" if enabled else "DISABLED (Default)"
        print(f"Amane Windows Startup: {status_str}")
        print(f"Startup Shortcut Path: {get_startup_shortcut_path()}")
        return 0

    if args.enable:
        ok = enable_startup()
        return 0 if ok else 1

    if args.disable:
        ok = disable_startup()
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
