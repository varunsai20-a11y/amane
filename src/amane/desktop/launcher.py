"""Standalone Windows Native Launcher for Amane Desktop Companion.

Launches Amane as a detached background process independent of any IDE,
terminal session, Zed, or Antigravity instance.

Key Features:
- Resolves the Pixi runtime environment and pythonw.exe regardless of CWD.
- Breaks away from parent console process group and job objects.
- Enforces single-instance check: activates existing instance if already running.
- Logs startup diagnostics to %LOCALAPPDATA%\\Amane\\logs\\companion_startup.log.
- Keeps global Alt+A shortcut and system tray running in the background.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
import time
from typing import Sequence

# Ensure src is on sys.path even when executed directly as a script file
_SRC_DIR = str(Path(__file__).resolve().parents[3] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from amane.paths import state_dir

logger = logging.getLogger("amane.launcher")

AMANE_SINGLE_INSTANCE_MUTEX = "Local\\Amane_Desktop_Companion_SingleInstance_Mutex"
AMANE_ACTIVATE_EVENT = "Local\\Amane_Desktop_Companion_Activate_Event"


def get_project_root() -> Path:
    """Return absolute path to Amane repository root directory."""
    # src/amane/desktop/launcher.py -> parents[3] is project root
    return Path(__file__).resolve().parents[3]


def get_pixi_env_dir() -> Path:
    """Return absolute path to Pixi default environment."""
    return get_project_root() / ".pixi" / "envs" / "default"


def get_pythonw_executable() -> Path:
    """Return path to pythonw.exe (windowless Python interpreter)."""
    env_dir = get_pixi_env_dir()
    if sys.platform != "win32":
        native = env_dir / "bin" / "python"
        if native.is_file():
            return native
    pythonw = env_dir / "pythonw.exe"
    if pythonw.is_file():
        return pythonw

    python = env_dir / "python.exe"
    if python.is_file():
        return python

    return Path(sys.executable)


def get_log_dir() -> Path:
    """Return path to Amane log directory in %LOCALAPPDATA%\\Amane\\logs."""
    base_dir = state_dir() / "logs"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def is_companion_running() -> bool:
    """Check if an instance of Amane Desktop Companion is currently running."""
    if sys.platform == "linux":
        from amane.desktop.linux_activation import contact_companion

        return contact_companion(activate=False)
    if sys.platform != "win32":
        return False

    import ctypes
    kernel32 = ctypes.windll.kernel32
    ERROR_ALREADY_EXISTS = 183

    mutex = kernel32.CreateMutexW(None, False, AMANE_SINGLE_INSTANCE_MUTEX)
    is_running = (kernel32.GetLastError() == ERROR_ALREADY_EXISTS)
    if mutex:
        kernel32.CloseHandle(mutex)
    return is_running


def activate_running_companion() -> bool:
    """Signal the active companion instance to show its assistant overlay."""
    if sys.platform == "linux":
        from amane.desktop.linux_activation import contact_companion

        return contact_companion(activate=True)
    if sys.platform != "win32":
        return False

    import ctypes
    kernel32 = ctypes.windll.kernel32

    event = kernel32.OpenEventW(0x0002, False, AMANE_ACTIVATE_EVENT)  # EVENT_MODIFY_STATE
    if event:
        kernel32.SetEvent(event)
        kernel32.CloseHandle(event)
        return True
    return False


def build_environment() -> dict[str, str]:
    """Construct process environment with necessary Python and DLL paths."""
    env = os.environ.copy()
    root = get_project_root()
    pixi_dir = get_pixi_env_dir()

    env["PYTHONPATH"] = str(root / "src")
    env["PYTHONNOUSERSITE"] = "1"

    # Prepend Pixi environment directories to PATH for DLL and binary resolution
    env_dirs = [
        str(pixi_dir / "bin"),
        str(pixi_dir),
        str(pixi_dir / "Scripts"),
        str(pixi_dir / "Library" / "bin"),
        str(pixi_dir / "Library" / "usr" / "bin"),
        str(pixi_dir / "Library" / "mingw-w64" / "bin"),
    ]
    current_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(env_dirs + [current_path])

    return env


def launch_detached(extra_args: list[str] | None = None) -> int:
    """Launch Amane Desktop Companion as a detached background process.

    If an instance is already running, activates it and returns 0.
    """
    # 1. Single-instance check before spawning
    if "--allow-multiple" not in (extra_args or ()) and is_companion_running():
        activated = activate_running_companion()
        if activated:
            print("Amane is already running in the background. Activated existing window.")
        else:
            print("Amane is already running in the background.")
        return 0

    root = get_project_root()
    pythonw = get_pythonw_executable()
    app_script = root / "src" / "amane" / "desktop" / "app.py"
    log_dir = get_log_dir()
    startup_log_path = log_dir / "companion_startup.log"
    env = build_environment()

    cmd = [str(pythonw), str(app_script), *(extra_args or [])]

    # Process creation flags for clean Windows detachment:
    # 0x00000008: DETACHED_PROCESS (no inherited or attached console)
    # 0x00000200: CREATE_NEW_PROCESS_GROUP (independent console process group)
    # 0x08000000: CREATE_NO_WINDOW (suppress console creation)
    # 0x01000000: CREATE_BREAKAWAY_FROM_JOB (survive parent IDE/terminal job object termination)
    creationflags = 0x00000008 | 0x00000200 | 0x08000000

    # Child output can contain external document text or native diagnostics.
    # Keep launcher metadata bounded and leave application records to its handler.
    try:
        if startup_log_path.stat().st_size >= 500_000:
            os.replace(startup_log_path, startup_log_path.with_suffix(".log.1"))
    except FileNotFoundError:
        pass
    with open(startup_log_path, "a", encoding="utf-8") as startup_log:
        startup_log.write(f"\n=================================================================\n")
        startup_log.write(f"Amane Standalone Launch Attempt: {datetime.now().isoformat()}\n")
        startup_log.write(f"=================================================================\n")
        startup_log.flush()

        if sys.platform == "linux":
            try:
                proc = subprocess.Popen(
                    cmd, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, close_fds=True,
                )
            except OSError as exc:
                startup_log.write(f"[Error] Could not start Amane: {exc}\n")
                print(f"[Error] Could not start Amane: {exc}")
                return 1
        else:
            try:
                # Try launching with job breakaway flag first
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(root),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=startup_log,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags | 0x01000000,
                    close_fds=True,
                )
            except OSError:
                # Fallback if parent job does not permit breakaway
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(root),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=startup_log,
                        stderr=subprocess.STDOUT,
                        creationflags=creationflags,
                        close_fds=True,
                    )
                except OSError as exc:
                    message = f"[Error] Could not start Amane: {exc}"
                    startup_log.write(message + "\n")
                    print(message)
                    return 1

    # Health check: verify process did not exit immediately with an error
    time.sleep(1.0)
    poll_result = proc.poll()
    if poll_result is not None:
        print(f"[Error] Amane failed to start (Process exited with code {poll_result}).")
        if startup_log_path.is_file():
            print(f"Startup Log: {startup_log_path}")
            try:
                content = startup_log_path.read_text(encoding="utf-8", errors="replace")
                recent = "\n".join(content.splitlines()[-25:])
                print(f"\nRecent log output:\n{recent}")
            except Exception:
                pass
        return 1

    print(f"Amane Desktop Companion launched successfully in background (PID: {proc.pid}).")
    if sys.platform == "win32":
        print("Press Alt + A anywhere in Windows to show or hide the assistant.")
    else:
        print("Configure a desktop shortcut to use --activate if desired.")
    print(f"Log: {log_dir / 'companion.log'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Amane standalone launcher."""
    parser = argparse.ArgumentParser(
        description="Amane Desktop Companion Standalone Launcher"
    )
    parser.add_argument(
        "--foreground",
        "-f",
        action="store_true",
        help="Run in foreground (interactive console mode)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check whether Amane is currently running",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Display the Amane overlay; start the companion on Linux if needed",
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Allow multiple instances (testing flag)",
    )

    args = parser.parse_args(argv)

    if args.status:
        running = is_companion_running()
        if running:
            print("Amane Desktop Companion: RUNNING (Active in background)")
            return 0
        else:
            print("Amane Desktop Companion: STOPPED")
            return 1

    if args.activate:
        if activate_running_companion():
            print("Successfully signaled Amane overlay to activate.")
            return 0
        if sys.platform == "linux":
            return launch_detached(extra_args=["--open-overlay"])
        print("Amane is not currently running.")
        return 1

    if args.foreground:
        from amane.desktop.app import run_desktop_app
        extra_args = ["--allow-multiple"] if args.allow_multiple else []
        return run_desktop_app(extra_args)

    extra_args = ["--allow-multiple"] if args.allow_multiple else []
    return launch_detached(extra_args=extra_args)


if __name__ == "__main__":
    if sys.stdout is None or sys.stderr is None:
        with (get_log_dir() / "launcher.log").open("a", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    sys.exit(main())
                except Exception:
                    import traceback
                    traceback.print_exc()
                    sys.exit(1)
    sys.exit(main())
