"""Amane Desktop Companion Application Entry Point.

Initializes Qt application runtime, window manager, high-DPI scaling, single-instance
protection, system logging, and event loop.
"""

from __future__ import annotations

import faulthandler
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import sys
from typing import Any, Sequence

# 1. Standalone Python bootstrap: ensure src is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# 2. Windows DLL directory registration & DLL preloads (Must execute before Qt import)
if sys.platform == "win32":
    _pixi_lib_bin = Path(sys.prefix) / "Library" / "bin"
    if _pixi_lib_bin.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            _pixi_dll_directory = os.add_dll_directory(str(_pixi_lib_bin))
        except Exception:
            pass

    # Ensure PATH contains Library/bin for dynamic linkers
    _current_path = os.environ.get("PATH", "")
    if str(_pixi_lib_bin) not in _current_path:
        os.environ["PATH"] = str(_pixi_lib_bin) + ";" + _current_path

    try:
        import ctypes
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from amane.paths import state_dir
from amane.desktop.settings import CompanionSettings
from amane.desktop.window_manager import WindowManager

logger = logging.getLogger("amane.desktop")

AMANE_SINGLE_INSTANCE_MUTEX = "Local\\Amane_Desktop_Companion_SingleInstance_Mutex"
AMANE_ACTIVATE_EVENT = "Local\\Amane_Desktop_Companion_Activate_Event"
AMANE_SHUTDOWN_EVENT = "Local\\Amane_Desktop_Companion_Shutdown_Event"


def get_log_dir() -> Path:
    """Return directory for desktop companion logs."""
    base_dir = state_dir() / "logs"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def check_and_acquire_single_instance(allow_multiple: bool = False) -> tuple[bool, Any, Any]:
    """Check for an existing running instance of Amane Desktop Companion.

    If an instance already exists, signals it to activate its UI and returns False.
    Otherwise, creates the mutex and activation event and returns True.

    Returns:
        (is_first_instance, mutex_handle, activate_event_handle)
    """
    if sys.platform != "win32" or allow_multiple:
        return True, None, None

    import ctypes
    kernel32 = ctypes.windll.kernel32
    ERROR_ALREADY_EXISTS = 183

    # Attempt to create / acquire the mutex
    mutex = kernel32.CreateMutexW(None, False, AMANE_SINGLE_INSTANCE_MUTEX)
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        # Already running: signal existing instance to activate / show overlay
        logger.info("Another instance of Amane is already running. Signaling existing instance...")
        event = kernel32.OpenEventW(0x0002, False, AMANE_ACTIVATE_EVENT)  # EVENT_MODIFY_STATE
        if event:
            kernel32.SetEvent(event)
            kernel32.CloseHandle(event)
        if mutex:
            kernel32.CloseHandle(mutex)
        return False, None, None

    # First instance: create auto-reset activation event
    activate_event = kernel32.CreateEventW(None, False, False, AMANE_ACTIVATE_EVENT)
    return True, mutex, activate_event


class _DesktopLogFormatter(logging.Formatter):
    """Keep worker diagnostics without writing prompts, URLs, or exception bodies."""

    def format(self, record: logging.LogRecord) -> str:
        safe_formats = {
            ("amane.desktop.backend_bridge", "Desktop speech %s completed: %d/%d frames at %d Hz, %d underruns"),
            ("amane.desktop.backend_bridge", "Captured %.2fs of audio; dispatching transcription."),
            ("amane.desktop.backend_bridge", "Japanese reply translation unavailable (%s)."),
            ("amane.desktop.backend_bridge", "Local inference failed (%s)."),
            ("amane.desktop.window_manager", "Experimental renderer active: %s (%s)."),
        }
        safe_message = (
            record.getMessage()
            if isinstance(record.msg, str) and (record.name, record.msg) in safe_formats
            else f"Diagnostic at {record.filename}:{record.lineno}"
        )
        if record.exc_info:
            safe_message += f" ({record.exc_info[0].__name__})"
        return f"{self.formatTime(record)} [{record.levelname}] {record.name}: {safe_message}"


def run_desktop_app(argv: Sequence[str] | None = None) -> int:
    """Run Amane Desktop Companion application."""
    args = list(argv) if argv is not None else sys.argv[1:]
    allow_multiple = "--allow-multiple" in args

    # Configure logging (both Console and File)
    log_dir = get_log_dir()
    log_file = log_dir / "companion.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Search queries can appear in provider request URLs, including private text.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    has_file_handler = any(isinstance(h, logging.FileHandler) for h in root_logger.handlers)
    if not has_file_handler:
        try:
            fh = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            fh.setLevel(logging.INFO)
            fh.setFormatter(_DesktopLogFormatter())
            root_logger.addHandler(fh)
        except Exception as exc:
            logger.warning("Could not attach file handler for logging: %s", exc)

    for handler in root_logger.handlers:
        handler.setFormatter(_DesktopLogFormatter())

    logger.info("Starting Amane Desktop Companion...")

    # Single-instance enforcement
    is_first, mutex, activate_event = check_and_acquire_single_instance(allow_multiple=allow_multiple)
    if not is_first:
        logger.info("Amane is already running in background. Signaled existing instance and exiting.")
        return 0

    # Configure High-DPI scaling before creating QApplication
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication.instance()
    if app is None:
        if sys.platform != "linux":
            try:
                from amane.avatar.renderers.webgl_renderer import register_renderer_scheme
                register_renderer_scheme()
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning("Experimental 3D is unavailable: %s", exc)
        app = QApplication(list(argv) if argv is not None else sys.argv)

    app.setApplicationName("Amane")
    app.setApplicationDisplayName("Amane (天音) Desktop Companion")
    app.setOrganizationName("Amane")

    # Important: Do NOT quit when the overlay closes; companion and tray remain active
    app.setQuitOnLastWindowClosed(False)

    # Load settings and launch window manager
    settings = CompanionSettings.load()
    manager = WindowManager(settings)
    activation = None
    if sys.platform == "linux" and not allow_multiple:
        from amane.desktop.linux_activation import LinuxActivationServer

        activation = LinuxActivationServer()
        if not activation.start(manager.on_global_hotkey):
            return 0
    manager.start()
    if "--open-overlay" in args:
        def open_startup_overlay() -> None:
            manager.on_global_hotkey()
            if manager.overlay.isVisible():
                logger.info("Opened assistant overlay on activation launch.")

        QTimer.singleShot(0, open_startup_overlay)

    # Periodic timer to handle Python signals (Ctrl+C) and Win32 activation events
    sigint_timer = QTimer()
    sigint_timer.setInterval(250)

    def _periodic_check() -> None:
        # Check Win32 activation event if available
        if sys.platform == "win32" and activate_event:
            import ctypes
            # WAIT_OBJECT_0 == 0
            if ctypes.windll.kernel32.WaitForSingleObject(activate_event, 0) == 0:
                logger.info("Activation event received from secondary launch attempt. Opening overlay.")
                manager.on_global_hotkey()

    sigint_timer.timeout.connect(_periodic_check)
    sigint_timer.start()

    def _shutdown_signal_handler(signum: int, frame: Any) -> None:
        logger.info("Received signal %s; shutting down companion...", signum)
        QTimer.singleShot(0, manager.shutdown)

    signal.signal(signal.SIGINT, _shutdown_signal_handler)
    if sys.platform == "linux":
        signal.signal(signal.SIGTERM, _shutdown_signal_handler)

    crash_log = None
    try:
        fd = os.open(log_dir / "companion-crash.log",
                     os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
        crash_log = os.fdopen(fd, "a")
        faulthandler.enable(file=crash_log)
    except OSError:
        logger.warning("Could not open the private native crash log.")

    logger.info("Amane Desktop Companion is running.")
    try:
        exit_code = app.exec()
    finally:
        if crash_log is not None:
            faulthandler.disable()
            crash_log.close()
        if activation is not None:
            activation.close()
        # Clean up Win32 synchronization objects on exit
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            if activate_event:
                kernel32.CloseHandle(activate_event)
            if mutex:
                kernel32.CloseHandle(mutex)

    return exit_code


def main() -> None:
    """CLI entry point for desktop companion."""
    sys.exit(run_desktop_app(sys.argv))


if __name__ == "__main__":
    main()
