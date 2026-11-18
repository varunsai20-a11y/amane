"""Amane Desktop Companion Application Entry Point.

Initializes Qt application runtime, window manager, high-DPI scaling, and event loop.
"""

from __future__ import annotations

import logging
import signal
import sys
from typing import Sequence

# 1. Windows DLL preload safeguard (Must execute before any Qt module import)
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from amane.desktop.settings import CompanionSettings
from amane.desktop.window_manager import WindowManager

logger = logging.getLogger("amane.desktop")


def run_desktop_app(argv: Sequence[str] | None = None) -> int:
    """Run Amane Desktop Companion application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting Amane Desktop Companion (Checkpoint 1)...")

    # Configure High-DPI scaling before creating QApplication
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication.instance()
    if app is None:
        app = QApplication(list(argv) if argv is not None else sys.argv)

    app.setApplicationName("Amane")
    app.setApplicationDisplayName("Amane (天音) Desktop Companion")
    app.setOrganizationName("Amane")

    # Important: Do NOT quit when the overlay closes; companion and tray remain active
    app.setQuitOnLastWindowClosed(False)

    # Load settings and launch window manager
    settings = CompanionSettings.load()
    manager = WindowManager(settings)
    manager.start()

    # Enable Ctrl+C handling in terminal by ticking Python interpreter via QTimer
    sigint_timer = QTimer()
    sigint_timer.setInterval(250)
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start()

    def _sigint_handler(signum: int, frame: Any) -> None:
        logger.info("Received SIGINT; shutting down companion...")
        manager.shutdown()

    signal.signal(signal.SIGINT, _sigint_handler)

    logger.info("Amane Desktop Companion is running. Press Alt + A to activate.")
    return app.exec()


def main() -> None:
    """CLI entry point for desktop companion."""
    sys.exit(run_desktop_app(sys.argv))


if __name__ == "__main__":
    main()
