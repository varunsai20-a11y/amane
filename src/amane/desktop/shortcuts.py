"""Global Keyboard Shortcut Manager for Amane Desktop Companion.

Implements native Windows Alt + A hotkey registration via Win32 RegisterHotKey.
Operates without requiring administrator privileges or low-level keyboard hooks.
"""

from __future__ import annotations

import logging
import sys
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

logger = logging.getLogger(__name__)

# Win32 Constants
MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
VK_A = 0x41
WM_HOTKEY = 0x0312
AMANE_GLOBAL_HOTKEY_ID = 0xA11A


class GlobalShortcutManager(QWidget):
    """Hidden listener window intercepting native Windows WM_HOTKEY events."""

    activated = Signal()

    def __init__(self, callback: Callable[[], None] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.SubWindow | Qt.FramelessWindowHint)
        self._is_registered: bool = False
        self._callback = callback
        if callback:
            self.activated.connect(callback)

        self._register_shortcut()

    def register(self) -> None:
        """Register Alt + A globally with Windows user32."""
        self._register_shortcut()

    def _register_shortcut(self) -> None:
        """Register Alt + A globally with Windows user32."""
        if sys.platform != "win32":
            logger.info("Global shortcuts via Win32 RegisterHotKey are only available on Windows.")
            return

        try:
            import ctypes

            hwnd = int(self.winId())
            user32 = ctypes.windll.user32

            # Try registering Alt + A with MOD_NOREPEAT, fallback to standard MOD_ALT
            res = user32.RegisterHotKey(hwnd, AMANE_GLOBAL_HOTKEY_ID, MOD_ALT | MOD_NOREPEAT, VK_A)
            if not res:
                res = user32.RegisterHotKey(hwnd, AMANE_GLOBAL_HOTKEY_ID, MOD_ALT, VK_A)

            if res:
                self._is_registered = True
                logger.info("Successfully registered global shortcut Alt + A (ID: 0x%X).", AMANE_GLOBAL_HOTKEY_ID)
            else:
                last_error = ctypes.GetLastError()
                logger.warning("Failed to register global shortcut Alt + A (WinError %d). Another app may be using it.", last_error)
        except Exception as exc:
            logger.warning("Exception during global hotkey registration: %s", exc)

    def nativeEvent(self, event_type: Any, message: Any) -> tuple[bool, int]:
        """Intercept native Windows WM_HOTKEY message (0x0312)."""
        if sys.platform == "win32" and self._is_registered:
            try:
                from ctypes import wintypes

                # Parse native MSG pointer
                msg_ptr = int(message)
                msg = wintypes.MSG.from_address(msg_ptr)
                if msg.message == WM_HOTKEY and msg.wParam == AMANE_GLOBAL_HOTKEY_ID:
                    logger.debug("Global shortcut Alt + A triggered.")
                    self.activated.emit()
                    return True, 0
            except Exception as exc:
                logger.debug("Error processing native hotkey event: %s", exc)

        return super().nativeEvent(event_type, message)

    def unregister(self) -> None:
        """Unregister hotkey from Windows."""
        if sys.platform == "win32" and self._is_registered:
            try:
                import ctypes

                hwnd = int(self.winId())
                ctypes.windll.user32.UnregisterHotKey(hwnd, AMANE_GLOBAL_HOTKEY_ID)
                self._is_registered = False
                logger.info("Unregistered global shortcut Alt + A.")
            except Exception as exc:
                logger.warning("Failed to unregister hotkey: %s", exc)

    def closeEvent(self, event: Any) -> None:
        self.unregister()
        super().closeEvent(event)
