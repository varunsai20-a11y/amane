"""Amane Desktop Companion module.

Windows-first, local-first floating companion UI powered by PySide6.
"""

from __future__ import annotations

import sys

# On Windows, preload System32 icuuc.dll before any PySide6/Qt module is imported
# to avoid conflicts with mismatched ICU libraries in conda/pixi environments.
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass
