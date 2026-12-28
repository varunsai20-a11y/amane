"""Amane Avatar Appearance Subsystem.

Provides custom character appearance management, original image preservation,
profile library persistence, and renderer coordination for the Windows desktop companion.
"""

from __future__ import annotations

import ctypes
from importlib import import_module
import sys

# Preload ICU on Windows to prevent DLL symbol collisions with PySide6
if sys.platform == "win32":
    try:
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

_EXPORTS = {
    "AvatarImporter": ".importer",
    "AvatarImportError": ".importer",
    "AvatarLibrary": ".library",
    "AvatarManager": ".manager",
    "BaseCharacterRenderer": ".renderers.base",
    "CharacterProfile": ".character_profile",
    "CharacterState": ".renderers.base",
    "CorruptedImageError": ".importer",
    "OriginalImageRenderer": ".renderers.original_image_renderer",
    "UnsupportedFormatError": ".importer",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"{__name__!r} has no attribute {name!r}")
    exported = getattr(import_module(module, __name__), name)
    globals()[name] = exported
    return exported


def __dir__():
    return sorted(set(globals()) | set(__all__))
