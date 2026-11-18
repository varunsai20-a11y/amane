"""Amane Avatar Appearance Subsystem.

Provides custom character appearance management, original image preservation,
profile library persistence, and renderer coordination for the Windows desktop companion.
"""

from __future__ import annotations

import ctypes
import sys

# Preload ICU on Windows to prevent DLL symbol collisions with PySide6
if sys.platform == "win32":
    try:
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.importer import (
    AvatarImporter,
    AvatarImportError,
    CorruptedImageError,
    UnsupportedFormatError,
)
from amane.avatar.library import AvatarLibrary
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer

__all__ = [
    "AvatarImporter",
    "AvatarImportError",
    "AvatarLibrary",
    "AvatarManager",
    "BaseCharacterRenderer",
    "CharacterProfile",
    "CharacterState",
    "CorruptedImageError",
    "OriginalImageRenderer",
    "UnsupportedFormatError",
]
