"""Base Character Renderer Interface for Amane Desktop Companion.

Defines the contract for all character rendering backends:
- PlaceholderCharacterRenderer (procedural vector anime avatar)
- OriginalImageRenderer (exact imported image preservation renderer)
- Future Live2DCharacterRenderer (Cubism SDK rigged model)
"""

from __future__ import annotations

import ctypes
import os
import sys
from enum import Enum

# Preload ICU on Windows to prevent DLL collisions with Qt
if sys.platform == "win32":
    try:
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from amane.desktop.themes import DARK_PALETTE, ThemePalette


class CharacterState(str, Enum):
    """Observable operational states for Amane's desktop companion avatar."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    HAPPY = "HAPPY"
    ERROR = "ERROR"


class BaseCharacterRenderer(QWidget):
    """Abstract rendering base class for companion avatar backends.

    Enables swapping between the procedural placeholder renderer, imported original
    image artwork, and future Live2D model backends without rewriting the companion window.
    """

    state_changed = Signal(CharacterState)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: CharacterState = CharacterState.IDLE
        self._reduced_motion: bool = False
        self._palette: ThemePalette = DARK_PALETTE

    @property
    def current_state(self) -> CharacterState:
        """Current operational/emotional character state."""
        return self._state

    @property
    def is_placeholder(self) -> bool:
        """Return True if this renderer is a procedural placeholder."""
        return True

    @property
    def is_original_image(self) -> bool:
        """Return True if this renderer is displaying an imported original image."""
        return False

    def set_state(self, state: CharacterState) -> None:
        """Update character state and trigger visual refresh."""
        if self._state != state:
            self._state = state
            self.state_changed.emit(state)
            self.update()

    def set_reduced_motion(self, reduced: bool) -> None:
        """Enable or disable motion effects."""
        self._reduced_motion = reduced
        self.update()

    def set_theme(self, palette: ThemePalette) -> None:
        """Apply theme color palette to renderer."""
        self._palette = palette
        self.update()
