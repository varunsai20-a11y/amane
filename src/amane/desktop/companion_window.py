"""Floating Companion Window for Amane Desktop Companion.

Implements a frameless, transparent, draggable, always-on-top floating avatar window.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QAction, QContextMenuEvent, QCursor, QGuiApplication, QMouseEvent
from PySide6.QtWidgets import QMenu, QVBoxLayout, QWidget

from amane.avatar.renderers.base import (
    BaseCharacterRenderer,
    CharacterState,
)
from amane.desktop.character_renderer import PlaceholderCharacterRenderer
from amane.desktop.settings import CompanionSettings
from amane.desktop.themes import DARK_PALETTE, ThemePalette

logger = logging.getLogger(__name__)


class CompanionWindow(QWidget):
    """Floating transparent character window for Amane Desktop Companion.

    Features:
    - Frameless, translucent background.
    - Always-on-top desktop presence.
    - Draggable positioning with smooth boundary clamping.
    - Click vs drag disambiguation (clicking toggles interaction overlay).
    - Comprehensive right-click context menu (appearance, state, themes, size, motion, quit).
    - Hot-swappable renderer backends (procedural vs imported original image).
    """

    clicked = Signal()
    position_changed = Signal(int, int)
    state_change_requested = Signal(CharacterState)
    theme_change_requested = Signal(str)
    size_change_requested = Signal(str)
    reduced_motion_toggled = Signal(bool)
    appearance_dialog_requested = Signal()
    hide_requested = Signal()
    exit_requested = Signal()

    def __init__(
        self,
        settings: CompanionSettings,
        renderer: BaseCharacterRenderer | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("companionWindow")
        self._settings = settings
        self.renderer_menu_actions: tuple[QAction, ...] = ()
        self._current_palette: ThemePalette = DARK_PALETTE

        # Window flags: Frameless, transparent, always-on-top, tool window (avoids taskbar clutter)
        flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SubWindow | Qt.Tool
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        # Drag state tracking
        self._is_dragging: bool = False
        self._drag_start_pos: QPoint = QPoint()
        self._drag_window_pos: QPoint = QPoint()
        self._has_dragged_significantly: bool = False

        # Character renderer component
        self.renderer: BaseCharacterRenderer = renderer or PlaceholderCharacterRenderer(self)
        self.renderer.set_reduced_motion(self._settings.reduced_motion)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self.renderer)

        self._apply_size(self._settings.companion_size)
        self.setCursor(QCursor(Qt.PointingHandCursor))

    def _apply_size(self, size_name: str) -> None:
        """Apply configured dimensions to window."""
        w, h = self._settings.dimensions
        self.set_profile_size(w, h)

    def set_profile_size(self, width: int, height: int) -> None:
        screen = self.screen()
        if screen and QGuiApplication.platformName().startswith("wayland"):
            area = screen.availableGeometry()
            factor = min(1.0, max(64, area.width() - 24) / width,
                         max(64, area.height() - 24) / height)
            width, height = round(width * factor), round(height * factor)
        self.setFixedSize(width, height)

    def set_palette_theme(self, palette: ThemePalette) -> None:
        """Propagate theme palette to character renderer."""
        self._current_palette = palette
        self.renderer.set_theme(palette)

    def set_character_state(self, state: CharacterState) -> None:
        """Set current emotional / operational state of character."""
        self.renderer.set_state(state)

    def set_state(self, state: CharacterState) -> None:
        """Alias for set_character_state for backward compatibility."""
        self.set_character_state(state)

    def set_reduced_motion(self, reduced: bool) -> None:
        """Enable or disable reduced motion mode."""
        self._settings.reduced_motion = reduced
        self.renderer.set_reduced_motion(reduced)

    def set_renderer(self, new_renderer: BaseCharacterRenderer, *, keep_previous: bool = False) -> None:
        """Hot-swap the active character renderer in real-time."""
        current_state = self.renderer.current_state

        self._layout.removeWidget(self.renderer)
        self.renderer.hide()
        if not keep_previous:
            self.renderer.deleteLater()

        self.renderer = new_renderer
        self.renderer.setParent(self)
        self.renderer.set_reduced_motion(self._settings.reduced_motion)
        self.renderer.set_state(current_state)
        self.renderer.set_theme(self._current_palette)

        self._layout.addWidget(self.renderer)
        self.renderer.show()
        self.update()

    # -------------------------------------------------------------------------
    # Mouse Drag & Click Handling
    # -------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Initiate drag tracking on left click."""
        if event.button() == Qt.LeftButton:
            self._is_dragging = True
            self._has_dragged_significantly = False
            self._drag_start_pos = event.globalPosition().toPoint()
            self._drag_window_pos = self.frameGeometry().topLeft()
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update window position during drag with screen boundary clamping."""
        if self._is_dragging:
            delta = event.globalPosition().toPoint() - self._drag_start_pos
            if delta.manhattanLength() > 5:
                self._has_dragged_significantly = True

            if QGuiApplication.platformName().startswith("wayland"):
                # Only the compositor can move a top-level Wayland surface.
                # Initiate the move while the original pointer grab is active.
                handle = self.windowHandle()
                if self._has_dragged_significantly and handle is not None and handle.startSystemMove():
                    self._is_dragging = False
                    self.setCursor(QCursor(Qt.PointingHandCursor))
                event.accept()
                return

            new_pos = self._drag_window_pos + delta
            clamped_pos = self._clamp_to_screen(new_pos)
            self.move(clamped_pos)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """End drag or emit clicked signal if user clicked without dragging."""
        if event.button() == Qt.LeftButton and self._is_dragging:
            self._is_dragging = False
            self.setCursor(QCursor(Qt.PointingHandCursor))

            if self._has_dragged_significantly:
                if not QGuiApplication.platformName().startswith("wayland"):
                    pos = self.pos()
                    self.position_changed.emit(pos.x(), pos.y())
            else:
                # Single click on character -> toggle assistant overlay
                self.clicked.emit()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _clamp_to_screen(self, target_pos: QPoint) -> QPoint:
        """Ensure companion remains visible within current screen workspace."""
        screen = QGuiApplication.screenAt(target_pos) or QGuiApplication.primaryScreen()
        if not screen:
            return target_pos

        geo = screen.availableGeometry()
        x = max(geo.left(), min(target_pos.x(), geo.right() - self.width()))
        y = max(geo.top(), min(target_pos.y(), geo.bottom() - self.height()))
        return QPoint(x, y)

    # -------------------------------------------------------------------------
    # Context Menu (Right Click)
    # -------------------------------------------------------------------------

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """Display companion control menu on right-click."""
        menu = self._create_context_menu()
        try:
            menu.exec(event.globalPos())
        finally:
            menu.deleteLater()

    def _create_context_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #1C2541;
                color: #FFFFFF;
                border: 1px solid rgba(72, 202, 228, 0.35);
                border-radius: 8px;
                padding: 6px;
                font-family: 'Segoe UI', sans-serif;
                font-size: 12px;
            }
            QMenu::item {
                padding: 5px 20px 5px 20px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #00B4D8;
                color: #FFFFFF;
            }
            QMenu::separator {
                height: 1px;
                background-color: rgba(72, 202, 228, 0.2);
                margin: 4px 8px;
            }
        """)

        # 1. State submenu
        state_menu = menu.addMenu("Character State")
        for state in CharacterState:
            action = state_menu.addAction(state.value.capitalize())
            action.triggered.connect(lambda checked=False, s=state: self.state_change_requested.emit(s))

        # 2. Theme submenu
        theme_menu = menu.addMenu("Theme")
        for theme_name in ("System", "Dark", "Light"):
            action = theme_menu.addAction(theme_name)
            action.triggered.connect(lambda checked=False, t=theme_name.lower(): self.theme_change_requested.emit(t))

        # 3. Companion Size submenu
        size_menu = menu.addMenu("Companion Size")
        for sz in ("Small", "Medium", "Large"):
            action = size_menu.addAction(sz)
            action.triggered.connect(lambda checked=False, s=sz.lower(): self.size_change_requested.emit(s))

        # 4. Reduced Motion toggle
        motion_act = menu.addAction("Reduced Motion")
        motion_act.setCheckable(True)
        motion_act.setChecked(self._settings.reduced_motion)
        motion_act.toggled.connect(self.reduced_motion_toggled.emit)

        menu.addSeparator()

        # 5. Appearance Settings
        appear_act = menu.addAction("Appearance Settings...")
        appear_act.triggered.connect(self.appearance_dialog_requested.emit)

        if self.renderer_menu_actions:
            renderer_menu = menu.addMenu("Renderer")
            for source in self.renderer_menu_actions:
                action = renderer_menu.addAction(source.text())
                action.setCheckable(True)
                action.setChecked(source.isChecked())
                source.toggled.connect(action.setChecked)
                action.triggered.connect(source.trigger)
                action.triggered.connect(lambda _checked, source=source, action=action:
                                         action.setChecked(source.isChecked()))

        menu.addSeparator()

        # 6. Assistant overlay toggle
        overlay_act = menu.addAction("Open Assistant (Alt+A)")
        overlay_act.triggered.connect(self.clicked.emit)

        # 7. Hide companion
        hide_act = menu.addAction("Hide Companion")
        hide_act.triggered.connect(self.hide_requested.emit)

        menu.addSeparator()

        # 8. Quit
        exit_act = menu.addAction("Exit Amane")
        exit_act.triggered.connect(self.exit_requested.emit)

        return menu
