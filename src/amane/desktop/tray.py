"""Windows System Tray Icon and Context Menu for Amane Desktop Companion."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QMessageBox, QMenu, QSystemTrayIcon, QWidget

from amane.desktop.settings import CompanionSettings

logger = logging.getLogger(__name__)


def create_procedural_tray_icon() -> QIcon:
    """Generate high-DPI vector icon representing Amane's silver hair and cyan aura."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)

    # Cyan energy halo
    grad = QRadialGradient(QPointF(size / 2, size / 2), size * 0.45)
    grad.setColorAt(0.0, QColor(0, 180, 216, 230))
    grad.setColorAt(0.7, QColor(0, 119, 182, 120))
    grad.setColorAt(1.0, QColor(0, 119, 182, 0))

    painter.setBrush(QBrush(grad))
    painter.setPen(Qt.NoPen)
    painter.drawEllipse(QRectF(size * 0.05, size * 0.05, size * 0.9, size * 0.9))

    # Stylized silver hair silhouette (Amane canonical bangs)
    hair_path = QPainterPath()
    hair_path.moveTo(size * 0.20, size * 0.70)
    hair_path.cubicTo(size * 0.15, size * 0.35, size * 0.30, size * 0.20, size * 0.50, size * 0.20)
    hair_path.cubicTo(size * 0.70, size * 0.20, size * 0.85, size * 0.35, size * 0.80, size * 0.70)
    hair_path.lineTo(size * 0.65, size * 0.50)
    hair_path.lineTo(size * 0.50, size * 0.38)
    hair_path.lineTo(size * 0.35, size * 0.50)
    hair_path.closeSubpath()

    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(QColor(240, 245, 255)))
    painter.drawPath(hair_path)

    # Electric blue center gem
    painter.setBrush(QBrush(QColor(0, 220, 255)))
    painter.drawEllipse(QPointF(size * 0.50, size * 0.62), 4, 4)

    painter.end()
    return QIcon(pixmap)


class CompanionTrayManager(QObject):
    """Manages the Windows taskbar system tray icon and menu."""

    show_companion_requested = Signal()
    hide_companion_requested = Signal()
    toggle_overlay_requested = Signal()
    theme_change_requested = Signal(str)
    size_change_requested = Signal(str)
    voice_language_changed = Signal(str)
    reduced_motion_toggled = Signal(bool)
    appearance_dialog_requested = Signal()
    voice_settings_requested = Signal()
    test_renderer_toggled = Signal(bool)
    character_renderer_toggled = Signal(bool)
    exit_requested = Signal()

    def __init__(
        self,
        settings: CompanionSettings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._parent = parent
        self._lang_actions: dict[str, QAction] = {}
        self.tray_icon = QSystemTrayIcon(parent)
        self.tray_icon.setIcon(create_procedural_tray_icon())
        self.tray_icon.setToolTip("Amane Desktop Companion (Alt+A)")

        self._menu = QMenu()
        self._submenus: list[QMenu] = []
        self._init_menu()
        self.tray_icon.setContextMenu(self._menu)

        self.tray_icon.activated.connect(self._on_tray_activated)

    def _add_submenu(self, title: str) -> QMenu:
        submenu = QMenu(title, self._menu)
        self._submenus.append(submenu)
        self._menu.addMenu(submenu)
        return submenu

    def _init_menu(self) -> None:
        """Construct tray context menu."""
        self._menu.setStyleSheet("""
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
                padding: 5px 22px 5px 22px;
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

        # 1. Show/Hide Companion
        self.show_act = self._menu.addAction("Show Companion")
        self.show_act.triggered.connect(lambda: self.show_companion_requested.emit())

        self.hide_act = self._menu.addAction("Hide Companion")
        self.hide_act.triggered.connect(lambda: self.hide_companion_requested.emit())

        # 2. Assistant Overlay (Alt+A)
        assistant_act = self._menu.addAction("Open Assistant (Alt+A)")
        assistant_act.triggered.connect(lambda: self.toggle_overlay_requested.emit())

        self._menu.addSeparator()

        # 3. Appearance Settings
        appear_act = self._menu.addAction("Appearance Settings...")
        self.test_renderer_act = self._menu.addAction("Experimental 3D Test Mesh")
        self.test_renderer_act.setCheckable(True)
        self.test_renderer_act.triggered.connect(
            lambda: self.test_renderer_toggled.emit(self.test_renderer_act.isChecked())
        )
        self.character_renderer_act = self._menu.addAction("Experimental 3D Character")
        self.character_renderer_act.setCheckable(True)
        self.character_renderer_act.triggered.connect(
            lambda: self.character_renderer_toggled.emit(self.character_renderer_act.isChecked())
        )
        appear_act.triggered.connect(lambda: self.appearance_dialog_requested.emit())

        self._menu.addSeparator()

        # 4. Theme submenu
        theme_menu = self._add_submenu("Theme")
        for t in ("System", "Dark", "Light"):
            act = theme_menu.addAction(t)
            act.triggered.connect(lambda checked=False, name=t.lower(): self.theme_change_requested.emit(name))

        # 5. Size submenu
        size_menu = self._add_submenu("Companion Size")
        for s in ("Small", "Medium", "Large"):
            act = size_menu.addAction(s)
            act.triggered.connect(lambda checked=False, sz=s.lower(): self.size_change_requested.emit(sz))

        self._menu.addAction("Voice & Subtitle Settings…", self.voice_settings_requested.emit)

        # 6. Voice Language submenu
        lang_menu = self._add_submenu("Response Language")
        self._lang_actions = {}
        for code, label in [("ja", "Japanese"), ("en", "English")]:
            act = lang_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(self._settings.conversation_mode == code)
            act.triggered.connect(lambda checked=False, c=code: self.voice_language_changed.emit(c))
            self._lang_actions[code] = act

        # 7. Reduced Motion
        self.motion_act = self._menu.addAction("Reduced Motion")
        self.motion_act.setCheckable(True)
        self.motion_act.setChecked(self._settings.reduced_motion)
        self.motion_act.toggled.connect(lambda checked: self.reduced_motion_toggled.emit(checked))

        self._menu.addSeparator()

        # 8. About
        about_act = self._menu.addAction("About Amane Companion")
        about_act.triggered.connect(self._show_about)

        self._menu.addSeparator()

        # 9. Exit
        exit_act = self._menu.addAction("Exit Amane")
        exit_act.triggered.connect(lambda: self.exit_requested.emit())

    def set_voice_language(self, lang: str) -> None:
        """Update check marks in Voice Language submenu."""
        target = lang.lower()
        for code, act in self._lang_actions.items():
            act.setChecked(code == target)

    def update_visibility_state(self, visible: bool) -> None:
        """Update toggle menu items based on companion visibility."""
        self.show_act.setVisible(not visible)
        self.hide_act.setVisible(visible)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        """Handle single/double click on system tray icon."""
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.toggle_overlay_requested.emit()

    def _show_about(self) -> None:
        """Display companion identity information."""
        QMessageBox.information(
            self._parent,
            "About Amane Companion",
            "Amane Desktop Companion (天音)\n"
            "Version 1.0 — Checkpoint 2B.1\n\n"
            "Personal AI Desktop Assistant for Windows 11.\n"
            "Featuring custom anime character appearance with original image fidelity,\n"
            "bilingual voice interaction (Japanese/English), and native global shortcut (Alt + A).",
        )

    def show(self) -> None:
        """Display system tray icon."""
        self.tray_icon.show()

    def cleanup(self) -> None:
        """Hide tray icon before exit."""
        self.tray_icon.hide()

    def hide(self) -> None:
        """Hide tray icon before exit (alias for cleanup)."""
        self.cleanup()
