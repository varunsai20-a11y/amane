"""Desktop Companion Window Manager (Checkpoint 2B, 2C).

Coordinates the CompanionWindow, InteractionOverlay, SystemTray, GlobalHotkeys,
Settings, AvatarManager appearance system, and the DesktopBackendBridge.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, QPoint, QRect, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import CharacterState
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.settings import CompanionSettings
from amane.desktop.shortcuts import GlobalShortcutManager
from amane.desktop.themes import resolve_theme
from amane.desktop.tray import CompanionTrayManager

logger = logging.getLogger(__name__)


class WindowManager(QObject):
    """Central controller coordinating companion presentation and live AI interactions."""

    def __init__(
        self,
        settings: CompanionSettings | None = None,
        avatar_manager: AvatarManager | None = None,
        backend_bridge: DesktopBackendBridge | None = None,
    ) -> None:
        super().__init__()
        self.settings: CompanionSettings = settings or CompanionSettings.load()
        self.palette = resolve_theme(self.settings.theme)

        # 0. Character Avatar Appearance Manager
        self.avatar_manager: AvatarManager = avatar_manager or AvatarManager()
        if self.settings.active_avatar_id is not None:
            self.avatar_manager.set_active_profile(self.settings.active_avatar_id)
        else:
            active = self.avatar_manager.get_active_profile()
            if active is not None:
                self.settings.active_avatar_id = active.profile_id

        # 1. Companion Window
        initial_renderer = self.avatar_manager.create_active_renderer()
        self.companion = CompanionWindow(self.settings, renderer=initial_renderer)
        self.companion.set_palette_theme(self.palette)

        # 2. Assistant Interaction Overlay
        self.overlay = InteractionOverlay()
        self.overlay.apply_theme(self.palette)

        # 3. System Tray
        self.tray = CompanionTrayManager(self.settings)

        # 4. Global Shortcut (Alt + A)
        self.shortcuts = GlobalShortcutManager(callback=self.on_global_hotkey)

        # 5. Desktop Backend Bridge (AI, Voice, Subtitles, Agent)
        self.backend_bridge: DesktopBackendBridge = backend_bridge or DesktopBackendBridge()

        self._connect_signals()
        self._initial_positioning()

        # Synchronize initial conversation mode across UI and backend
        init_mode = getattr(self.settings, "conversation_mode", "en")
        self.set_conversation_mode(init_mode)

    def _connect_signals(self) -> None:
        """Wire up cross-component signals and state synchronization."""
        # Companion window events
        self.companion.clicked.connect(self.toggle_overlay)
        self.companion.position_changed.connect(self._on_companion_moved)
        self.companion.state_change_requested.connect(self.set_state)
        self.companion.theme_change_requested.connect(self.set_theme)
        self.companion.size_change_requested.connect(self.set_companion_size)
        self.companion.reduced_motion_toggled.connect(self.set_reduced_motion)
        self.companion.appearance_dialog_requested.connect(self.open_appearance_dialog)
        self.companion.hide_requested.connect(self.hide_companion)
        self.companion.exit_requested.connect(self.shutdown)

        # Overlay UI events
        self.overlay.close_requested.connect(self.hide_overlay)
        self.overlay.theme_toggle_requested.connect(self.toggle_theme)
        self.overlay.state_change_requested.connect(self.set_state)
        self.overlay.prompt_submitted.connect(self._on_prompt_submitted)
        self.overlay.mic_clicked.connect(self._on_mic_clicked)
        self.overlay.stop_clicked.connect(self._on_stop_clicked)
        self.overlay.authorization_resolved.connect(self.backend_bridge.resolve_authorization)
        self.overlay.language_change_requested.connect(self.set_conversation_mode)

        # Tray events
        self.tray.show_companion_requested.connect(self.show_companion)
        self.tray.hide_companion_requested.connect(self.hide_companion)
        self.tray.toggle_overlay_requested.connect(self.on_global_hotkey)
        self.tray.appearance_dialog_requested.connect(self.open_appearance_dialog)
        self.tray.theme_change_requested.connect(self.set_theme)
        self.tray.size_change_requested.connect(self.set_companion_size)
        self.tray.voice_language_changed.connect(self.set_conversation_mode)
        self.tray.reduced_motion_toggled.connect(self.set_reduced_motion)
        self.tray.exit_requested.connect(self.shutdown)

        # Avatar manager events
        self.avatar_manager.active_avatar_changed.connect(self._on_active_avatar_changed)

        # Backend bridge live events
        self.backend_bridge.state_changed.connect(self.set_state)
        self.backend_bridge.message_received.connect(self._on_backend_message)
        self.backend_bridge.speech_started.connect(self.overlay.display_subtitles)
        self.backend_bridge.speech_finished.connect(self.overlay.clear_subtitles)
        self.backend_bridge.task_progress.connect(self.overlay.show_task_progress)
        self.backend_bridge.authorization_requested.connect(self.overlay.show_authorization_request)
        self.backend_bridge.recording_started.connect(lambda: self.overlay.set_recording_state(True))
        self.backend_bridge.recording_stopped.connect(lambda d: self.overlay.set_recording_state(False))
        self.backend_bridge.conversation_mode_changed.connect(self._on_backend_conversation_mode_changed)
        self.backend_bridge.voice_language_changed.connect(self._on_backend_voice_language_changed)
        self.backend_bridge.error_occurred.connect(self._on_backend_error)

    def _initial_positioning(self) -> None:
        """Position companion on desktop avoiding screen obstructions."""
        screen = QGuiApplication.primaryScreen()
        if not screen:
            return

        geom = screen.availableGeometry()
        w, h = self.settings.dimensions

        if self.settings.window_x is not None and self.settings.window_y is not None:
            x = max(geom.left(), min(self.settings.window_x, geom.right() - w))
            y = max(geom.top(), min(self.settings.window_y, geom.bottom() - h))
        else:
            # Default to bottom right with 24px margins
            x = geom.right() - w - 24
            y = geom.bottom() - h - 24

        self.companion.setGeometry(x, y, w, h)

    def show(self) -> None:
        """Display desktop companion and initialize system tray."""
        self.companion.show()
        self.companion.raise_()
        self.tray.show()
        self.shortcuts.register()

    def start(self) -> None:
        """Alias for show() for backward compatibility."""
        self.show()

    def show_companion(self) -> None:
        """Make companion window visible."""
        self.settings.companion_visible = True
        self.companion.show()
        self.companion.raise_()
        self.settings.save()

    def hide_companion(self) -> None:
        """Hide companion window and collapse overlay."""
        self.overlay.collapse(animate=False)
        self.companion.hide()
        self.settings.companion_visible = False
        self.settings.save()

    def toggle_overlay(self) -> None:
        """Toggle assistant interaction overlay with animated expand/collapse."""
        if self.overlay.is_expanded:
            self.overlay.collapse(animate=not self.settings.reduced_motion)
        else:
            screen = self.companion.screen() or QGuiApplication.primaryScreen()
            screen_rect = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
            self.overlay.expand_from(
                self.companion.geometry(),
                screen_rect,
                animate=not self.settings.reduced_motion,
            )

    def hide_overlay(self) -> None:
        """Collapse and hide assistant interaction overlay."""
        self.overlay.collapse(animate=not self.settings.reduced_motion)

    def on_global_hotkey(self) -> None:
        """Handle Alt+A global activation."""
        if not self.companion.isVisible():
            self.show_companion()
        self.toggle_overlay()

    def set_state(self, state: CharacterState) -> None:
        """Update companion character state and UI status badge."""
        self.companion.set_state(state)
        self.overlay.set_status_pill(state)

    def set_theme(self, theme_name: str) -> None:
        """Update color theme across all widgets."""
        self.settings.theme = theme_name.lower()
        self.palette = resolve_theme(self.settings.theme)
        self.companion.set_palette_theme(self.palette)
        self.overlay.apply_theme(self.palette)
        self.settings.save()

    def toggle_theme(self) -> None:
        """Toggle between dark and light themes."""
        new_theme = "light" if self.settings.theme == "dark" else "dark"
        self.set_theme(new_theme)

    def set_companion_size(self, size_name: str) -> None:
        """Update companion size."""
        self.settings.companion_size = size_name.lower()
        w, h = self.settings.dimensions
        self.companion.setFixedSize(w, h)
        self.settings.save()

    def set_reduced_motion(self, reduced: bool) -> None:
        """Update reduced motion mode."""
        self.settings.reduced_motion = reduced
        self.companion.set_reduced_motion(reduced)
        self.settings.save()

    def set_conversation_mode(self, mode: str) -> None:
        """Update conversation mode preference ('en' or 'ja') and synchronize components."""
        clean = "ja" if str(mode).lower() == "ja" else "en"
        self.settings.conversation_mode = clean
        self.settings.voice_language = clean
        self.settings.save()
        self.backend_bridge.set_conversation_mode(clean)
        self.overlay.set_conversation_mode_ui(clean)
        if hasattr(self.tray, "set_voice_language"):
            self.tray.set_voice_language(clean)

    def _on_backend_conversation_mode_changed(self, mode: str) -> None:
        """Handle conversation mode change emitted by backend."""
        clean = "ja" if str(mode).lower() == "ja" else "en"
        self.settings.conversation_mode = clean
        self.settings.voice_language = clean
        self.settings.save()
        self.overlay.set_conversation_mode_ui(clean)
        if hasattr(self.tray, "set_voice_language"):
            self.tray.set_voice_language(clean)

    def set_voice_language(self, lang: str) -> None:
        """Update voice recognition language / conversation mode preference (alias)."""
        self.set_conversation_mode(lang)

    def _on_backend_voice_language_changed(self, lang: str) -> None:
        """Handle voice language change emitted by backend (alias)."""
        self._on_backend_conversation_mode_changed(lang)

    def _on_companion_moved(self, x: int, y: int) -> None:
        """Save companion window position to settings on drag completion."""
        self.settings.window_x = x
        self.settings.window_y = y
        self.settings.save()

    def open_appearance_dialog(self) -> None:
        """Open the interactive Character Appearance Customizer dialog."""
        from amane.desktop.appearance_dialog import AppearanceSettingsDialog

        dialog = AppearanceSettingsDialog(
            avatar_manager=self.avatar_manager,
            settings=self.settings,
            palette=self.palette,
            parent=self.companion,
        )
        dialog.appearance_changed.connect(self._on_active_avatar_changed)
        dialog.exec()

    def _on_active_avatar_changed(self, profile: CharacterProfile) -> None:
        """Handle avatar customization update by rebuilding renderer."""
        logger.info("Active character avatar changed to: %s", profile.name)
        self.settings.active_avatar_id = profile.profile_id
        self.settings.save()
        new_renderer = self.avatar_manager.create_active_renderer()
        self.companion.set_renderer(new_renderer)

    def _on_prompt_submitted(self, prompt: str) -> None:
        """Handle text message submission from overlay."""
        self.backend_bridge.submit_text_prompt(prompt)

    def _on_mic_clicked(self) -> None:
        """Handle microphone push-to-talk toggle."""
        if self.backend_bridge.is_recording:
            self.backend_bridge.stop_voice_recording()
        else:
            self.backend_bridge.start_voice_recording()

    def _on_stop_clicked(self) -> None:
        """Handle emergency stop button click."""
        self.backend_bridge.stop()
        self.overlay.hide_task_progress()
        self.overlay.hide_authorization_request()
        self.overlay.clear_subtitles()

    def _on_backend_message(self, role: str, content: str) -> None:
        """Display message received from backend in overlay transcript."""
        if role.lower() == "assistant":
            self.overlay.hide_task_progress()
        self.overlay.append_message(role, content)

    def _on_backend_error(self, err_msg: str) -> None:
        """Handle backend error notification."""
        self.overlay.hide_task_progress()
        self.set_state(CharacterState.ERROR)

    def shutdown(self) -> None:
        """Gracefully release desktop resources, unregister hotkeys, and exit."""
        logger.info("Shutting down Amane Desktop Companion.")
        self.backend_bridge.shutdown()
        self.shortcuts.unregister()
        self.tray.hide()
        self.companion.close()
        self.overlay.close()
        app = QApplication.instance()
        if app:
            app.quit()
