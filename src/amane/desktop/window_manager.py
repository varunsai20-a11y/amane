"""Desktop Companion Window Manager (Checkpoint 2B, 2C).

Coordinates the CompanionWindow, InteractionOverlay, SystemTray, GlobalHotkeys,
Settings, AvatarManager appearance system, and the DesktopBackendBridge.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

from PySide6.QtCore import QObject, QPoint, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.character_store import SEED_ID
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import CharacterState
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.settings import CompanionSettings, animation_preferences
from amane.desktop.shortcuts import GlobalShortcutManager
from amane.desktop.themes import resolve_theme
from amane.desktop.tray import CompanionTrayManager

logger = logging.getLogger(__name__)


class WindowManager(QObject):
    """Central controller coordinating companion presentation and live AI interactions."""
    character_selection_changed = Signal()
    character_activation_failed = Signal(str)
    animation_preferences_changed = Signal()

    def __init__(
        self,
        settings: CompanionSettings | None = None,
        avatar_manager: AvatarManager | None = None,
        backend_bridge: DesktopBackendBridge | None = None,
    ) -> None:
        super().__init__()
        self.settings: CompanionSettings = settings or CompanionSettings.load()
        self.palette = resolve_theme(self.settings.theme)
        self._test_renderer = None
        self._pending_character = None
        self._requested_character_id = None
        self._loaded_character_id = None
        self._loaded_character_checksum = None
        self._loading_character_checksum = None
        self.active_character_id = None
        self._requested_renderer_mode = None
        self._active_renderer_mode = None
        self._previous_renderer = None
        self._shutting_down = False
        self._kwin_layout = None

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
        self.companion.renderer_menu_actions = (
            self.tray.test_renderer_act,
            self.tray.character_renderer_act,
        )

        # 4. Global Shortcut (Alt + A)
        self.shortcuts = GlobalShortcutManager(callback=self.on_global_hotkey)

        # 5. Desktop Backend Bridge (AI, Voice, Subtitles, Agent)
        self.backend_bridge: DesktopBackendBridge = backend_bridge or DesktopBackendBridge()
        self._speech_timer = QTimer(self)
        self._speech_timer.setInterval(33)
        self._speech_timer.timeout.connect(self._update_speech)
        self._speech_host = None
        self._speech_identity = None
        self._speech_muted = False

        self._connect_signals()
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._dispose_renderer_for_exit)
        self._initial_positioning()

        # Synchronize initial conversation mode across UI and backend
        init_mode = getattr(self.settings, "conversation_mode", "en")
        self.overlay.set_conversation_mode_ui(init_mode)
        self.tray.set_voice_language(init_mode)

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
        self.tray.voice_settings_requested.connect(self._open_voice_settings)
        self.tray.appearance_dialog_requested.connect(self.open_appearance_dialog)
        self.tray.test_renderer_toggled.connect(
            lambda enabled: self.set_test_renderer(enabled and self._requested_renderer_mode != "mesh")
        )
        self.tray.character_renderer_toggled.connect(
            lambda enabled: self.set_character_renderer(enabled and self._requested_renderer_mode != "vrm")
        )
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
        self._apply_subtitle_settings()
        self.backend_bridge.speech_started.connect(self.overlay.display_subtitles)
        self.backend_bridge.speech_finished.connect(self.overlay.clear_subtitles)
        self.backend_bridge.speech_clock_started.connect(self._speech_timer.start)
        self.backend_bridge.speech_finished.connect(self._update_speech)
        self.backend_bridge.task_progress.connect(self.overlay.show_task_progress)
        self.backend_bridge.authorization_requested.connect(self.overlay.show_authorization_request)
        self.backend_bridge.recording_started.connect(lambda: self.overlay.set_recording_state(True))
        self.backend_bridge.recording_stopped.connect(lambda d: self.overlay.set_recording_state(False))
        self.backend_bridge.conversation_mode_changed.connect(self._on_backend_conversation_mode_changed)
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
        self.tray.update_visibility_state(True)
        self.tray.show()
        self.shortcuts.register()

    def start(self) -> None:
        """Alias for show() for backward compatibility."""
        if QGuiApplication.platformName().startswith("wayland") and "KDE" in os.environ.get(
            "XDG_CURRENT_DESKTOP", ""
        ).upper():
            from amane.desktop.kwin_layout import KWinLayout

            layout = KWinLayout(self.companion, self.overlay)
            if layout.start():
                self._kwin_layout = layout
            else:
                logger.warning("KDE compositor placement is unavailable.")
        self.show()
        character_id = self.settings.default_character_id
        if character_id:
            QTimer.singleShot(0, lambda: self.activate_character(character_id)
                              if self.settings.default_character_id == character_id else None)

    def show_companion(self) -> None:
        """Make companion window visible."""
        self.settings.companion_visible = True
        self.tray.update_visibility_state(True)
        self.companion.show()
        self.companion.raise_()
        self.settings.save()

    def hide_companion(self) -> None:
        """Hide companion window and collapse overlay."""
        self.overlay.collapse(animate=False)
        self.companion.hide()
        self.settings.companion_visible = False
        self.tray.update_visibility_state(False)
        self.settings.save()

    def toggle_overlay(self) -> None:
        """Toggle assistant interaction overlay with animated expand/collapse."""
        animate = not self.settings.reduced_motion and not QGuiApplication.platformName().startswith("wayland")
        if self.overlay.is_expanded:
            self.overlay.collapse(animate=animate)
        else:
            screen = self.companion.screen() or QGuiApplication.primaryScreen()
            screen_rect = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
            self.overlay.expand_from(
                self.companion.geometry(),
                screen_rect,
                animate=animate,
                size=(self.settings.overlay_width, self.settings.overlay_height),
                compositor_placed=self._kwin_layout is not None,
            )

    def hide_overlay(self) -> None:
        """Collapse and hide assistant interaction overlay."""
        self.overlay.collapse(animate=not self.settings.reduced_motion)

    def on_global_hotkey(self) -> None:
        """Handle Alt+A global activation."""
        if not self.companion.isVisible():
            self.show_companion()
        self.toggle_overlay()

    @Slot(object)
    def set_state(self, state: CharacterState) -> None:
        """Update companion character state and UI status badge."""
        if self._shutting_down:
            return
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
        self.companion.set_profile_size(w, h)
        self.settings.save()

    def set_reduced_motion(self, reduced: bool) -> None:
        """Update reduced motion mode."""
        self.settings.reduced_motion = reduced
        self.companion.set_reduced_motion(reduced)
        self.settings.save()
        self.animation_preferences_changed.emit()

    def set_animation_preferences(self, options: dict) -> None:
        self.settings.animation = animation_preferences(options)
        if self._test_renderer is not None:
            self._test_renderer.set_animation_options(self.settings.animation)
        self.settings.save()
        self.animation_preferences_changed.emit()

    def set_conversation_mode(self, mode: str) -> None:
        """Update conversation mode preference ('en' or 'ja') and synchronize components."""
        clean = "ja" if str(mode).lower() == "ja" else "en"
        self.settings.conversation_mode = clean
        self.backend_bridge.set_conversation_mode(clean)
        self.overlay.set_conversation_mode_ui(clean)
        if hasattr(self.tray, "set_voice_language"):
            self.tray.set_voice_language(clean)

    def _on_backend_conversation_mode_changed(self, mode: str) -> None:
        """Handle conversation mode change emitted by backend."""
        clean = "ja" if str(mode).lower() == "ja" else "en"
        self.settings.conversation_mode = clean
        self.overlay.set_conversation_mode_ui(clean)
        if hasattr(self.tray, "set_voice_language"):
            self.tray.set_voice_language(clean)

    def set_voice_language(self, lang: str) -> None:
        """Update voice recognition language / conversation mode preference (alias)."""
        self.set_conversation_mode(lang)

    def _on_companion_moved(self, x: int, y: int) -> None:
        """Save companion window position to settings on drag completion."""
        self.settings.window_x = x
        self.settings.window_y = y
        self.settings.save()

    def open_appearance_dialog(self) -> None:
        """Open the interactive Character Appearance Customizer dialog."""
        from amane.desktop.appearance_dialog import AppearanceDialog

        dialog = AppearanceDialog(
            manager=self.avatar_manager,
            palette=self.palette,
            parent=self.companion,
        )
        from amane.desktop.character_library import CharacterLibrary
        from amane.desktop.animation_settings import AnimationSettings

        library = CharacterLibrary(self, dialog)
        dialog.add_character_library(library)
        dialog.add_animation_settings(AnimationSettings(self, dialog))
        # Also handle selecting the same 2D profile while a 3D mode is active.
        dialog.avatar_changed.connect(lambda _: self.set_test_renderer(False))
        dialog.restore_default_requested.connect(library.restore_default)
        try:
            dialog.exec()
        finally:
            library.finish_preview()
            dialog.deleteLater()

    def _on_active_avatar_changed(self, profile: CharacterProfile | None) -> None:
        """Handle avatar customization update by rebuilding renderer."""
        self.set_test_renderer(False)
        logger.info("Active character avatar changed to: %s", profile.name if profile else "default")
        self.settings.active_avatar_id = profile.profile_id if profile else None
        self.settings.save()
        new_renderer = self.avatar_manager.create_active_renderer()
        self.companion.set_renderer(new_renderer)

    @Slot(bool)
    def set_test_renderer(self, enabled: bool) -> None:
        """Opt into the test mesh for this session. Keep the active 2D widget as a fallback."""
        if self._shutting_down:
            return
        self._select_renderer("mesh" if enabled else None)

    @Slot(bool)
    def set_character_renderer(self, enabled: bool) -> None:
        if self._shutting_down:
            return
        self._sync_renderer_actions()
        if enabled:
            self.activate_character(SEED_ID)
        else:
            self._select_renderer(None)

    def activate_character(self, character_id: str) -> bool:
        if self._shutting_down:
            return False
        if self._test_renderer and self._test_renderer.can_reuse:
            self._test_renderer.cancel_replacement()
        self._requested_character_id = character_id
        self._pending_character = None
        if not (self._test_renderer and self._test_renderer.has_model
                and self._loaded_character_id == character_id):
            try:
                if character_id == SEED_ID:
                    self._pending_character = self.avatar_manager.load_experimental_character()
                else:
                    self._pending_character = self.avatar_manager.characters.load(character_id)
            except (OSError, ValueError) as exc:
                self._on_replacement_failed(str(exc))
                return False
            if (self._test_renderer and self._test_renderer.has_model
                    and self._pending_character.sha256 == self._loaded_character_checksum):
                self._loaded_character_id = character_id
                self._pending_character = None
        self._select_renderer("vrm")
        return True

    def preview_creator_model(self, model) -> bool:
        if self._shutting_down:
            return False
        if self._test_renderer and self._test_renderer.can_reuse:
            self._test_renderer.cancel_replacement()
        self._requested_character_id = "creator-preview"
        self._pending_character = model
        self._select_renderer("vrm")
        return True

    def _select_renderer(self, mode: str | None) -> None:
        self._requested_renderer_mode = mode
        renderer = self._test_renderer
        preserve = mode == "vrm" and self._active_renderer_mode == "vrm" and renderer.can_reuse
        if not preserve and self._previous_renderer is not None:
            previous, self._previous_renderer = self._previous_renderer, None
            self.companion.set_renderer(previous, keep_previous=True)
        if not preserve:
            self._active_renderer_mode = None
            self.active_character_id = None
        self._sync_renderer_actions()
        preview_evicted = False
        if mode != "vrm":
            self._pending_character = None
            self._requested_character_id = None
            if renderer is not None:
                renderer.cancel_replacement()
                if self._loaded_character_id == "creator-preview":
                    renderer.clear_model()
                    preview_evicted = True
                    self._loaded_character_id = None
                    self._loaded_character_checksum = None
        if mode is None:
            if renderer is not None and not renderer.can_reuse:
                self._remove_test_renderer(restore=True)
            elif renderer is not None and not renderer.has_model and not preview_evicted:
                renderer.clear_model()
            return
        if renderer is not None:
            if renderer.can_reuse:
                self._activate_requested_scene(renderer)
            return
        try:
            renderer = self.avatar_manager.create_test_renderer(self.companion)
            self._test_renderer = renderer
            renderer.set_animation_options(self.settings.animation)
            if self._kwin_layout is not None and hasattr(renderer, "set_window_title"):
                renderer.set_window_title(self._kwin_layout.avatar_title)
            renderer.ready.connect(self._on_test_renderer_ready, Qt.ConnectionType.QueuedConnection)
            renderer.model_ready.connect(self._on_character_ready)
            renderer.failed.connect(self._on_test_renderer_failed, Qt.ConnectionType.QueuedConnection)
            renderer.replacement_failed.connect(self._on_replacement_failed)
            if hasattr(renderer, "activated"):
                renderer.activated.connect(self.on_global_hotkey)
            renderer.start()
        except (ImportError, OSError, RuntimeError) as exc:
            self._show_test_renderer_failure(f"Could not start the 3D renderer: {exc}")

    @Slot()
    def _on_test_renderer_ready(self) -> None:
        renderer = self.sender()
        if (
            self._shutting_down or renderer is None or renderer is not self._test_renderer
            or getattr(renderer.phase, "name", None) != "READY"
        ):
            return
        self._activate_requested_scene(renderer)

    def _activate_requested_scene(self, renderer) -> None:
        if self._requested_renderer_mode == "mesh":
            if not renderer.has_model:
                renderer.clear_model()
            renderer.select_model_scene(False)
            self._show_test_renderer(renderer, "mesh")
        elif self._requested_renderer_mode == "vrm":
            if (self._pending_character is None and renderer.has_model
                    and self._loaded_character_id == self._requested_character_id):
                renderer.select_model_scene(True)
                if self.companion.renderer is not renderer:
                    self._show_test_renderer(renderer, "vrm")
                else:
                    self.active_character_id = self._loaded_character_id
                    self._sync_renderer_actions()
            elif self._pending_character is not None:
                model, self._pending_character = self._pending_character, None
                self._loading_character_checksum = model.sha256
                renderer.load_model(model, preserve=self._active_renderer_mode == "vrm")

    @Slot()
    def _on_character_ready(self) -> None:
        renderer = self.sender()
        if (
            not self._shutting_down and renderer is self._test_renderer and renderer.can_reuse
            and renderer.has_model and self._requested_renderer_mode == "vrm"
        ):
            self._loaded_character_id = self._requested_character_id
            self._loaded_character_checksum = self._loading_character_checksum
            if self.companion.renderer is renderer:
                self.active_character_id = self._loaded_character_id
                self._sync_renderer_actions()
            else:
                self._show_test_renderer(renderer, "vrm")

    @Slot(str)
    def _on_replacement_failed(self, reason: str) -> None:
        if self._active_renderer_mode is None and self._requested_renderer_mode == "vrm":
            self._select_renderer(None)
        self._requested_renderer_mode = self._active_renderer_mode
        self._requested_character_id = self.active_character_id
        self._pending_character = None
        self._sync_renderer_actions()
        logger.warning("Character activation failed: %s", reason)
        self.character_activation_failed.emit(reason)
        self.tray.tray_icon.showMessage("Character activation failed", reason)

    def evict_character(self, character_id: str) -> None:
        if character_id == self._loaded_character_id and self.active_character_id != character_id:
            self._loaded_character_id = None
            self._loaded_character_checksum = None
            if self._test_renderer and self._test_renderer.can_reuse:
                self._test_renderer.clear_model()

    def _show_test_renderer(self, renderer, mode: str) -> None:
        self._previous_renderer = self.companion.renderer
        renderer.reset_pose()
        self.companion.set_renderer(renderer, keep_previous=True)
        self._active_renderer_mode = mode
        self.active_character_id = self._loaded_character_id if mode == "vrm" else None
        self._sync_renderer_actions()
        logger.info("Experimental renderer active: %s (%s).", mode, type(renderer).__name__)

    def _sync_renderer_actions(self) -> None:
        self.tray.test_renderer_act.setChecked(self._active_renderer_mode == "mesh")
        self.tray.character_renderer_act.setChecked(self._active_renderer_mode == "vrm")
        self.character_selection_changed.emit()

    @Slot(str)
    def _on_test_renderer_failed(self, reason: str) -> None:
        if not self._shutting_down and self.sender() is self._test_renderer:
            self._show_test_renderer_failure(reason)

    def _show_test_renderer_failure(self, reason: str) -> None:
        selected = self._requested_renderer_mode is not None
        logger.warning("Discarding the experimental 3D renderer. %s", reason)
        self._remove_test_renderer(restore=True)
        if selected:
            self.character_activation_failed.emit(reason)
            self.tray.tray_icon.showMessage("Experimental 3D renderer", reason)

    def _remove_test_renderer(self, *, restore: bool) -> None:
        renderer, previous = self._test_renderer, self._previous_renderer
        self._test_renderer = self._previous_renderer = None
        self._pending_character = None
        self._requested_character_id = self._loaded_character_id = self.active_character_id = None
        self._loaded_character_checksum = self._loading_character_checksum = None
        self._requested_renderer_mode = self._active_renderer_mode = None
        self._sync_renderer_actions()
        if renderer is None:
            return
        renderer.ready.disconnect(self._on_test_renderer_ready)
        renderer.model_ready.disconnect(self._on_character_ready)
        renderer.failed.disconnect(self._on_test_renderer_failed)
        renderer.replacement_failed.disconnect(self._on_replacement_failed)
        renderer.dispose()
        if restore and previous is not None:
            self.companion.set_renderer(previous)
        else:
            renderer.deleteLater()

    @Slot()
    def _dispose_renderer_for_exit(self) -> None:
        self._speech_timer.stop()
        self._speech_host = None
        self._shutting_down = True
        self._remove_test_renderer(restore=False)
        if self._kwin_layout is not None:
            self._kwin_layout.close()
            self._kwin_layout = None

    def _on_prompt_submitted(self, prompt: str) -> None:
        """Handle text message submission from overlay."""
        if prompt == "/provider-settings":
            from amane.desktop.provider_settings import ProviderSettings

            if ProviderSettings(self.overlay).exec():
                self.backend_bridge.reload_search_providers()
                self.backend_bridge.submit_local_tool("/providers")
            return
        file_tools = {
            "/select-python-file": ("/inspect-source", "Python source (*.py *.pyi)"),
            "/select-document": ("/read-document", "Supported files (*.txt *.md *.csv *.tsv *.pdf *.png *.jpg *.jpeg *.tif *.tiff)"),
        }
        if prompt in file_tools:
            from pathlib import Path
            from PySide6.QtWidgets import QFileDialog

            command, filters = file_tools[prompt]
            chosen, _ = QFileDialog.getOpenFileName(self.overlay, "Select one local file", "", filters)
            if chosen:
                path = str(Path(chosen).absolute())
                self.backend_bridge.submit_local_tool(command, path, selected_file=path)
            return
        self.backend_bridge.submit_text_prompt(prompt)

    def _on_mic_clicked(self) -> None:
        """Handle microphone push-to-talk toggle."""
        if self.backend_bridge.is_recording:
            self.backend_bridge.stop_voice_recording()
        else:
            self._retire_speech()
            self.backend_bridge.start_voice_recording()

    def _on_stop_clicked(self) -> None:
        """Handle emergency stop button click."""
        self._retire_speech()
        self.backend_bridge.stop()
        self._update_speech()
        self.overlay.hide_task_progress()
        self.overlay.hide_authorization_request()
        self.overlay.clear_subtitles()

    def _retire_speech(self) -> None:
        if self._speech_host is not None:
            self._speech_host.present_speech(None, retire=self._speech_identity)
            self._speech_host = self._speech_identity = None

    def _on_backend_message(self, role: str, content: str) -> None:
        """Display message received from backend in overlay transcript."""
        if role.lower() == "assistant":
            self.overlay.hide_task_progress()
        self.overlay.append_message(role, content)

    def _on_backend_error(self, err_msg: str) -> None:
        """Handle backend error notification."""
        self.overlay.hide_task_progress()
        self.overlay.append_message("assistant", err_msg)
        self.set_state(CharacterState.ERROR)

    def shutdown(self) -> None:
        """Gracefully release desktop resources, unregister hotkeys, and exit."""
        if self._shutting_down:
            return
        self._dispose_renderer_for_exit()
        logger.info("Shutting down Amane Desktop Companion.")
        self.backend_bridge.shutdown()
        self.shortcuts.unregister()
        self.tray.hide()
        self.companion.close()
        self.overlay.close()
        app = QApplication.instance()
        if app:
            app.quit()
    def _open_voice_settings(self):
        from amane.desktop.voice_settings import VoiceSettingsDialog

        dialog = VoiceSettingsDialog(self.settings, self.overlay)
        if dialog.exec():
            self.backend_bridge.apply_voice_settings()
            self._apply_subtitle_settings()

    def _apply_subtitle_settings(self):
        widget = self.overlay.subtitle_widget
        font = widget.text_label.font()
        font.setPointSize(self.settings.voice["subtitle_size"])
        widget.text_label.setFont(font)
        layout = self.overlay.card.layout()
        layout.removeWidget(widget)
        index = 0 if self.settings.voice["subtitle_position"] == "top" else layout.count() - 1
        layout.insertWidget(max(0, index), widget)

    @Slot()
    def _update_speech(self):
        from amane.voice.speech_animation import SpeechPosition
        from amane.voice.audio_output import AudioOutput

        output = self.backend_bridge.audio_output
        position = getattr(output, "speech_position", None)
        playing = output.is_playing
        if issubclass(type(output), AudioOutput):
            cue = output.subtitle_at(position, self.settings.voice["subtitle_offset_ms"])
            self.overlay.subtitle_widget.show_playback_cue(cue if self.settings.voice["subtitles_visible"] else None)
        if not playing:
            self._speech_timer.stop()
        renderer = self._test_renderer if self._active_renderer_mode == "vrm" else None
        if (renderer is not None and renderer.isVisible() and isinstance(position, SpeechPosition)
                and self.settings.lip_sync and not self.settings.reduced_motion):
            if renderer.present_speech(position, self.settings.mouth_intensity):
                self._speech_host = renderer
                self._speech_identity = position.identity
                self._speech_muted = False
        elif self._speech_host is not None:
            if not playing or not self._speech_muted:
                self._speech_host.present_speech(None, retire=self._speech_identity if not playing else None)
                self._speech_muted = True
            if not playing:
                self._speech_host = None
                self._speech_identity = None
