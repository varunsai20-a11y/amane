"""Automated Test Suite for Amane Desktop Companion (Checkpoint 1).

Covers:
1. Companion settings model, validation, and JSON persistence.
2. Adaptive themes, system theme detection, and stylesheet generation.
3. Character rendering abstraction and anime placeholder avatar states.
4. Floating companion window construction, drag tracking, and boundary clamping.
5. Quick interaction overlay expansion, prompt submission, and state pill badge.
6. Global shortcut registration and native message handling.
7. System tray icon, contextual menu lifecycle, and presence sync.
8. Window manager coordination and clean shutdown.
9. Live2D runtime audit and abstraction verification.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure offscreen Qt platform for headless test execution
os.environ["QT_QPA_PLATFORM"] = "offscreen"

if sys.platform == "win32":
    try:
        import ctypes
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from amane.desktop.character_renderer import (
    BaseCharacterRenderer,
    CharacterState,
    PlaceholderCharacterRenderer,
)
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.settings import COMPANION_SIZES, CompanionSettings
from amane.desktop.shortcuts import (
    AMANE_GLOBAL_HOTKEY_ID,
    GlobalShortcutManager,
    WM_HOTKEY,
)
from amane.desktop.themes import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    detect_system_theme,
    get_overlay_stylesheet,
    resolve_theme,
)
from amane.desktop.tray import CompanionTrayManager, create_procedural_tray_icon
from amane.desktop.window_manager import WindowManager


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Fixture providing QApplication instance."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# =============================================================================
# 1. Companion Settings Tests
# =============================================================================


class TestCompanionSettings:
    """Validate desktop settings model, defaults, and persistence."""

    def test_default_settings(self) -> None:
        settings = CompanionSettings()
        assert settings.theme == "dark"
        assert settings.companion_size == "medium"
        assert settings.companion_visible is True
        assert settings.reduced_motion is False
        assert settings.start_minimized is False
        assert settings.dimensions == (240, 320)

    def test_size_dimension_mapping(self) -> None:
        for size_key, dims in COMPANION_SIZES.items():
            s = CompanionSettings(companion_size=size_key)
            assert s.dimensions == dims

        s_unknown = CompanionSettings(companion_size="gigantic")
        assert s_unknown.dimensions == COMPANION_SIZES["medium"]

    def test_save_and_load_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "test_settings.json"
            s1 = CompanionSettings(
                theme="light",
                companion_size="large",
                companion_visible=False,
                reduced_motion=True,
                window_x=500,
                window_y=300,
                custom_settings_path=file_path,
            )
            s1.save()

            assert file_path.is_file()
            s2 = CompanionSettings.load(file_path)

            assert s2.theme == "light"
            assert s2.companion_size == "large"
            assert s2.companion_visible is False
            assert s2.reduced_motion is True
            assert s2.window_x == 500
            assert s2.window_y == 300

    def test_corrupt_settings_fallback_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "corrupt_settings.json"
            file_path.write_text("{malformed_json: true", encoding="utf-8")

            s = CompanionSettings.load(file_path)
            assert s.theme == "dark"
            assert s.companion_size == "medium"


# =============================================================================
# 2. Adaptive Theme Tests
# =============================================================================


class TestThemes:
    """Validate light and dark palettes, system detection, and stylesheets."""

    def test_dark_palette_constants(self) -> None:
        assert DARK_PALETTE.is_dark is True
        assert DARK_PALETTE.bg_primary == "#0B132B"
        assert DARK_PALETTE.bg_secondary == "#1C2541"
        assert DARK_PALETTE.text_primary == "#FFFFFF"
        assert "#00B4D8" in DARK_PALETTE.accent_primary

    def test_light_palette_constants(self) -> None:
        assert LIGHT_PALETTE.is_dark is False
        assert LIGHT_PALETTE.text_primary == "#0B132B"
        assert LIGHT_PALETTE.bg_primary == "#F8FAFC"
        assert LIGHT_PALETTE.border_active == "#0077B6"

    def test_resolve_theme_explicit(self) -> None:
        assert resolve_theme("dark") == DARK_PALETTE
        assert resolve_theme("light") == LIGHT_PALETTE
        assert resolve_theme("unknown") == DARK_PALETTE

    def test_resolve_theme_system(self) -> None:
        with patch("amane.desktop.themes.detect_system_theme", return_value="light"):
            assert resolve_theme("system") == LIGHT_PALETTE

        with patch("amane.desktop.themes.detect_system_theme", return_value="dark"):
            assert resolve_theme("system") == DARK_PALETTE

    def test_stylesheet_generation(self) -> None:
        css = get_overlay_stylesheet(DARK_PALETTE)
        assert "QFrame#overlayCard" in css
        assert DARK_PALETTE.bg_card in css
        assert DARK_PALETTE.border_color in css


# =============================================================================
# 3. Character Renderer Tests
# =============================================================================


class TestCharacterRenderer:
    """Validate character rendering abstraction, states, and animation ticks."""

    def test_renderer_initialization(self, qapp: QApplication) -> None:
        renderer = PlaceholderCharacterRenderer()
        assert renderer.is_placeholder is True
        assert renderer.current_state == CharacterState.IDLE
        assert isinstance(renderer, BaseCharacterRenderer)

    def test_state_transitions(self, qapp: QApplication) -> None:
        renderer = PlaceholderCharacterRenderer()
        emitted_states: list[CharacterState] = []
        renderer.state_changed.connect(emitted_states.append)

        target_sequence = [
            CharacterState.LISTENING,
            CharacterState.THINKING,
            CharacterState.SPEAKING,
            CharacterState.HAPPY,
            CharacterState.ERROR,
            CharacterState.IDLE,
        ]
        for state in target_sequence:
            renderer.set_state(state)
            assert renderer.current_state == state

        assert emitted_states == target_sequence

    def test_reduced_motion_disables_breathing(self, qapp: QApplication) -> None:
        renderer = PlaceholderCharacterRenderer()
        renderer.set_reduced_motion(True)
        renderer._on_animation_tick()
        assert renderer._breath_phase == 0.0

    def test_paint_event_execution(self, qapp: QApplication) -> None:
        renderer = PlaceholderCharacterRenderer()
        renderer.resize(240, 320)
        # Verify render completes cleanly without exceptions
        renderer.repaint()


# =============================================================================
# 4. Companion Window Tests
# =============================================================================


class TestCompanionWindow:
    """Validate frameless transparent window, dragging, and boundary clamping."""

    def test_window_flags_and_translucency(self, qapp: QApplication) -> None:
        settings = CompanionSettings()
        window = CompanionWindow(settings)
        flags = window.windowFlags()

        assert bool(flags & Qt.FramelessWindowHint)
        assert bool(flags & Qt.WindowStaysOnTopHint)
        assert window.testAttribute(Qt.WA_TranslucentBackground)
        assert window.size().width() == 240
        assert window.size().height() == 320

    def test_screen_clamping(self, qapp: QApplication) -> None:
        settings = CompanionSettings()
        window = CompanionWindow(settings)
        clamped = window._clamp_to_screen(QPoint(-500, -500))
        # Clamped coordinates must be non-negative on standard screen
        assert clamped.x() >= 0
        assert clamped.y() >= 0

    def test_click_without_drag_emits_clicked(self, qapp: QApplication) -> None:
        settings = CompanionSettings()
        window = CompanionWindow(settings)

        clicked_called = False

        def _on_clicked() -> None:
            nonlocal clicked_called
            clicked_called = True

        window.clicked.connect(_on_clicked)

        # Simulate click
        press_ev = QMouseEvent(QMouseEvent.MouseButtonPress, QPointF(50, 50), QPointF(50, 50), QPointF(50, 50), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        release_ev = QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(50, 50), QPoint(50, 50), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)

        window.mousePressEvent(press_ev)
        window.mouseReleaseEvent(release_ev)

        assert clicked_called is True

    def test_drag_emits_position_changed(self, qapp: QApplication) -> None:
        settings = CompanionSettings()
        window = CompanionWindow(settings)

        positions: list[tuple[int, int]] = []
        window.position_changed.connect(lambda x, y: positions.append((x, y)))

        # Construct each event immediately before dispatch: Qt shares pointing-device state.
        for event_type, xy, button, buttons, handler in (
            (QMouseEvent.MouseButtonPress, 50, Qt.LeftButton, Qt.LeftButton, window.mousePressEvent),
            (QMouseEvent.MouseMove, 100, Qt.NoButton, Qt.LeftButton, window.mouseMoveEvent),
            (QMouseEvent.MouseButtonRelease, 100, Qt.LeftButton, Qt.NoButton, window.mouseReleaseEvent),
        ):
            point = QPointF(xy, xy)
            handler(QMouseEvent(event_type, point, point, point, button, buttons, Qt.NoModifier))

        assert len(positions) == 1


# =============================================================================
# 5. Quick Interaction Overlay Tests
# =============================================================================


class TestInteractionOverlay:
    """Validate assistant card overlay, prompt submission, and state badge."""

    def test_overlay_construction(self, qapp: QApplication) -> None:
        overlay = InteractionOverlay()
        assert overlay.title_label.text() == "Amane (天音)"
        assert "IDLE" in overlay.status_pill.text()
        assert overlay.response_display.isReadOnly()

    def test_state_badge_updates(self, qapp: QApplication) -> None:
        overlay = InteractionOverlay()
        overlay.update_state_badge(CharacterState.LISTENING)
        assert "LISTENING" in overlay.status_pill.text()

        overlay.update_state_badge(CharacterState.THINKING)
        assert "THINKING" in overlay.status_pill.text()

        overlay.update_state_badge(CharacterState.HAPPY)
        assert "HAPPY" in overlay.status_pill.text()

    def test_prompt_submission(self, qapp: QApplication) -> None:
        overlay = InteractionOverlay()
        submitted: list[str] = []
        overlay.prompt_submitted.connect(submitted.append)

        overlay.prompt_input.setText("Test prompt from user")
        overlay._on_submit()

        assert submitted == ["Test prompt from user"], f"Got {submitted}"
        assert overlay.prompt_input.text() == ""
        assert "Test prompt from user" in overlay.response_display.toPlainText()

    def test_expand_and_collapse_geometry(self, qapp: QApplication) -> None:
        overlay = InteractionOverlay()
        comp_rect = QRect(1000, 400, 240, 320)
        screen_rect = QRect(0, 0, 1920, 1080)

        overlay.expand_from(comp_rect, screen_rect, animate=False)
        assert overlay.isVisible()
        assert overlay.width() == 360
        assert overlay.height() == 440

        overlay.collapse(animate=False)
        assert not overlay.isVisible()


# =============================================================================
# 6. Global Shortcut & Tray Tests
# =============================================================================


class TestGlobalShortcutAndTray:
    """Validate hotkey initialization and system tray."""

    def test_procedural_tray_icon_generation(self, qapp: QApplication) -> None:
        icon = create_procedural_tray_icon()
        assert not icon.isNull()

    def test_tray_manager_lifecycle(self, qapp: QApplication) -> None:
        settings = CompanionSettings()
        tray = CompanionTrayManager(settings)

        assert tray.tray_icon.toolTip() == "Amane Desktop Companion (Alt+A)"
        tray.update_visibility_state(True)
        assert tray.hide_act.isVisible()
        assert not tray.show_act.isVisible()

        tray.update_visibility_state(False)
        assert not tray.hide_act.isVisible()
        assert tray.show_act.isVisible()

        tray.cleanup()
        assert not tray.tray_icon.isVisible()

    def test_global_shortcut_manager_structure(self, qapp: QApplication) -> None:
        callback_called = False

        def _cb() -> None:
            nonlocal callback_called
            callback_called = True

        mgr = GlobalShortcutManager(callback=_cb)
        assert isinstance(mgr, GlobalShortcutManager)
        mgr.unregister()


# =============================================================================
# 7. Window Manager Coordination Tests
# =============================================================================


class TestWindowManager:
    """Validate complete desktop coordinator, signals, and clean shutdown."""

    def test_window_manager_initialization(self, qapp: QApplication) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "test_wm_settings.json"
            settings = CompanionSettings(reduced_motion=True, custom_settings_path=file_path)

            wm = WindowManager(settings)
            wm.start()

            assert wm.companion.isVisible()
            assert not wm.overlay.is_expanded

            # Alt + A toggles overlay
            wm.on_global_hotkey()
            assert wm.overlay.isVisible()
            assert wm.overlay.is_expanded

            wm.on_global_hotkey()
            assert not wm.overlay.is_expanded

            # State change synchronization
            wm.set_state(CharacterState.SPEAKING)
            assert wm.companion.renderer.current_state == CharacterState.SPEAKING
            assert "SPEAKING" in wm.overlay.status_pill.text()

            # Theme switching
            wm.toggle_theme()
            assert wm.settings.theme == "light"
            assert wm.palette == LIGHT_PALETTE

            # Size switching
            wm.set_companion_size("large")
            assert wm.companion.size().width() == 300
            assert wm.companion.size().height() == 400

            # Clean shutdown
            wm.shutdown()
            assert not wm.companion.isVisible()
            assert not wm.overlay.isVisible()


# =============================================================================
# 8. Live2D Runtime Audit & Abstraction Verification
# =============================================================================


class TestLive2DRuntimeVerification:
    """Verify Live2D runtime status, licensing documentation, and abstraction."""

    def test_placeholder_character_renderer_identity(self, qapp: QApplication) -> None:
        renderer = PlaceholderCharacterRenderer()
        assert renderer.is_placeholder is True
        assert hasattr(renderer, "set_state")
        assert hasattr(renderer, "set_reduced_motion")
        assert hasattr(renderer, "set_theme")

    def test_no_fabricated_live2d_model(self) -> None:
        """Assert no mock Live2D model is falsely reported as active."""
        # Check that the project does NOT have a fake Live2D .moc3 or .model3.json
        root = Path(__file__).resolve().parent.parent
        moc3_files = list(root.glob("**/*.moc3"))
        assert len(moc3_files) == 0, "No proprietary Live2D models should be committed without license"
