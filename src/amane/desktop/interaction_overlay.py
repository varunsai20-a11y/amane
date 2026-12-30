"""Quick Interaction Overlay for Amane Desktop Companion (Checkpoint 2B, 2C).

Provides a sleek, Siri-inspired assistant interface connected to:
- Real Ollama conversation generation
- Push-to-talk voice recording & whisper.cpp STT
- Synchronized bilingual English subtitles
- Interactive Category C agent authorization card
- Live task execution progress indicators
- Emergency stop / interruption controls
- Bilingual Conversation Mode selector (English / Japanese)
- Smooth expand / collapse geometry animation
"""

from __future__ import annotations

import html
import logging
from typing import Any

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QMenu,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from amane.desktop.character_renderer import CharacterState
from amane.desktop.subtitle_widget import SubtitleWidget
from amane.desktop.themes import DARK_PALETTE, ThemePalette, get_overlay_stylesheet

logger = logging.getLogger(__name__)


class InteractionOverlay(QWidget):
    """Siri-inspired interactive companion overlay with real AI integration."""

    prompt_submitted = Signal(str)
    mic_clicked = Signal()
    stop_clicked = Signal()
    state_change_requested = Signal(CharacterState)
    theme_toggle_requested = Signal()
    close_requested = Signal()
    authorization_resolved = Signal(str, bool)
    language_change_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("interactionOverlay")
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SubWindow | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(360, 440)

        self._palette: ThemePalette = DARK_PALETTE
        self._is_expanded: bool = False
        self._current_state: CharacterState = CharacterState.IDLE
        self._is_recording: bool = False
        self._conversation_mode: str = "en"
        self._voice_language: str = "en"

        self._init_ui()
        self.apply_theme(self._palette)

    @property
    def is_expanded(self) -> bool:
        """Return True if overlay is expanded/open."""
        return self._is_expanded

    def _init_ui(self) -> None:
        """Construct the overlay UI layout and components."""
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Main glassmorphic card container
        self.card = QFrame(self)
        self.card.setObjectName("overlayCard")
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(14, 10, 14, 10)
        card_layout.setSpacing(6)
        root_layout.addWidget(self.card)

        # 1. Header Bar: Identity, status badge, theme & close buttons
        header_layout = QHBoxLayout()
        header_layout.setSpacing(8)

        self.title_label = QLabel("Amane (天音)", self.card)
        self.title_label.setObjectName("titleLabel")
        header_layout.addWidget(self.title_label)

        self.status_pill = QLabel("● IDLE", self.card)
        self.status_pill.setObjectName("statusPill")
        header_layout.addWidget(self.status_pill)

        header_layout.addStretch()

        tools_btn = QPushButton("Tools", self.card)
        tools_btn.setObjectName("iconButton")
        tools_menu = QMenu(tools_btn)
        for label, command in (
            ("Command help", "/tools"),
            ("Laptop diagnostics", "/diagnostics"),
            ("Browser and Search Settings…", "/provider-settings"),
            ("Inspect a Python file", "/select-python-file"),
            ("Read a local document", "/select-document"),
        ):
            action = tools_menu.addAction(label)
            action.triggered.connect(lambda _checked, value=command: self.prompt_submitted.emit(value))
        tools_btn.setMenu(tools_menu)
        header_layout.addWidget(tools_btn)

        self.theme_btn = QPushButton("🌓", self.card)
        self.theme_btn.setObjectName("iconButton")
        self.theme_btn.setToolTip("Toggle Theme (Dark / Light)")
        self.theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        header_layout.addWidget(self.theme_btn)

        self.close_btn = QPushButton("✕", self.card)
        self.close_btn.setObjectName("iconButton")
        self.close_btn.setToolTip("Collapse Assistant (Alt+A)")
        self.close_btn.clicked.connect(self.close_requested.emit)
        header_layout.addWidget(self.close_btn)

        card_layout.addLayout(header_layout)

        # 2. Response / Conversation transcript display
        self.response_display = QTextEdit(self.card)
        self.response_display.setObjectName("responseDisplay")
        self.response_display.setReadOnly(True)
        self.response_display.setPlaceholderText("Amane's responses and task execution will appear here...")
        self.response_display.setHtml(
            "<b>Hello! I am Amane.</b><br><br>"
            "Your local-first personal AI assistant is active and connected.<br>"
            "Type a message, press <b>🎙</b> to talk, or ask me to inspect your system."
        )
        card_layout.addWidget(self.response_display, stretch=1)

        # 3. Task Progress Status Banner
        self.task_frame = QFrame(self.card)
        self.task_frame.setObjectName("taskFrame")
        task_layout = QHBoxLayout(self.task_frame)
        task_layout.setContentsMargins(8, 4, 8, 4)
        task_layout.setSpacing(6)

        self.task_spinner = QLabel("⚡", self.task_frame)
        task_layout.addWidget(self.task_spinner)

        self.task_label = QLabel("Executing task...", self.task_frame)
        font_task = QFont("Segoe UI", 9)
        font_task.setBold(True)
        self.task_label.setFont(font_task)
        self.task_label.setWordWrap(True)
        task_layout.addWidget(self.task_label, stretch=1)

        self.task_frame.hide()
        card_layout.addWidget(self.task_frame)

        # 4. Interactive Agent Authorization Card (Category C Protection)
        self.auth_frame = QFrame(self.card)
        self.auth_frame.setObjectName("authFrame")
        auth_layout = QVBoxLayout(self.auth_frame)
        auth_layout.setContentsMargins(10, 6, 10, 6)
        auth_layout.setSpacing(4)

        auth_title_row = QHBoxLayout()
        auth_icon = QLabel("⚠️", self.auth_frame)
        auth_title = QLabel("Authorization Required", self.auth_frame)
        font_atitle = QFont("Segoe UI", 9)
        font_atitle.setBold(True)
        auth_title.setFont(font_atitle)
        auth_title.setStyleSheet("color: #EF476F;")
        auth_title_row.addWidget(auth_icon)
        auth_title_row.addWidget(auth_title)
        auth_title_row.addStretch()
        auth_layout.addLayout(auth_title_row)

        self.auth_desc_label = QLabel("A consequential operation requires your explicit consent.", self.auth_frame)
        self.auth_desc_label.setObjectName("authDescLabel")
        self.auth_desc_label.setWordWrap(True)
        font_desc = QFont("Segoe UI", 8)
        self.auth_desc_label.setFont(font_desc)
        auth_layout.addWidget(self.auth_desc_label)

        auth_btn_row = QHBoxLayout()
        auth_btn_row.setSpacing(8)

        self.auth_deny_btn = QPushButton("Deny", self.auth_frame)
        self.auth_deny_btn.setObjectName("authDenyButton")
        self.auth_deny_btn.clicked.connect(lambda: self._resolve_auth(False))
        auth_btn_row.addWidget(self.auth_deny_btn)

        auth_btn_row.addStretch()

        self.auth_approve_btn = QPushButton("Approve", self.auth_frame)
        self.auth_approve_btn.setObjectName("authApproveButton")
        self.auth_approve_btn.clicked.connect(lambda: self._resolve_auth(True))
        auth_btn_row.addWidget(self.auth_approve_btn)

        auth_layout.addLayout(auth_btn_row)
        self.auth_frame.hide()
        card_layout.addWidget(self.auth_frame)

        # 5. Dedicated Synchronized English Subtitle Display
        self.subtitle_widget = SubtitleWidget(palette=self._palette, parent=self.card)
        card_layout.addWidget(self.subtitle_widget)

        # 6. Text Input & Controls Row
        input_layout = QHBoxLayout()
        input_layout.setSpacing(6)

        self.prompt_input = QLineEdit(self.card)
        self.prompt_input.setObjectName("promptInput")
        self.prompt_input.setAccessibleName("Message Amane")
        self.prompt_input.setPlaceholderText("Ask Amane anything, or press Alt+A...")
        self.prompt_input.returnPressed.connect(self._on_submit)
        input_layout.addWidget(self.prompt_input, stretch=1)
        send_button = QPushButton("Send", self.card)
        send_button.clicked.connect(self._on_submit)
        input_layout.addWidget(send_button)

        self.lang_btn = QPushButton("🇺🇸 EN", self.card)
        self.lang_btn.setObjectName("langButton")
        self.lang_btn.setToolTip("Conversation Mode: English (Voice & Subtitles: English - Click to switch to Japanese)")
        self.lang_btn.setFixedWidth(54)
        self.lang_btn.clicked.connect(self._on_lang_clicked)
        input_layout.addWidget(self.lang_btn)

        self.mic_btn = QPushButton("🎙", self.card)
        self.mic_btn.setObjectName("micButton")
        self.mic_btn.setToolTip("Push-to-Talk (Click to start/stop speaking)")
        self.mic_btn.setFixedWidth(36)
        self.mic_btn.clicked.connect(self._on_mic_clicked)
        input_layout.addWidget(self.mic_btn)

        self.stop_btn = QPushButton("⏹", self.card)
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setToolTip("Stop speech, model generation, or task")
        self.stop_btn.setFixedWidth(36)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        input_layout.addWidget(self.stop_btn)

        card_layout.addLayout(input_layout)

    def apply_theme(self, palette: ThemePalette) -> None:
        """Apply active color scheme to all widgets."""
        self._palette = palette
        self.setStyleSheet(get_overlay_stylesheet(palette))
        self.subtitle_widget.set_palette(palette)

    def set_status_pill(self, state: CharacterState) -> None:
        """Update status pill text and color to reflect companion state."""
        self._current_state = state
        labels = {
            CharacterState.IDLE: ("● IDLE", self._palette.accent_secondary),
            CharacterState.LISTENING: ("● LISTENING", self._palette.status_listening),
            CharacterState.THINKING: ("● THINKING", self._palette.status_thinking),
            CharacterState.SPEAKING: ("● SPEAKING", self._palette.status_speaking),
            CharacterState.HAPPY: ("● HAPPY", getattr(self._palette, "status_happy", self._palette.accent_primary)),
            CharacterState.ERROR: ("● ERROR", self._palette.status_error),
        }
        text, color = labels.get(state, ("● IDLE", self._palette.accent_secondary))
        self.status_pill.setText(text)
        bg_col = getattr(self._palette, "surface_input", self._palette.bg_secondary)
        border_col = getattr(self._palette, "border_subtle", self._palette.border_color)
        self.status_pill.setStyleSheet(
            f"color: {color}; "
            f"background-color: {bg_col}; "
            f"border: 1px solid {border_col}; "
            f"border-radius: 9px; padding: 2px 7px; font-size: 8pt; font-weight: bold;"
        )

    def update_state_badge(self, state: CharacterState) -> None:
        """Alias for set_status_pill for backward compatibility."""
        self.set_status_pill(state)

    def append_message(self, role: str, text: str) -> None:
        """Append formatted message to conversation transcript."""
        escaped = html.escape(text).replace("\n", "<br>")
        if role.lower() == "user":
            color = self._palette.accent_secondary
            prefix = "<b>You:</b> "
            bubble = (
                f"<div style='margin-bottom: 8px;'>"
                f"<span style='color: {color};'>{prefix}{escaped}</span>"
                f"</div>"
            )
        else:
            color = self._palette.text_primary
            prefix = "<b style='color: #48CAE4;'>Amane:</b> "
            bubble = (
                f"<div style='margin-bottom: 10px;'>"
                f"{prefix}<span style='color: {color};'>{escaped}</span>"
                f"</div>"
            )
        self.response_display.append(bubble)
        # Scroll to bottom
        cursor = self.response_display.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.response_display.setTextCursor(cursor)

    def show_task_progress(self, step: int, message: str) -> None:
        """Display live task execution step."""
        self.task_label.setText(f"Step {step}: {message}")
        self.task_frame.show()

    def hide_task_progress(self) -> None:
        """Hide task execution banner."""
        self.task_frame.hide()

    def show_authorization_request(self, prompt: str, context: dict[str, Any]) -> None:
        """Display explicit authorization card for protected Category C action."""
        self._approval_id = context.get("approval_id", "")
        details = context.get("description") or prompt
        tool = context.get("tool_name", "Consequential Operation")
        self.auth_desc_label.setText(f"Action: {tool}\nDetails: {details}")
        self.auth_frame.show()

    def hide_authorization_request(self) -> None:
        """Hide authorization card."""
        self.auth_frame.hide()

    def _resolve_auth(self, approved: bool) -> None:
        """Emit authorization decision and hide card."""
        self.hide_authorization_request()
        self.authorization_resolved.emit(getattr(self, "_approval_id", ""), approved)

    def display_subtitles(self, text: str, duration: float, is_translation: bool = False) -> None:
        """Display synchronized English subtitles during speech."""
        self.subtitle_widget.display_speech_subtitles(
            english_text=text,
            duration_seconds=duration,
            is_translation=is_translation,
        )

    def clear_subtitles(self) -> None:
        """Immediately clear subtitles."""
        self.subtitle_widget.clear_subtitles()

    def set_recording_state(self, is_recording: bool) -> None:
        """Update microphone button appearance when recording."""
        self._is_recording = is_recording
        if is_recording:
            self.mic_btn.setObjectName("micButtonActive")
            self.mic_btn.setText("🔴")
            self.mic_btn.setToolTip("Recording... Click to stop and process")
        else:
            self.mic_btn.setObjectName("micButton")
            self.mic_btn.setText("🎙")
            self.mic_btn.setToolTip("Push-to-Talk (Click to start speaking)")
        self.apply_theme(self._palette)

    def _on_submit(self) -> None:
        """Handle prompt submission from text input."""
        text = self.prompt_input.text().strip()
        if not text:
            return

        self.append_message("user", text)
        self.prompt_input.clear()
        self.prompt_submitted.emit(text)

    def _on_mic_clicked(self) -> None:
        """Forward microphone button click."""
        self.mic_clicked.emit()

    def _on_stop_clicked(self) -> None:
        """Forward stop button click."""
        self.stop_clicked.emit()

    def _on_lang_clicked(self) -> None:
        """Toggle conversation mode: English <-> Japanese."""
        curr = getattr(self, "_conversation_mode", "en")
        next_mode = "ja" if curr == "en" else "en"
        self.set_conversation_mode_ui(next_mode)
        self.language_change_requested.emit(next_mode)

    def set_conversation_mode_ui(self, mode: str) -> None:
        """Update language button text and tooltip to reflect active conversation mode."""
        clean = (mode or "en").lower().strip()
        if clean == "ja":
            self._conversation_mode = "ja"
            self.lang_btn.setText("🇯🇵 JA")
            self.lang_btn.setToolTip("Conversation Mode: Japanese (Voice: Japanese, Subtitles: English - Click to switch to English)")
        else:
            self._conversation_mode = "en"
            self.lang_btn.setText("🇺🇸 EN")
            self.lang_btn.setToolTip("Conversation Mode: English (Voice & Subtitles: English - Click to switch to Japanese)")

    def set_voice_language_ui(self, lang: str) -> None:
        """Backward-compatible alias for set_conversation_mode_ui."""
        self.set_conversation_mode_ui(lang)

    def expand_from(
        self, companion_rect: QRect, screen_rect: QRect, animate: bool = True, *,
        size: tuple[int, int] = (360, 440), compositor_placed: bool = False,
    ) -> None:
        """Position and smoothly expand overlay adjacent to companion window."""
        self._is_expanded = True
        margin = 12
        overlay_w = min(max(260, size[0]), max(1, screen_rect.width() - 2 * margin))
        overlay_h = min(max(220, size[1]), max(1, screen_rect.height() - 2 * margin))
        if overlay_w + companion_rect.width() + margin > screen_rect.width():
            overlay_h = min(overlay_h, max(1, screen_rect.height() - companion_rect.height() - margin))
        self.resize(overlay_w, overlay_h)
        self.setFixedSize(overlay_w, overlay_h)
        if compositor_placed:
            self.show()
            self.prompt_input.setFocus()
            return

        if companion_rect.left() - overlay_w - margin >= screen_rect.left():
            target_x = companion_rect.left() - overlay_w - margin
        else:
            target_x = companion_rect.right() + margin

        target_y = max(
            screen_rect.top() + margin,
            min(companion_rect.top(), screen_rect.bottom() - overlay_h - margin),
        )
        final_rect = QRect(target_x, target_y, overlay_w, overlay_h)

        if not animate:
            self.setGeometry(final_rect)
            self.show()
            self.raise_()
            self.prompt_input.setFocus()
            return

        start_rect = QRect(companion_rect.center().x(), companion_rect.center().y(), 0, 0)
        self.setGeometry(start_rect)
        self.show()
        self.raise_()

        anim = QPropertyAnimation(self, b"geometry", self)
        anim.setDuration(220)
        anim.setStartValue(start_rect)
        anim.setEndValue(final_rect)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start()
        self._anim = anim
        self.prompt_input.setFocus()

    def collapse(self, animate: bool = True) -> None:
        """Collapse overlay back toward companion."""
        self._is_expanded = False
        if not animate:
            self.hide()
            return

        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(160)
        anim.setStartValue(1.0)
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.InQuad)
        anim.finished.connect(lambda: (self.hide(), self.setWindowOpacity(1.0)))
        anim.start()
        self._anim = anim
