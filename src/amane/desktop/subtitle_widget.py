"""Synchronized English Subtitle Display Widget for Amane Desktop Companion.

Enforces:
- Constant English subtitles during speech (whether spoken in English or Japanese).
- High-contrast, readable glassmorphic presentation across dark and light themes.
- Phrase and sentence-level pacing synchronized with actual audio duration.
- Clean fade/clear on playback completion or user interruption.
- Immediate interruption clearing with zero stale subtitle leakage.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QPropertyAnimation, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from amane.desktop.themes import DARK_PALETTE, ThemePalette
from amane.desktop.translation import chunk_subtitle_text

logger = logging.getLogger(__name__)


class SubtitleWidget(QFrame):
    """Dedicated English subtitle panel with synchronized chunk progression."""

    subtitle_cleared = Signal()
    chunk_advanced = Signal(str)

    def __init__(self, palette: ThemePalette | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("subtitleWidget")
        self._palette: ThemePalette = palette or DARK_PALETTE

        self._chunks: list[str] = []
        self._current_chunk_idx: int = 0
        self._total_duration: float = 0.0

        # Subtitle progression timer
        self._chunk_timer = QTimer(self)
        self._chunk_timer.setSingleShot(True)
        self._chunk_timer.timeout.connect(self._advance_chunk)

        # Post-speech retention timer (to let the user finish reading after audio ends)
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.timeout.connect(self.clear_subtitles)

        self._init_ui()
        self.hide()

    def _init_ui(self) -> None:
        """Construct the subtitle widget UI."""
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)

        # Header badge row
        badge_layout = QHBoxLayout()
        badge_layout.setSpacing(6)

        self.badge_icon = QLabel("💬", self)
        self.badge_icon.setObjectName("subtitleIcon")
        badge_layout.addWidget(self.badge_icon)

        self.badge_label = QLabel("ENGLISH SUBTITLES", self)
        self.badge_label.setObjectName("subtitleBadge")
        font_badge = QFont("Segoe UI", 8)
        font_badge.setBold(True)
        self.badge_label.setFont(font_badge)
        badge_layout.addWidget(self.badge_label)

        badge_layout.addStretch()

        self.lang_indicator = QLabel("EN", self)
        self.lang_indicator.setObjectName("subtitleLangBadge")
        self.lang_indicator.setFont(font_badge)
        badge_layout.addWidget(self.lang_indicator)

        layout.addLayout(badge_layout)

        # Main subtitle text label
        self.text_label = QLabel(self)
        self.text_label.setObjectName("subtitleText")
        self.text_label.setWordWrap(True)
        font_text = QFont("Segoe UI", 10)
        font_text.setBold(True)
        self.text_label.setFont(font_text)
        self.text_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.addWidget(self.text_label)

        self._apply_style()

    def _apply_style(self) -> None:
        """Apply high-contrast dark glassmorphic styling."""
        self.setStyleSheet(f"""
            #subtitleWidget {{
                background-color: rgba(10, 15, 30, 0.92);
                border: 1px solid rgba(72, 202, 228, 0.55);
                border-radius: 8px;
            }}
            #subtitleBadge {{
                color: {self._palette.accent_secondary};
                letter-spacing: 0.5px;
            }}
            #subtitleLangBadge {{
                color: {self._palette.accent_primary};
                background-color: rgba(72, 202, 228, 0.15);
                border-radius: 3px;
                padding: 1px 4px;
            }}
            #subtitleText {{
                color: #FFFFFF;
                line-height: 1.35;
            }}
        """)

    def set_palette(self, palette: ThemePalette) -> None:
        """Update palette theme."""
        self._palette = palette
        self._apply_style()

    def display_speech_subtitles(
        self,
        english_text: str,
        duration_seconds: float = 3.0,
        is_translation: bool = False,
    ) -> None:
        """Display synchronized English subtitles during speech playback.

        Args:
            english_text: English subtitle text (original or translated).
            duration_seconds: Total expected playback duration.
            is_translation: True if text was translated from Japanese.
        """
        self._chunk_timer.stop()
        self._hold_timer.stop()

        clean_text = english_text.strip()
        if not clean_text:
            self.clear_subtitles()
            return

        if is_translation:
            self.badge_label.setText("ENGLISH SUBTITLES (JA → EN)")
        else:
            self.badge_label.setText("ENGLISH SUBTITLES")

        self._chunks = chunk_subtitle_text(clean_text, max_chunk_chars=75)
        self._current_chunk_idx = 0
        self._total_duration = max(1.0, float(duration_seconds))

        self.show()
        self._render_current_chunk()

    def _render_current_chunk(self) -> None:
        """Render the current subtitle chunk and schedule the next transition."""
        if not self._chunks or self._current_chunk_idx >= len(self._chunks):
            # Audio finished; hold final chunk for 2.0s before clearing
            self._hold_timer.start(2000)
            return

        current_text = self._chunks[self._current_chunk_idx]
        self.text_label.setText(current_text)
        self.chunk_advanced.emit(current_text)

        # Allocate timing across chunks based on character length fraction
        total_chars = sum(len(c) for c in self._chunks) or 1
        fraction = len(current_text) / total_chars
        chunk_ms = int(max(1500, self._total_duration * 1000 * fraction))

        self._chunk_timer.start(chunk_ms)

    def _advance_chunk(self) -> None:
        """Advance to the next chunk in sequence."""
        self._current_chunk_idx += 1
        self._render_current_chunk()

    def show_playback_cue(self, cue) -> None:
        """Render only the phrase selected by the playback clock."""
        self._chunk_timer.stop()
        self._hold_timer.stop()
        if cue is None:
            if not self.isHidden() or self.text_label.text():
                self.clear_subtitles()
            return
        if self.isHidden() or self.text_label.text() != cue.text:
            self.badge_label.setText("ENGLISH SUBTITLES (JA → EN)" if cue.translated else "ENGLISH SUBTITLES")
            self.text_label.setText(cue.text)
            self.show()
            self.chunk_advanced.emit(cue.text)

    def clear_subtitles(self) -> None:
        """Immediately clear and hide the subtitle display."""
        self._chunk_timer.stop()
        self._hold_timer.stop()
        self._chunks = []
        self._current_chunk_idx = 0
        self.text_label.clear()
        self.hide()
        self.subtitle_cleared.emit()
