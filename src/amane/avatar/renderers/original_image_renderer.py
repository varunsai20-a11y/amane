"""Original Image Character Renderer for Amane Desktop Companion.

Renders user-imported character artwork with absolute fidelity to the core design principles:
- THE IMPORTED IMAGE MUST REMAIN UNCHANGED.
- Seamless desktop floating with transparent background and high-DPI scaling.
- Non-destructive display mode support: original asset vs processed transparent asset.
- Subtle desktop hover animation (+/- 2px vertical float) with reduced-motion support.
- Smooth cross-fade transition on image/profile swap.
- Aspect ratio strictly preserved under any window dimensions.
- Native alpha transparency preservation.
- Ambient state aura rendered strictly OUTSIDE / BEHIND the artwork.
- Graceful error fallback if asset is missing or unreadable on disk.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState

logger = logging.getLogger(__name__)


class OriginalImageRenderer(BaseCharacterRenderer):
    """Renders user-imported anime character artwork with 100% byte fidelity and polished desktop floating."""

    def __init__(
        self,
        profile: CharacterProfile | None = None,
        asset_path: Path | str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        self._profile: CharacterProfile | None = profile
        if profile is not None:
            eff_path = profile.get_effective_asset_path()
            self._asset_path: Path | None = Path(eff_path) if eff_path else None
        elif asset_path is not None:
            self._asset_path = Path(asset_path)
        else:
            self._asset_path = None

        self._pixmap: QPixmap | None = None
        self._prev_pixmap: QPixmap | None = None
        self._load_error: str | None = None

        # Floating hover animation & cross-fade transition
        self._hover_phase: float = 0.0
        self._fade_alpha: float = 1.0

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 FPS
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._anim_timer.start()

        self._load_image()

    @property
    def is_placeholder(self) -> bool:
        """Original image is not a procedural placeholder."""
        return False

    @property
    def is_original_image(self) -> bool:
        """Confirm original image renderer identity."""
        return True

    @property
    def profile(self) -> CharacterProfile | None:
        """Currently loaded character profile."""
        return self._profile

    @property
    def asset_path(self) -> Path | None:
        """Path to stored asset file."""
        return self._asset_path

    def set_reduced_motion(self, reduced: bool) -> None:
        """Toggle reduced motion mode; pause hover animation when enabled."""
        super().set_reduced_motion(reduced)
        if reduced:
            self._hover_phase = 0.0
            self._anim_timer.stop()
        else:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        self.update()

    def set_profile(self, profile: CharacterProfile) -> None:
        """Switch character profile and reload image asset with smooth transition."""
        self._profile = profile
        eff_path = profile.get_effective_asset_path()
        new_path = Path(eff_path) if eff_path else None

        if new_path != self._asset_path or self._pixmap is None:
            if self._pixmap is not None:
                self._prev_pixmap = self._pixmap
                self._fade_alpha = 0.0
            self._asset_path = new_path
            self._load_image()
            self.update()

    def reload(self) -> None:
        """Reload the current asset (e.g. after background removal processing)."""
        if self._profile:
            eff_path = self._profile.get_effective_asset_path()
            self._asset_path = Path(eff_path) if eff_path else None
        if self._pixmap is not None:
            self._prev_pixmap = self._pixmap
            self._fade_alpha = 0.0
        self._load_image()
        self.update()

    def _on_anim_tick(self) -> None:
        """Update subtle hover oscillation and fade transition progress."""
        need_update = False

        if not self._reduced_motion:
            # Gentle 0.5 Hz hover oscillation
            self._hover_phase += 0.04
            if self._hover_phase > 2.0 * math.pi:
                self._hover_phase -= 2.0 * math.pi
            need_update = True

        if self._fade_alpha < 1.0:
            self._fade_alpha = min(1.0, self._fade_alpha + 0.12)
            if self._fade_alpha >= 1.0:
                self._prev_pixmap = None
            need_update = True

        if need_update:
            self.update()

    def _load_image(self) -> None:
        """Load image from asset_path without altering the source file."""
        self._load_error = None
        self._pixmap = None

        if not self._asset_path:
            self._load_error = "No asset path provided."
            return

        if not self._asset_path.is_file():
            self._load_error = f"Asset file not found:\n{self._asset_path.name}"
            logger.warning("OriginalImageRenderer: Asset file not found: %s", self._asset_path)
            return

        try:
            pixmap = QPixmap(str(self._asset_path))
            if pixmap.isNull():
                self._load_error = f"Failed to load image:\n{self._asset_path.name}"
                logger.error("OriginalImageRenderer: QPixmap failed to load %s", self._asset_path)
            else:
                self._pixmap = pixmap
                logger.debug(
                    "OriginalImageRenderer: Loaded %dx%d image for profile '%s'",
                    pixmap.width(),
                    pixmap.height(),
                    self._profile.name if self._profile else self._asset_path.name,
                )
        except Exception as exc:
            self._load_error = f"Error loading image:\n{exc}"
            logger.error("OriginalImageRenderer exception loading %s: %s", self._asset_path, exc)

    def paintEvent(self, event: Any) -> None:
        """Paint character artwork with smooth scaling, subtle hover, and ambient glow."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w = self.width()
        h = self.height()

        # Handle missing or corrupted asset gracefully
        if self._load_error or self._pixmap is None or self._pixmap.isNull():
            self._paint_error_fallback(painter, w, h)
            return

        # 1. Paint subtle ambient aura OUTSIDE/BEHIND the artwork
        self._paint_ambient_glow(painter, w, h)

        # 2. Compute aspect-ratio preserved destination rectangle
        orig_w = self._pixmap.width()
        orig_h = self._pixmap.height()

        if orig_w <= 0 or orig_h <= 0:
            return

        # Margins for ambient aura breathing room
        margin_x = 10
        margin_y = 12
        avail_w = max(10, w - margin_x * 2)
        avail_h = max(10, h - margin_y * 2)

        scale = min(avail_w / orig_w, avail_h / orig_h)
        dest_w = int(orig_w * scale)
        dest_h = int(orig_h * scale)

        # Subtle floating hover offset (+/- 2.0 px vertical bobbing)
        hover_offset = 0.0
        if not self._reduced_motion:
            hover_offset = 2.0 * math.sin(self._hover_phase)

        dest_x = (w - dest_w) // 2
        dest_y = int(h - dest_h - margin_y + hover_offset)

        target_rect = QRect(dest_x, dest_y, dest_w, dest_h)

        # 3. Draw with smooth cross-fade if transitioning
        if self._prev_pixmap is not None and not self._prev_pixmap.isNull() and self._fade_alpha < 1.0:
            # Draw previous pixmap fading out
            prev_scale = min(avail_w / self._prev_pixmap.width(), avail_h / self._prev_pixmap.height())
            pw = int(self._prev_pixmap.width() * prev_scale)
            ph = int(self._prev_pixmap.height() * prev_scale)
            px = (w - pw) // 2
            py = int(h - ph - margin_y + hover_offset)
            painter.setOpacity(1.0 - self._fade_alpha)
            painter.drawPixmap(QRect(px, py, pw, ph), self._prev_pixmap)

            # Draw current pixmap fading in
            painter.setOpacity(self._fade_alpha)
            painter.drawPixmap(target_rect, self._pixmap)
            painter.setOpacity(1.0)
        else:
            painter.drawPixmap(target_rect, self._pixmap)

    def _paint_ambient_glow(self, painter: QPainter, width: int, height: int) -> None:
        """Render soft radial aura strictly in the background outside the character."""
        cx = width / 2.0
        cy = height * 0.55
        radius = min(width, height) * 0.52

        glow_colors: dict[CharacterState, QColor] = {
            CharacterState.IDLE: QColor(0, 180, 216, 28),
            CharacterState.LISTENING: QColor(30, 144, 255, 38),
            CharacterState.THINKING: QColor(155, 89, 182, 38),
            CharacterState.SPEAKING: QColor(38, 208, 124, 38),
            CharacterState.HAPPY: QColor(255, 183, 3, 40),
            CharacterState.ERROR: QColor(230, 57, 70, 42),
        }
        glow_color = glow_colors.get(self._state, QColor(0, 180, 216, 28))

        grad = QRadialGradient(QPointF(cx, cy), radius)
        grad.setColorAt(0.0, glow_color)
        grad.setColorAt(0.7, QColor(glow_color.red(), glow_color.green(), glow_color.blue(), 10))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))

        painter.save()
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))
        painter.restore()

    def _paint_error_fallback(self, painter: QPainter, width: int, height: int) -> None:
        """Render a neat, non-crashing warning card if an asset is missing or corrupt."""
        painter.save()

        # Background card
        painter.setBrush(QColor(28, 37, 65, 200))
        painter.setPen(QColor(230, 57, 70, 180))
        card_rect = QRect(12, 12, width - 24, height - 24)
        painter.drawRoundedRect(card_rect, 12, 12)

        # Warning icon
        painter.setPen(QColor(230, 57, 70))
        font_warn = QFont("Segoe UI", 16)
        font_warn.setBold(True)
        painter.setFont(font_warn)
        painter.drawText(card_rect.adjusted(0, 20, 0, 0), Qt.AlignHCenter | Qt.AlignTop, "⚠")

        # Title
        painter.setPen(QColor(255, 255, 255))
        font_title = QFont("Segoe UI", 10)
        font_title.setBold(True)
        painter.setFont(font_title)
        title = self._profile.name if self._profile else "Avatar Missing"
        painter.drawText(card_rect.adjusted(8, 60, -8, 0), Qt.AlignHCenter | Qt.AlignTop, title)

        # Error detail
        painter.setPen(QColor(148, 163, 184))
        font_desc = QFont("Segoe UI", 8)
        painter.setFont(font_desc)
        err_msg = self._load_error or "Asset file could not be loaded."
        painter.drawText(
            card_rect.adjusted(12, 90, -12, -12),
            Qt.AlignHCenter | Qt.TextWordWrap,
            err_msg,
        )

        painter.restore()
