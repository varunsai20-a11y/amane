"""Character Rendering Abstraction and Anime Placeholder for Amane Desktop Companion.

Implements:
- CharacterState enum (IDLE, LISTENING, THINKING, SPEAKING, HAPPY, ERROR).
- BaseCharacterRenderer abstract interface supporting future Live2D model integration.
- PlaceholderCharacterRenderer: Procedural anime avatar with silver hair, blue highlights,
  bright blue eyes, animated breathing, natural blinking, and state-reactive ambient aura.
"""

from __future__ import annotations

import math
import random
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState
from amane.desktop.themes import DARK_PALETTE, ThemePalette

__all__ = [
    "BaseCharacterRenderer",
    "CharacterState",
    "PlaceholderCharacterRenderer",
]


class PlaceholderCharacterRenderer(BaseCharacterRenderer):
    """Procedural vector anime avatar representing Amane's canonical visual identity.

    Features:
    - Long silver/white hair with subtle cyan/blue highlights.
    - Bright electric blue eyes.
    - Futuristic white and silver outfit with electric blue & cyan accents.
    - Gentle idle breathing and natural blinking timers.
    - State-reactive mouth shapes, eye expressions, and ambient energy halos.
    - Reduced motion support.
    - Clearly identified as a visual placeholder for future Live2D model assets.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        # Animation state
        self._tick: float = 0.0
        self._breath_phase: float = 0.0
        self._is_blinking: bool = False
        self._blink_progress: float = 0.0
        self._speak_cycle: float = 0.0

        # Animation timer (30 FPS for smooth, efficient, low-overhead animation)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 FPS
        self._anim_timer.timeout.connect(self._on_animation_tick)
        self._anim_timer.start()

        # Blinking control timer
        self._blink_timer = QTimer(self)
        self._blink_timer.setSingleShot(True)
        self._blink_timer.timeout.connect(self._trigger_blink)
        self._schedule_next_blink()

    @property
    def is_placeholder(self) -> bool:
        return True

    def set_reduced_motion(self, reduced: bool) -> None:
        """Toggle reduced motion mode; pause idle breathing when enabled."""
        super().set_reduced_motion(reduced)
        if reduced:
            self._anim_timer.stop()
        else:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        self.update()

    def _schedule_next_blink(self) -> None:
        """Schedule natural random blink interval (2.5 to 5.5 seconds)."""
        if self._reduced_motion:
            return
        interval_ms = random.randint(2500, 5500)
        self._blink_timer.start(interval_ms)

    def _trigger_blink(self) -> None:
        """Start blink animation sequence."""
        if self._reduced_motion:
            return
        self._is_blinking = True
        self._blink_progress = 0.0

    def _on_animation_tick(self) -> None:
        """Progress breathing cycle and blink dynamics."""
        if self._reduced_motion:
            return

        self._tick += 0.033
        # Breathing period: ~3.8 seconds
        self._breath_phase = math.sin(self._tick * 1.65) * 0.5 + 0.5

        # Handle speaking mouth cycle
        if self._state == CharacterState.SPEAKING:
            self._speak_cycle = math.sin(self._tick * 8.0) * 0.5 + 0.5
        else:
            self._speak_cycle = 0.0

        # Handle blinking progression (total duration ~180ms)
        if self._is_blinking:
            self._blink_progress += 0.18
            if self._blink_progress >= 1.0:
                self._is_blinking = False
                self._blink_progress = 0.0
                self._schedule_next_blink()

        self.update()

    # -------------------------------------------------------------------------
    # Vector Painting Routine
    # -------------------------------------------------------------------------

    def paintEvent(self, event: Any) -> None:
        """Render complete vector anime character composition."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w = self.width()
        h = self.height()

        # Responsive scaling relative to reference dimensions (240x320)
        scale = min(w / 240.0, h / 320.0)
        cx = w / 2.0
        # Breathing offset: 0 to 3.5px subtle vertical shift
        breath_y = (self._breath_phase * 3.5 - 1.75) * scale if not self._reduced_motion else 0.0
        cy = (h * 0.48) + breath_y

        # 1. State-reactive ambient energy halo (background)
        self._draw_ambient_aura(painter, cx, cy, scale)

        # 2. Back Hair Layers
        self._draw_back_hair(painter, cx, cy, scale)

        # 3. Futuristic High-Collar Outfit & Shoulders
        self._draw_outfit_and_shoulders(painter, cx, cy, scale)

        # 4. Neck and Cyber Choker Pendant
        self._draw_neck_and_pendant(painter, cx, cy, scale)

        # 5. Face and Head Base
        self._draw_face(painter, cx, cy, scale)

        # 6. Expressive Eyes & Eyebrows (State Reactive & Blinking)
        self._draw_eyes_and_brows(painter, cx, cy, scale)

        # 7. Nose & Mouth (State Reactive)
        self._draw_nose_and_mouth(painter, cx, cy, scale)

        # 8. Front Fringe, Bangs & Silver Side Strands with Cyan Highlights
        self._draw_front_hair(painter, cx, cy, scale)

        # 9. Visual Placeholder Disclaimer Badge
        self._draw_placeholder_badge(painter, w, h, scale)

    def _draw_ambient_aura(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render soft aura glowing according to character state."""
        aura_colors: dict[CharacterState, QColor] = {
            CharacterState.IDLE: QColor(0, 180, 216, 35),       # Cyan glow
            CharacterState.LISTENING: QColor(30, 144, 255, 65),  # Electric blue pulse
            CharacterState.THINKING: QColor(155, 89, 182, 60),   # Violet focus
            CharacterState.SPEAKING: QColor(38, 208, 124, 60),   # Vibrant teal
            CharacterState.HAPPY: QColor(255, 183, 3, 65),       # Warm golden energy
            CharacterState.ERROR: QColor(230, 57, 70, 70),       # Urgent red aura
        }
        aura_color = aura_colors.get(self._state, QColor(0, 180, 216, 35))

        radius = 85.0 * s
        if self._state == CharacterState.LISTENING and not self._reduced_motion:
            radius += math.sin(self._tick * 5.0) * 4.0 * s

        grad = QRadialGradient(QPointF(cx, cy - 20 * s), radius)
        grad.setColorAt(0.0, aura_color)
        grad.setColorAt(0.65, QColor(aura_color.red(), aura_color.green(), aura_color.blue(), 15))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))

        painter.save()
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QRectF(cx - radius, (cy - 20 * s) - radius, radius * 2, radius * 2))
        painter.restore()

    def _draw_back_hair(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render long flowing silver/white back hair with subtle cyan tints."""
        painter.save()

        # Silver-white linear gradient for hair depth
        hair_grad = QLinearGradient(cx, cy - 70 * s, cx, cy + 120 * s)
        hair_grad.setColorAt(0.0, QColor(245, 248, 255))
        hair_grad.setColorAt(0.65, QColor(220, 230, 245))
        hair_grad.setColorAt(1.0, QColor(180, 210, 235))  # Subtle cyan-blue gradient at tips

        painter.setBrush(QBrush(hair_grad))
        painter.setPen(QPen(QColor(160, 185, 210, 180), 1.0 * s))

        # Main back hair silhouette
        path = QPainterPath()
        path.moveTo(cx - 55 * s, cy - 40 * s)
        path.cubicTo(cx - 75 * s, cy + 10 * s, cx - 65 * s, cy + 90 * s, cx - 45 * s, cy + 115 * s)
        path.quadTo(cx, cy + 122 * s, cx + 45 * s, cy + 115 * s)
        path.cubicTo(cx + 65 * s, cy + 90 * s, cx + 75 * s, cy + 10 * s, cx + 55 * s, cy - 40 * s)
        path.closeSubpath()
        painter.drawPath(path)

        # Twin long silver side-tails flanking shoulders
        tail_left = QPainterPath()
        tail_left.moveTo(cx - 45 * s, cy - 20 * s)
        tail_left.cubicTo(cx - 90 * s, cy + 30 * s, cx - 85 * s, cy + 95 * s, cx - 60 * s, cy + 125 * s)
        tail_left.quadTo(cx - 52 * s, cy + 95 * s, cx - 45 * s, cy + 50 * s)
        tail_left.closeSubpath()
        painter.drawPath(tail_left)

        tail_right = QPainterPath()
        tail_right.moveTo(cx + 45 * s, cy - 20 * s)
        tail_right.cubicTo(cx + 90 * s, cy + 30 * s, cx + 85 * s, cy + 95 * s, cx + 60 * s, cy + 125 * s)
        tail_right.quadTo(cx + 52 * s, cy + 95 * s, cx + 45 * s, cy + 50 * s)
        tail_right.closeSubpath()
        painter.drawPath(tail_right)

        painter.restore()

    def _draw_outfit_and_shoulders(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render futuristic white/silver outfit with electric cyan panel lines."""
        painter.save()

        # White/silver jacket body
        outfit_grad = QLinearGradient(cx, cy + 35 * s, cx, cy + 120 * s)
        outfit_grad.setColorAt(0.0, QColor(250, 252, 255))
        outfit_grad.setColorAt(0.8, QColor(230, 238, 248))
        outfit_grad.setColorAt(1.0, QColor(210, 222, 238))

        painter.setBrush(QBrush(outfit_grad))
        painter.setPen(QPen(QColor(170, 190, 215), 1.2 * s))

        body_path = QPainterPath()
        body_path.moveTo(cx - 28 * s, cy + 38 * s)
        body_path.cubicTo(cx - 60 * s, cy + 45 * s, cx - 85 * s, cy + 70 * s, cx - 95 * s, cy + 120 * s)
        body_path.lineTo(cx + 95 * s, cy + 120 * s)
        body_path.cubicTo(cx + 85 * s, cy + 70 * s, cx + 60 * s, cy + 45 * s, cx + 28 * s, cy + 38 * s)
        body_path.closeSubpath()
        painter.drawPath(body_path)

        # High futuristic collar (V-cut inner neck)
        collar_path = QPainterPath()
        collar_path.moveTo(cx - 26 * s, cy + 35 * s)
        collar_path.lineTo(cx, cy + 58 * s)
        collar_path.lineTo(cx + 26 * s, cy + 35 * s)
        collar_path.lineTo(cx + 22 * s, cy + 42 * s)
        collar_path.lineTo(cx, cy + 64 * s)
        collar_path.lineTo(cx - 22 * s, cy + 42 * s)
        collar_path.closeSubpath()

        painter.setBrush(QBrush(QColor(11, 19, 43)))  # Deep navy contrast
        painter.setPen(QPen(QColor(0, 180, 216), 1.0 * s))  # Cyan piping
        painter.drawPath(collar_path)

        # Cyan shoulder energy stripes
        painter.setPen(QPen(QColor(0, 180, 216, 220), 2.0 * s))
        painter.drawLine(QPointF(cx - 45 * s, cy + 52 * s), QPointF(cx - 82 * s, cy + 85 * s))
        painter.drawLine(QPointF(cx + 45 * s, cy + 52 * s), QPointF(cx + 82 * s, cy + 85 * s))

        painter.restore()

    def _draw_neck_and_pendant(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render character neck and cyan luminous cyber-core pendant."""
        painter.save()

        # Skin tone for neck
        skin_color = QColor(255, 238, 230)
        painter.setBrush(QBrush(skin_color))
        painter.setPen(Qt.NoPen)

        neck = QPainterPath()
        neck.moveTo(cx - 12 * s, cy + 15 * s)
        neck.lineTo(cx - 14 * s, cy + 45 * s)
        neck.quadTo(cx, cy + 48 * s, cx + 14 * s, cy + 45 * s)
        neck.lineTo(cx + 12 * s, cy + 15 * s)
        neck.closeSubpath()
        painter.drawPath(neck)

        # Cyan cyber choker band
        choker_path = QPainterPath()
        choker_path.moveTo(cx - 13 * s, cy + 35 * s)
        choker_path.quadTo(cx, cy + 41 * s, cx + 13 * s, cy + 35 * s)
        choker_path.quadTo(cx, cy + 45 * s, cx - 13 * s, cy + 35 * s)
        painter.setBrush(QBrush(QColor(0, 180, 216)))
        painter.drawPath(choker_path)

        # Glowing cyan core gem/pendant
        gem_rect = QRectF(cx - 4 * s, cy + 42 * s, 8 * s, 8 * s)
        state_gem_colors = {
            CharacterState.IDLE: QColor(0, 180, 216),
            CharacterState.LISTENING: QColor(72, 202, 228),
            CharacterState.THINKING: QColor(165, 105, 225),
            CharacterState.SPEAKING: QColor(46, 213, 115),
            CharacterState.HAPPY: QColor(255, 190, 11),
            CharacterState.ERROR: QColor(255, 71, 87),
        }
        gem_color = state_gem_colors.get(self._state, QColor(0, 180, 216))

        painter.setBrush(QBrush(gem_color))
        painter.setPen(QPen(QColor(255, 255, 255, 200), 1.0 * s))
        painter.drawRoundedRect(gem_rect, 2 * s, 2 * s)

        painter.restore()

    def _draw_face(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render anime head and jawline."""
        painter.save()

        skin_color = QColor(255, 245, 240)
        painter.setBrush(QBrush(skin_color))
        painter.setPen(QPen(QColor(230, 200, 190, 120), 0.8 * s))

        # Soft anime chin and jaw curve
        face = QPainterPath()
        face.moveTo(cx - 36 * s, cy - 25 * s)
        face.cubicTo(cx - 38 * s, cy + 5 * s, cx - 25 * s, cy + 22 * s, cx, cy + 34 * s)
        face.cubicTo(cx + 25 * s, cy + 22 * s, cx + 38 * s, cy + 5 * s, cx + 36 * s, cy - 25 * s)
        face.closeSubpath()
        painter.drawPath(face)

        # Cheerful rosy blush cheeks
        blush_color = QColor(255, 175, 175, 75 if self._state != CharacterState.HAPPY else 140)
        painter.setBrush(QBrush(blush_color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QRectF(cx - 30 * s, cy + 4 * s, 14 * s, 8 * s))
        painter.drawEllipse(QRectF(cx + 16 * s, cy + 4 * s, 14 * s, 8 * s))

        painter.restore()

    def _draw_eyes_and_brows(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render bright electric blue eyes with state reactions and blinking."""
        painter.save()

        # Eye center positions
        left_x = cx - 18 * s
        right_x = cx + 18 * s
        eye_y = cy - 4 * s

        # Blinking calculation: open ratio from 1.0 (fully open) to 0.0 (closed)
        if self._is_blinking:
            # Symmetrical open-close curve
            open_ratio = max(0.05, 1.0 - math.sin(self._blink_progress * math.pi))
        elif self._state == CharacterState.HAPPY:
            # Happy smiling closed curved eyes (^ ^)
            open_ratio = 0.05
        else:
            open_ratio = 1.0

        eye_w = 14 * s
        eye_h = 18 * s * open_ratio

        for side_x in (left_x, right_x):
            if open_ratio < 0.15:
                # Closed blinking eye: cute upward anime eyelash arc
                arc_path = QPainterPath()
                arc_path.moveTo(side_x - 7 * s, eye_y + 2 * s)
                arc_path.quadTo(side_x, eye_y - 3 * s, side_x + 7 * s, eye_y + 2 * s)
                painter.setPen(QPen(QColor(11, 19, 43), 2.0 * s, Qt.SolidLine, Qt.RoundCap))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(arc_path)
            else:
                # Open Eye: Eye White
                painter.setBrush(QBrush(QColor(255, 255, 255)))
                painter.setPen(QPen(QColor(200, 215, 230, 160), 0.6 * s))
                eye_rect = QRectF(side_x - eye_w / 2, eye_y - eye_h / 2, eye_w, eye_h)
                painter.drawEllipse(eye_rect)

                # Vibrant Electric Blue Iris Gradient
                iris_grad = QLinearGradient(side_x, eye_y - eye_h / 2, side_x, eye_y + eye_h / 2)
                iris_grad.setColorAt(0.0, QColor(0, 119, 182))   # Deep sapphire
                iris_grad.setColorAt(0.5, QColor(0, 180, 216))   # Vivid electric cyan
                iris_grad.setColorAt(1.0, QColor(144, 224, 239)) # Bright cyan highlight

                iris_w = eye_w * 0.8
                iris_h = eye_h * 0.92
                iris_rect = QRectF(side_x - iris_w / 2, eye_y - iris_h / 2, iris_w, iris_h)
                painter.setBrush(QBrush(iris_grad))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(iris_rect)

                # Pupil (Dark navy)
                painter.setBrush(QBrush(QColor(11, 19, 43)))
                pupil_size = iris_w * 0.45
                painter.drawEllipse(QRectF(side_x - pupil_size / 2, eye_y - pupil_size / 2, pupil_size, pupil_size))

                # Pure white sparkle catchlights
                painter.setBrush(QBrush(QColor(255, 255, 255)))
                painter.drawEllipse(QRectF(side_x - iris_w * 0.28, eye_y - iris_h * 0.28, 3.2 * s, 3.2 * s))
                painter.drawEllipse(QRectF(side_x + iris_w * 0.12, eye_y + iris_h * 0.12, 1.8 * s, 1.8 * s))

                # Top Eyelash line
                lash_path = QPainterPath()
                lash_path.moveTo(side_x - eye_w * 0.55, eye_y - eye_h * 0.42)
                lash_path.quadTo(side_x, eye_y - eye_h * 0.58, side_x + eye_w * 0.55, eye_y - eye_h * 0.38)
                painter.setPen(QPen(QColor(11, 19, 43), 2.2 * s, Qt.SolidLine, Qt.RoundCap))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(lash_path)

        # Eyebrows (subtle cyan/silver)
        painter.setPen(QPen(QColor(140, 180, 210), 1.4 * s, Qt.SolidLine, Qt.RoundCap))
        brow_y = cy - 17 * s

        # Left eyebrow
        left_brow = QPainterPath()
        if self._state == CharacterState.THINKING:
            left_brow.moveTo(left_x - 7 * s, brow_y + 2 * s)
            left_brow.lineTo(left_x + 7 * s, brow_y - 2 * s)
        else:
            left_brow.moveTo(left_x - 7 * s, brow_y)
            left_brow.quadTo(left_x, brow_y - 2 * s, left_x + 7 * s, brow_y - 1 * s)
        painter.drawPath(left_brow)

        # Right eyebrow
        right_brow = QPainterPath()
        if self._state == CharacterState.THINKING:
            right_brow.moveTo(right_x - 7 * s, brow_y - 2 * s)
            right_brow.lineTo(right_x + 7 * s, brow_y + 1 * s)
        else:
            right_brow.moveTo(right_x - 7 * s, brow_y - 1 * s)
            right_brow.quadTo(right_x, brow_y - 2 * s, right_x + 7 * s, brow_y)
        painter.drawPath(right_brow)

        painter.restore()

    def _draw_nose_and_mouth(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render delicate nose dot and state-reactive expressive mouth."""
        painter.save()

        # Delicate anime nose
        painter.setPen(QPen(QColor(220, 180, 170), 1.2 * s))
        painter.drawPoint(QPointF(cx, cy + 9 * s))

        # Expressive mouth geometry
        mouth_path = QPainterPath()
        mouth_y = cy + 18 * s

        if self._state == CharacterState.SPEAKING:
            # Animated talking mouth with open cycle
            open_h = (4.0 + self._speak_cycle * 5.0) * s
            mouth_rect = QRectF(cx - 5 * s, mouth_y - open_h / 2, 10 * s, open_h)
            painter.setBrush(QBrush(QColor(230, 80, 95)))
            painter.setPen(QPen(QColor(180, 50, 65), 1.0 * s))
            painter.drawEllipse(mouth_rect)
            painter.restore()
            return
        elif self._state == CharacterState.HAPPY:
            # Warm smiling open mouth
            mouth_path.moveTo(cx - 6 * s, mouth_y - 1 * s)
            mouth_path.quadTo(cx, mouth_y + 5 * s, cx + 6 * s, mouth_y - 1 * s)
            mouth_path.closeSubpath()
            painter.setBrush(QBrush(QColor(240, 100, 110)))
            painter.setPen(QPen(QColor(180, 60, 70), 1.0 * s))
            painter.drawPath(mouth_path)
            painter.restore()
            return
        elif self._state == CharacterState.ERROR:
            # Troubled / attention straight mouth
            mouth_path.moveTo(cx - 5 * s, mouth_y + 1 * s)
            mouth_path.lineTo(cx + 5 * s, mouth_y + 1 * s)
        else:
            # Idle / calm friendly slight smile
            mouth_path.moveTo(cx - 4.5 * s, mouth_y)
            mouth_path.quadTo(cx, mouth_y + 1.8 * s, cx + 4.5 * s, mouth_y)

        painter.setPen(QPen(QColor(200, 90, 100), 1.4 * s, Qt.SolidLine, Qt.RoundCap))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(mouth_path)

        painter.restore()

    def _draw_front_hair(self, painter: QPainter, cx: float, cy: float, s: float) -> None:
        """Render front silver bangs with cyan inner highlight streaks."""
        painter.save()

        # Front hair gradient (Pure silver-white to very soft platinum blue)
        front_grad = QLinearGradient(cx, cy - 70 * s, cx, cy + 20 * s)
        front_grad.setColorAt(0.0, QColor(255, 255, 255))
        front_grad.setColorAt(0.7, QColor(242, 246, 255))
        front_grad.setColorAt(1.0, QColor(225, 238, 252))

        painter.setBrush(QBrush(front_grad))
        painter.setPen(QPen(QColor(180, 205, 230), 1.0 * s))

        # Main front bangs cluster
        bangs = QPainterPath()
        bangs.moveTo(cx - 40 * s, cy - 35 * s)
        # Left side fringe
        bangs.cubicTo(cx - 44 * s, cy - 10 * s, cx - 40 * s, cy + 18 * s, cx - 35 * s, cy + 30 * s)
        bangs.lineTo(cx - 31 * s, cy + 10 * s)
        # Left-center strand
        bangs.lineTo(cx - 18 * s, cy + 16 * s)
        bangs.lineTo(cx - 14 * s, cy - 2 * s)
        # Center sharp anime bang
        bangs.lineTo(cx, cy + 14 * s)
        bangs.lineTo(cx + 6 * s, cy - 4 * s)
        # Right-center strand
        bangs.lineTo(cx + 18 * s, cy + 18 * s)
        bangs.lineTo(cx + 22 * s, cy + 8 * s)
        # Right side fringe
        bangs.cubicTo(cx + 38 * s, cy + 18 * s, cx + 44 * s, cy - 10 * s, cx + 40 * s, cy - 35 * s)
        # Top crown curve
        bangs.quadTo(cx, cy - 60 * s, cx - 40 * s, cy - 35 * s)
        bangs.closeSubpath()
        painter.drawPath(bangs)

        # Glowing Electric Cyan Inner Highlights (Signature trait of Amane)
        painter.setPen(QPen(QColor(0, 180, 216, 200), 1.8 * s, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(cx - 34 * s, cy - 10 * s), QPointF(cx - 30 * s, cy + 24 * s))
        painter.drawLine(QPointF(cx + 34 * s, cy - 10 * s), QPointF(cx + 30 * s, cy + 24 * s))
        painter.drawLine(QPointF(cx - 10 * s, cy - 5 * s), QPointF(cx - 4 * s, cy + 10 * s))

        painter.restore()

    def _draw_placeholder_badge(self, painter: QPainter, w: int, h: int, s: float) -> None:
        """Render distinct disclaimer indicating this is a procedural avatar placeholder."""
        painter.save()

        badge_w = min(140.0 * s, w - 20)
        badge_h = 16.0 * s
        badge_x = (w - badge_w) / 2.0
        badge_y = h - badge_h - (6 * s)

        badge_rect = QRectF(badge_x, badge_y, badge_w, badge_h)

        # Frosted glass background
        painter.setBrush(QColor(11, 19, 43, 190))
        painter.setPen(QPen(QColor(72, 202, 228, 140), 0.8 * s))
        painter.drawRoundedRect(badge_rect, 4 * s, 4 * s)

        # Monospace badge text
        painter.setPen(QColor(224, 251, 252, 220))
        font = painter.font()
        font.setFamily("Segoe UI")
        font.setPixelSize(int(max(8, 8.5 * s)))
        font.setBold(True)
        painter.setFont(font)

        painter.drawText(badge_rect, Qt.AlignCenter, "PLACEHOLDER RENDERER")

        painter.restore()
