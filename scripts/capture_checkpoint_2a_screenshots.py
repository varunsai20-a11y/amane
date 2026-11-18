"""Generate physical Windows acceptance screenshots for Checkpoint 2A.

Demonstrates:
1. Authentic transparent character artwork import and byte-level verification.
2. The Appearance Dialog showcasing profile selection, live preview, and action controls.
3. Floating companion window rendering the imported anime artwork with transparency and ambient aura.
4. Composite desktop showcase demonstrating companion, overlay, and appearance manager.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import sys
from pathlib import Path

# Preload ICU on Windows
if sys.platform == "win32":
    try:
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception as e:
        print(f"ICU preload note: {e}")

from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.importer import AvatarImporter
from amane.avatar.library import AvatarLibrary
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import CharacterState
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer
from amane.desktop.appearance_dialog import AppearanceDialog
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.interaction_overlay import InteractionOverlay
from amane.desktop.settings import CompanionSettings
from amane.desktop.themes import DARK_PALETTE, resolve_theme


def generate_sample_anime_character(path: Path) -> str:
    """Generate a high-quality stylized anime character with transparency for physical testing."""
    w, h = 320, 480
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    cy = int(h * 0.45)

    # 1. Back hair (lavender-silver flowing hair)
    draw.polygon(
        [
            (cx - 70, cy - 80),
            (cx - 110, cy + 50),
            (cx - 90, cy + 200),
            (cx - 40, cy + 220),
            (cx, cy + 210),
            (cx + 40, cy + 220),
            (cx + 90, cy + 200),
            (cx + 110, cy + 50),
            (cx + 70, cy - 80),
        ],
        fill=(225, 220, 245, 255),
        outline=(180, 170, 215, 255),
    )

    # 2. Shoulders & Outfit (Cyber jacket with cyan trim)
    draw.polygon(
        [
            (cx - 35, cy + 70),
            (cx - 100, cy + 120),
            (cx - 120, cy + 240),
            (cx + 120, cy + 240),
            (cx + 100, cy + 120),
            (cx + 35, cy + 70),
        ],
        fill=(245, 248, 255, 255),
        outline=(0, 180, 216, 255),
    )

    # Cyan collar accents
    draw.polygon(
        [(cx - 30, cy + 70), (cx, cy + 110), (cx + 30, cy + 70)],
        fill=(11, 19, 43, 255),
        outline=(0, 180, 216, 255),
    )

    # Core gem
    draw.rounded_rectangle(
        [(cx - 10, cy + 85), (cx + 10, cy + 105)],
        radius=4,
        fill=(0, 220, 255, 255),
        outline=(255, 255, 255, 255),
    )

    # 3. Neck & Face
    draw.polygon(
        [(cx - 18, cy + 30), (cx - 20, cy + 75), (cx + 20, cy + 75), (cx + 18, cy + 30)],
        fill=(255, 240, 235, 255),
    )

    # Head oval & chin
    draw.polygon(
        [
            (cx - 50, cy - 50),
            (cx - 52, cy + 10),
            (cx - 35, cy + 45),
            (cx, cy + 62),
            (cx + 35, cy + 45),
            (cx + 52, cy + 10),
            (cx + 50, cy - 50),
        ],
        fill=(255, 245, 240, 255),
        outline=(240, 215, 205, 255),
    )

    # Cheerful blush cheeks
    draw.ellipse([(cx - 45, cy + 15), (cx - 22, cy + 30)], fill=(255, 180, 180, 140))
    draw.ellipse([(cx + 22, cy + 15), (cx + 45, cy + 30)], fill=(255, 180, 180, 140))

    # Bright anime eyes (Deep violet & cyan sparkle)
    for eye_cx in (cx - 26, cx + 26):
        draw.ellipse([(eye_cx - 16, cy - 14), (eye_cx + 16, cy + 16)], fill=(255, 255, 255, 255))
        draw.ellipse([(eye_cx - 12, cy - 10), (eye_cx + 12, cy + 14)], fill=(123, 44, 191, 255))
        draw.ellipse([(eye_cx - 8, cy - 6), (eye_cx + 8, cy + 10)], fill=(0, 180, 216, 255))
        # Pupils & catchlights
        draw.ellipse([(eye_cx - 4, cy - 3), (eye_cx + 4, cy + 5)], fill=(15, 23, 42, 255))
        draw.ellipse([(eye_cx - 7, cy - 7), (eye_cx - 2, cy - 2)], fill=(255, 255, 255, 255))
        draw.ellipse([(eye_cx + 2, cy + 2), (eye_cx + 5, cy + 5)], fill=(255, 255, 255, 255))
        # Top lashes
        draw.arc([(eye_cx - 18, cy - 16), (eye_cx + 18, cy + 8)], start=190, end=350, fill=(15, 23, 42, 255), width=3)

    # Nose & gentle smile
    draw.point((cx, cy + 26), fill=(210, 160, 150, 255))
    draw.arc([(cx - 10, cy + 30), (cx + 10, cy + 42)], start=20, end=160, fill=(210, 80, 100, 255), width=2)

    # 4. Front bangs & silver locks
    draw.polygon(
        [
            (cx - 55, cy - 60),
            (cx - 60, cy),
            (cx - 45, cy + 35),
            (cx - 40, cy + 10),
            (cx - 25, cy + 20),
            (cx - 20, cy - 10),
            (cx, cy + 15),
            (cx + 10, cy - 10),
            (cx + 25, cy + 20),
            (cx + 35, cy + 10),
            (cx + 45, cy + 35),
            (cx + 60, cy),
            (cx + 55, cy - 60),
        ],
        fill=(248, 250, 255, 255),
        outline=(200, 215, 235, 255),
    )

    # Violet inner hair strands
    draw.line([(cx - 45, cy - 20), (cx - 40, cy + 25)], fill=(155, 89, 182, 220), width=2)
    draw.line([(cx + 45, cy - 20), (cx + 40, cy + 25)], fill=(155, 89, 182, 220), width=2)

    img.save(path, "PNG")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return source_hash


def capture_checkpoint_2a_visuals() -> None:
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)

    out_dir = Path(r"C:\Users\varun\.gemini\antigravity-acp\brain\e5aa077d-1898-493d-97cc-87a73a067259")
    scratch_dir = out_dir / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Generate test character image
    source_img_path = scratch_dir / "shirayuki_character.png"
    source_hash = generate_sample_anime_character(source_img_path)
    print(f"Generated sample anime character at {source_img_path}")
    print(f"Source SHA-256: {source_hash}")

    # Set up clean AvatarManager with dedicated storage
    store_dir = scratch_dir / "avatars_demo"
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    lib_path = scratch_dir / "library_demo.json"
    if lib_path.exists():
        lib_path.unlink()

    manager = AvatarManager(
        library=AvatarLibrary(library_path=lib_path, storage_dir=store_dir),
        importer=AvatarImporter(storage_dir=store_dir),
    )

    # Import the character profile
    profile = manager.import_character(
        source_path=source_img_path,
        name="Shirayuki (White Snow)",
        make_active=True,
    )
    print(f"Imported character profile: {profile.name} (ID: {profile.profile_id})")
    assert profile.verify_integrity() is True
    print("Byte-level SHA-256 verification: MATCH (100% byte integrity preserved)")

    # 1. Capture AppearanceDialog with custom profile selected to showcase artwork preview
    dialog = AppearanceDialog(manager=manager, palette=DARK_PALETTE)
    dialog._selected_profile_id = profile.profile_id
    dialog.refresh_profile_list()
    dialog.resize(760, 560)
    dialog.show()
    app.processEvents()
    pix_dialog = dialog.grab()
    dialog_shot_path = out_dir / "amane_appearance_dialog.png"
    pix_dialog.save(str(dialog_shot_path))
    print(f"Saved: {dialog_shot_path.name}")
    dialog.close()

    # 2. Capture Companion Window with imported character (IDLE)
    settings = CompanionSettings()
    initial_renderer = manager.create_active_renderer()
    companion = CompanionWindow(settings=settings, renderer=initial_renderer)
    companion.show()
    app.processEvents()
    pix_companion_custom = companion.grab()
    custom_shot_path = out_dir / "amane_companion_custom_image.png"
    pix_companion_custom.save(str(custom_shot_path))
    print(f"Saved: {custom_shot_path.name}")

    # 3. Capture Companion Window in THINKING state with custom avatar
    companion.set_character_state(CharacterState.THINKING)
    app.processEvents()
    pix_companion_thinking = companion.grab()
    thinking_shot_path = out_dir / "amane_companion_custom_thinking.png"
    pix_companion_thinking.save(str(thinking_shot_path))
    print(f"Saved: {thinking_shot_path.name}")

    # 4. Capture Companion Window restored to Default Procedural Amane
    manager.restore_default_avatar()
    default_renderer = manager.create_active_renderer(companion)
    companion.set_renderer(default_renderer)
    companion.set_character_state(CharacterState.IDLE)
    app.processEvents()
    pix_companion_restored = companion.grab()
    restored_shot_path = out_dir / "amane_companion_restored_default.png"
    pix_companion_restored.save(str(restored_shot_path))
    print(f"Saved: {restored_shot_path.name}")

    # Switch back to imported custom avatar for desktop composite
    manager.set_active_profile(profile.profile_id)
    custom_renderer = manager.create_active_renderer(companion)
    companion.set_renderer(custom_renderer)
    app.processEvents()
    pix_comp_active = companion.grab()

    # 5. Build Desktop Showcase Composite
    # Re-open dialog to grab fresh preview with custom character selected
    dialog2 = AppearanceDialog(manager=manager, palette=DARK_PALETTE)
    dialog2._selected_profile_id = profile.profile_id
    dialog2.refresh_profile_list()
    dialog2.resize(740, 540)
    dialog2.show()
    app.processEvents()
    pix_dialog_active = dialog2.grab()
    dialog2.close()

    overlay = InteractionOverlay()
    screen_rect = QRect(0, 0, 1920, 1080)
    overlay.expand_from(companion.geometry(), screen_rect, animate=False)
    overlay.update_state_badge(CharacterState.IDLE)
    overlay.append_message(
        "assistant",
        f"Custom avatar <b>'{profile.name}'</b> activated! "
        "Original image bytes preserved (SHA-256 verified). Aspect ratio & transparency intact.",
    )
    app.processEvents()
    pix_overlay = overlay.grab()
    overlay.close()

    # Composite canvas: 1120 x 640
    comp_w, comp_h = 1120, 640
    composite_pix = QPixmap(comp_w, comp_h)
    composite_pix.fill(QColor(11, 19, 43))  # Deep midnight background

    painter = QPainter(composite_pix)
    painter.setRenderHint(QPainter.Antialiasing)

    # Soft radial background glow
    bg_grad = QRadialGradient(QPointF(comp_w * 0.75, comp_h * 0.5), comp_w * 0.5)
    bg_grad.setColorAt(0.0, QColor(0, 180, 216, 25))
    bg_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.setBrush(QBrush(bg_grad))
    painter.setPen(Qt.NoPen)
    painter.drawRect(0, 0, comp_w, comp_h)

    # Header watermark
    font_title = QFont("Segoe UI", 13)
    font_title.setBold(True)
    painter.setFont(font_title)
    painter.setPen(QColor(255, 255, 255, 240))
    painter.drawText(24, 34, "Amane Desktop Companion — Checkpoint 2A: Original Image Avatar System")

    font_sub = QFont("Segoe UI", 9)
    painter.setFont(font_sub)
    painter.setPen(QColor(0, 180, 216, 220))
    painter.drawText(24, 54, "100% Byte Fidelity Preservation | Aspect-Ratio Scaled | Native Windows Appearance Dialog")

    # Left: Appearance Dialog scaled to fit (e.g. 520x420)
    scaled_dialog = pix_dialog_active.scaled(540, 480, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    painter.drawPixmap(24, 75, scaled_dialog)

    # Center-Right: Interaction Overlay
    scaled_overlay = pix_overlay.scaled(280, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    painter.drawPixmap(580, 130, scaled_overlay)

    # Far Right: Floating Companion Window with Custom Avatar
    painter.drawPixmap(875, 145, pix_comp_active)

    # Label for companion
    font_lbl = QFont("Segoe UI", 9)
    font_lbl.setBold(True)
    painter.setFont(font_lbl)
    painter.setPen(QColor(0, 180, 216, 240))
    painter.drawText(880, 485, "Custom Imported Avatar")
    painter.setFont(font_sub)
    painter.setPen(QColor(148, 163, 184, 200))
    painter.drawText(880, 503, "Original PNG with Transparency")
    painter.drawText(880, 520, f"SHA-256: {profile.file_hash[:12]}...")

    painter.end()

    composite_path = out_dir / "amane_checkpoint_2a_showcase.png"
    composite_pix.save(str(composite_path))
    print(f"Saved showcase composite: {composite_path.name}")

    companion.close()
    print("Checkpoint 2A visuals captured successfully.")


if __name__ == "__main__":
    capture_checkpoint_2a_visuals()
