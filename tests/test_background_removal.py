"""Tests for Non-Destructive Background Removal & Floating Companion Polish.

Verifies:
- Topological boundary-connected flood fill preserves white clothing, chef jackets,
  hair highlights, and light skin tones enclosed by character lineart.
- Original source image bytes and SHA-256 hash remain 100% untouched.
- CharacterProfile dual-asset architecture and effective asset resolution.
- AvatarManager background processing, apply, restore, and safe deletion workflows.
- OriginalImageRenderer loading and animation handling.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

# Important: import amane.desktop / amane.avatar before PySide6 to trigger ICU DLL preload on Windows
import amane.avatar  # noqa: F401
import amane.desktop  # noqa: F401

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from amane.avatar.background_removal import (
    detect_background_color,
    process_character_image_file,
    remove_background,
)
from amane.avatar.character_profile import CharacterProfile
from amane.avatar.importer import AvatarImporter
from amane.avatar.library import AvatarLibrary
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Ensure a singleton QApplication instance exists for GUI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


@pytest.fixture
def character_with_white_coat_image(tmp_path: Path) -> Path:
    """Create a test image featuring a character with a pure white coat on a white background."""
    img_path = tmp_path / "chef_girl_sample.png"
    w, h = 200, 300
    # Solid white background
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Dark hair / cap at top
    draw.ellipse([60, 20, 140, 90], fill=(50, 40, 35))

    # Face with light skin tone
    draw.rectangle([70, 70, 130, 120], fill=(255, 225, 210))

    # Dark collar line / outline separating head from coat
    draw.line([50, 125, 150, 125], fill=(30, 30, 30), width=3)

    # Chef Jacket: pure white (255, 255, 255) enclosed by dark outline
    draw.polygon([(50, 130), (150, 130), (160, 260), (40, 260)], fill=(255, 255, 255), outline=(30, 30, 30), width=3)

    # Jacket dark buttons down the center
    for y in (160, 190, 220):
        draw.ellipse([96, y, 104, y + 8], fill=(20, 20, 20))

    img.save(img_path, format="PNG")
    return img_path


def test_detect_background_color(character_with_white_coat_image: Path):
    """Test background color detection accurately samples border perimeter."""
    with Image.open(character_with_white_coat_image) as img:
        bg = detect_background_color(img)
        assert bg == (255, 255, 255)


def test_white_clothing_preservation(character_with_white_coat_image: Path):
    """CRITICAL TEST: Verify internal white clothing is NEVER deleted."""
    with Image.open(character_with_white_coat_image) as img:
        processed = remove_background(img, color_tolerance=30.0, feather_radius=0.5, defringe=False)
        arr = np.array(processed)

        # 1. Outer background corners: [y, x, channel]
        assert arr[10, 10, 3] == 0, "Outer top-left pixel must be transparent"
        assert arr[290, 10, 3] == 0, "Outer bottom-left pixel must be transparent"
        assert arr[10, 190, 3] == 0, "Outer top-right pixel must be transparent"
        assert arr[290, 190, 3] == 0, "Outer bottom-right pixel must be transparent"

        # 2. Internal white chef coat (x=100, y=180) must remain 100% opaque (alpha == 255)
        # Note: In the source image, this pixel is pure white (255, 255, 255)
        coat_pixel = arr[180, 100]
        assert coat_pixel[3] == 255, f"Internal white coat was incorrectly removed! Alpha={coat_pixel[3]}"
        assert tuple(coat_pixel[:3]) == (255, 255, 255), "Internal coat color was altered!"

        # 3. Face skin tone (x=100, y=90) must remain opaque
        face_pixel = arr[90, 100]
        assert face_pixel[3] == 255, "Face region must remain opaque"

        # 4. Hair (x=100, y=40) must remain opaque
        hair_pixel = arr[40, 100]
        assert hair_pixel[3] == 255, "Hair region must remain opaque"


def test_byte_preservation_guarantee(character_with_white_coat_image: Path, tmp_path: Path):
    """CRITICAL TEST: The original image must NEVER be modified or re-encoded."""
    src = character_with_white_coat_image
    original_bytes = src.read_bytes()
    original_hash = hashlib.sha256(original_bytes).hexdigest()
    original_mtime = src.stat().st_mtime_ns

    dst = tmp_path / "processed_output.png"
    result_path = process_character_image_file(src, dst)

    assert result_path == dst
    assert dst.is_file()
    assert dst.stat().st_size > 0

    # Verify original file is bit-for-bit unchanged
    after_bytes = src.read_bytes()
    after_hash = hashlib.sha256(after_bytes).hexdigest()
    assert after_hash == original_hash
    assert after_bytes == original_bytes
    assert src.stat().st_mtime_ns == original_mtime


def test_character_profile_effective_asset_path(tmp_path: Path):
    """Test CharacterProfile dual-asset resolution."""
    orig_file = tmp_path / "orig.png"
    orig_file.write_bytes(b"ORIGINAL_BYTES")
    proc_file = tmp_path / "proc.png"
    proc_file.write_bytes(b"PROCESSED_BYTES")

    prof = CharacterProfile(
        profile_id="test1",
        name="Test",
        asset_path=str(orig_file),
        format="png",
        dimensions=(100, 100),
        processed_asset_path=str(proc_file),
        active_display_mode="ORIGINAL",
    )

    # In ORIGINAL mode, effective path is orig_file
    assert prof.get_effective_asset_path() == str(orig_file)

    # In TRANSPARENT mode, effective path is proc_file
    prof.active_display_mode = "TRANSPARENT"
    assert prof.get_effective_asset_path() == str(proc_file)

    # If processed file does not exist on disk, gracefully fall back to orig_file
    prof.processed_asset_path = str(tmp_path / "nonexistent.png")
    assert prof.get_effective_asset_path() == str(orig_file)


def test_avatar_manager_background_workflow(character_with_white_coat_image: Path, tmp_path: Path):
    """Test end-to-end background removal, apply, and restore in AvatarManager."""
    storage_dir = tmp_path / "storage"
    importer = AvatarImporter(storage_dir=storage_dir)
    library = AvatarLibrary(library_path=tmp_path / "profiles.json", storage_dir=storage_dir)
    manager = AvatarManager(library=library, importer=importer)

    # Import character
    profile = manager.import_character(character_with_white_coat_image, name="Chef Amane", make_active=True)
    orig_hash = profile.file_hash

    assert profile.active_display_mode == "ORIGINAL"
    assert profile.processed_asset_path is None

    # Process background
    trans_path = manager.process_character_background(profile.profile_id)
    assert trans_path.is_file()
    assert trans_path.name == f"{profile.profile_id}_transparent.png"

    # Reload profile from library
    updated = manager.get_profile(profile.profile_id)
    assert updated.processed_asset_path == str(trans_path)
    assert updated.processing_status == "PROCESSED"
    # Original image remains byte-preserved
    assert updated.verify_integrity()
    assert updated.file_hash == orig_hash

    # Apply transparent display mode
    success = manager.apply_processed_background(profile.profile_id)
    assert success
    assert manager.get_active_profile().active_display_mode == "TRANSPARENT"
    assert manager.get_active_profile().get_effective_asset_path() == str(trans_path)

    # Restore original display mode
    success_restore = manager.restore_original_background(profile.profile_id)
    assert success_restore
    assert manager.get_active_profile().active_display_mode == "ORIGINAL"
    assert manager.get_active_profile().get_effective_asset_path() == profile.asset_path

    # Delete processed asset only (keeps original intact)
    del_proc = manager.delete_processed_asset(profile.profile_id)
    assert del_proc
    assert not trans_path.exists()
    assert Path(profile.asset_path).exists()
    assert manager.get_profile(profile.profile_id).active_display_mode == "ORIGINAL"


def test_original_image_renderer_rendering(character_with_white_coat_image: Path, tmp_path: Path, qapp: QApplication):
    """Test OriginalImageRenderer loads effective asset and respects reduced motion."""
    storage_dir = tmp_path / "storage"
    importer = AvatarImporter(storage_dir=storage_dir)
    library = AvatarLibrary(library_path=tmp_path / "profiles.json", storage_dir=storage_dir)
    manager = AvatarManager(library=library, importer=importer)

    profile = manager.import_character(character_with_white_coat_image, name="Chef Renderer Test", make_active=True)
    renderer = manager.create_active_renderer()

    assert isinstance(renderer, OriginalImageRenderer)
    assert renderer.profile.profile_id == profile.profile_id
    assert renderer.asset_path == Path(profile.asset_path)
    assert renderer._load_error is None
    assert renderer._pixmap is not None
    assert not renderer._pixmap.isNull()

    # Reduced motion disables hover animation timer
    renderer.set_reduced_motion(True)
    assert not renderer._anim_timer.isActive()
    renderer.set_reduced_motion(False)
    assert renderer._anim_timer.isActive()
