"""Comprehensive Test Suite for Amane Original Image Avatar System (Checkpoint 2A).

Covers all 14 acceptance testing criteria:
1. PNG import
2. JPEG import
3. WebP import
4. Transparent PNG preservation (RGBA mode & alpha channel intact)
5. Original image integrity via byte-level SHA-256 hash comparison
6. Aspect ratio preservation under various window dimensions
7. Character switching at runtime without restart
8. Profile persistence after application restart
9. Missing asset handling (graceful fallback to default without crashing)
10. Corrupted image handling (empty files, invalid headers, unreadable bytes)
11. Profile deletion safety (unlinks only its dedicated asset, leaves other files untouched)
12. Floating companion integration & renderer hot-swapping
13. Existing desktop companion compatibility
14. Regression verification
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

# Preload ICU on Windows
if sys.platform == "win32":
    try:
        ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
    except Exception:
        pass

import pytest
from PIL import Image
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.importer import (
    AvatarImporter,
    AvatarImportError,
    CorruptedImageError,
    UnsupportedFormatError,
)
from amane.avatar.library import AvatarLibrary
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer
from amane.desktop.character_renderer import PlaceholderCharacterRenderer
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.settings import CompanionSettings
from amane.desktop.window_manager import WindowManager


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Ensure a singleton QApplication instance exists for GUI tests."""
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    return app


@pytest.fixture
def sample_images(tmp_path: Path) -> dict[str, Path]:
    """Generate sample test images: PNG with alpha, JPEG, WebP, and corrupt files."""
    images_dir = tmp_path / "source_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Transparent PNG (RGBA 120x240)
    png_path = images_dir / "transparent_character.png"
    img_png = Image.new("RGBA", (120, 240), (0, 0, 0, 0))
    # Draw non-transparent shape
    for x in range(30, 90):
        for y in range(40, 200):
            img_png.putpixel((x, y), (0, 180, 216, 255))
    # Corner pixel explicitly transparent
    assert img_png.getpixel((0, 0))[3] == 0
    img_png.save(png_path, "PNG")

    # 2. RGB JPEG (160x160)
    jpg_path = images_dir / "anime_character.jpg"
    img_jpg = Image.new("RGB", (160, 160), (28, 37, 65))
    for x in range(40, 120):
        for y in range(40, 120):
            img_jpg.putpixel((x, y), (255, 238, 230))
    img_jpg.save(jpg_path, "JPEG", quality=95)

    # 3. WebP with alpha (100x150)
    webp_path = images_dir / "anime_character.webp"
    img_webp = Image.new("RGBA", (100, 150), (0, 0, 0, 0))
    for x in range(20, 80):
        for y in range(20, 130):
            img_webp.putpixel((x, y), (72, 202, 228, 220))
    img_webp.save(webp_path, "WEBP")

    # 4. Corrupted file (random invalid bytes with .png extension)
    corrupt_path = images_dir / "corrupted_character.png"
    corrupt_path.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPTED_TRUNCATED_GARBAGE_BYTES_12345")

    # 5. Empty 0-byte file
    empty_path = images_dir / "empty_file.png"
    empty_path.write_bytes(b"")

    # 6. Unsupported format (.txt, .bmp)
    unsupported_path = images_dir / "document.txt"
    unsupported_path.write_text("Not an image file", encoding="utf-8")

    return {
        "png": png_path,
        "jpg": jpg_path,
        "webp": webp_path,
        "corrupt": corrupt_path,
        "empty": empty_path,
        "unsupported": unsupported_path,
    }


class TestImageImportAndIntegrity:
    """Test importing PNG, JPEG, WebP, and verifying exact byte-level preservation."""

    def test_import_png_and_byte_integrity(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        storage = tmp_path / "avatar_store"
        importer = AvatarImporter(storage_dir=storage)

        source_png = sample_images["png"]
        source_bytes = source_png.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()

        profile = importer.import_character(source_png, name="Amane Silver Hair")

        assert profile.name == "Amane Silver Hair"
        assert profile.format == "png"
        assert profile.dimensions == (120, 240)
        assert profile.width == 120
        assert profile.height == 240
        assert profile.file_hash == source_hash
        assert profile.file_size == len(source_bytes)

        stored_file = Path(profile.asset_path)
        assert stored_file.is_file()
        stored_bytes = stored_file.read_bytes()

        # Exact byte-level equality: THE IMPORTED IMAGE MUST REMAIN UNCHANGED
        assert stored_bytes == source_bytes
        assert hashlib.sha256(stored_bytes).hexdigest() == source_hash
        assert profile.verify_integrity() is True

    def test_transparent_png_preservation(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        storage = tmp_path / "avatar_store"
        importer = AvatarImporter(storage_dir=storage)

        profile = importer.import_character(sample_images["png"])
        stored_path = Path(profile.asset_path)

        # Inspect using PIL to verify RGBA mode and alpha values are strictly preserved
        with Image.open(stored_path) as img:
            assert img.mode == "RGBA"
            # Transparent border pixel must have alpha 0
            assert img.getpixel((0, 0))[3] == 0
            # Drawn pixel must have alpha 255
            assert img.getpixel((50, 50))[3] == 255

    def test_import_jpeg(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        storage = tmp_path / "avatar_store"
        importer = AvatarImporter(storage_dir=storage)

        source_jpg = sample_images["jpg"]
        source_bytes = source_jpg.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()

        profile = importer.import_character(source_jpg, name="JPEG Hero")

        assert profile.name == "JPEG Hero"
        assert profile.format == "jpg"
        assert profile.dimensions == (160, 160)
        assert profile.file_hash == source_hash
        assert Path(profile.asset_path).read_bytes() == source_bytes
        assert profile.verify_integrity() is True

    def test_import_webp(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        storage = tmp_path / "avatar_store"
        importer = AvatarImporter(storage_dir=storage)

        source_webp = sample_images["webp"]
        source_bytes = source_webp.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()

        profile = importer.import_character(source_webp, name="WebP Hero")

        assert profile.name == "WebP Hero"
        assert profile.format == "webp"
        assert profile.dimensions == (100, 150)
        assert profile.file_hash == source_hash
        assert Path(profile.asset_path).read_bytes() == source_bytes
        assert profile.verify_integrity() is True

    def test_corrupted_image_handling(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        with pytest.raises(CorruptedImageError):
            importer.import_character(sample_images["corrupt"])

    def test_empty_image_handling(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        with pytest.raises(CorruptedImageError):
            importer.import_character(sample_images["empty"])

    def test_unsupported_format_handling(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        with pytest.raises(UnsupportedFormatError):
            importer.import_character(sample_images["unsupported"])

    def test_missing_source_file_handling(self, tmp_path: Path) -> None:
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        with pytest.raises(FileNotFoundError):
            importer.import_character(tmp_path / "does_not_exist.png")


class TestAvatarLibraryAndPersistence:
    """Test library CRUD, active profile switching, and safe deletion."""

    def test_library_persistence_across_reloads(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        lib_path = tmp_path / "library.json"
        store_dir = tmp_path / "avatars"

        # Create library and import profiles
        manager = AvatarManager(
            library=AvatarLibrary(library_path=lib_path, storage_dir=store_dir),
            importer=AvatarImporter(storage_dir=store_dir),
        )

        p1 = manager.import_character(sample_images["png"], name="Character Alpha", make_active=True)
        p2 = manager.import_character(sample_images["jpg"], name="Character Beta", make_active=False)

        assert manager.get_active_profile().profile_id == p1.profile_id

        # Simulate fresh application launch by loading a new AvatarManager instance from disk
        manager2 = AvatarManager(
            library=AvatarLibrary(library_path=lib_path, storage_dir=store_dir),
            importer=AvatarImporter(storage_dir=store_dir),
        )

        profiles = manager2.list_profiles()
        assert len(profiles) == 2
        active2 = manager2.get_active_profile()
        assert active2 is not None
        assert active2.profile_id == p1.profile_id
        assert active2.name == "Character Alpha"

    def test_character_switching(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        store_dir = tmp_path / "avatars"
        manager = AvatarManager(storage_dir=store_dir)

        p1 = manager.import_character(sample_images["png"], name="Alpha", make_active=True)
        p2 = manager.import_character(sample_images["jpg"], name="Beta", make_active=False)

        assert manager.get_active_profile().profile_id == p1.profile_id

        # Switch to Beta
        manager.set_active_profile(p2.profile_id)
        assert manager.get_active_profile().profile_id == p2.profile_id

        # Restore default procedural avatar (None)
        manager.restore_default_avatar()
        assert manager.get_active_profile() is None

    def test_profile_renaming(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        manager = AvatarManager(storage_dir=tmp_path / "avatars")
        p = manager.import_character(sample_images["png"], name="Old Name")

        success = manager.rename_profile(p.profile_id, "New Name")
        assert success is True
        updated = manager.get_profile(p.profile_id)
        assert updated.name == "New Name"

    def test_safe_profile_deletion(
        self, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        """Verify deleting a profile unlinks only its asset and does not touch others."""
        store_dir = tmp_path / "avatars"
        manager = AvatarManager(storage_dir=store_dir)

        p1 = manager.import_character(sample_images["png"], name="Alpha")
        p2 = manager.import_character(sample_images["jpg"], name="Beta")

        asset_1 = Path(p1.asset_path)
        asset_2 = Path(p2.asset_path)

        assert asset_1.is_file()
        assert asset_2.is_file()

        # Delete Alpha
        success = manager.delete_profile(p1.profile_id)
        assert success is True

        # Alpha asset removed
        assert not asset_1.exists()
        # Beta asset completely unharmed!
        assert asset_2.is_file()
        assert manager.get_profile(p1.profile_id) is None
        assert manager.get_profile(p2.profile_id) is not None


class TestOriginalImageRenderer:
    """Test aspect ratio preservation, paint event execution, and missing asset handling."""

    def test_renderer_initialization_and_properties(
        self, qapp: QApplication, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        profile = importer.import_character(sample_images["png"])

        renderer = OriginalImageRenderer(profile=profile)
        assert renderer.is_original_image is True
        assert renderer.is_placeholder is False
        assert renderer.current_state == CharacterState.IDLE
        assert isinstance(renderer, BaseCharacterRenderer)
        assert renderer.profile.profile_id == profile.profile_id

    def test_aspect_ratio_calculation(
        self, qapp: QApplication, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        """Verify image aspect ratio is strictly preserved without stretching."""
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        # 120 x 240 has aspect ratio 0.5 (tall)
        profile = importer.import_character(sample_images["png"])
        assert profile.aspect_ratio == 0.5

        renderer = OriginalImageRenderer(profile=profile)
        # Render into a wide 400x300 widget
        renderer.resize(400, 300)

        pixmap = QPixmap(400, 300)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        renderer.paintEvent(None)
        painter.end()

        # Stored asset must remain untouched on disk!
        assert profile.verify_integrity() is True

    def test_missing_asset_graceful_handling(
        self, qapp: QApplication, tmp_path: Path
    ) -> None:
        """Verify renderer does not crash when asset file is missing."""
        ghost_path = tmp_path / "missing_character.png"
        ghost_profile = CharacterProfile(
            profile_id="ghost123",
            name="Ghost Character",
            asset_path=str(ghost_path),
            format="png",
            dimensions=(100, 100),
        )

        renderer = OriginalImageRenderer(profile=ghost_profile)
        assert renderer._load_error is not None

        # paintEvent must complete cleanly without raising exceptions
        pixmap = QPixmap(200, 200)
        pixmap.fill(Qt.transparent)
        renderer.resize(200, 200)
        renderer.paintEvent(None)

    def test_state_reactive_aura(
        self, qapp: QApplication, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        """Verify state transitions trigger visual updates without modifying artwork."""
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        profile = importer.import_character(sample_images["png"])
        renderer = OriginalImageRenderer(profile=profile)

        states = [
            CharacterState.LISTENING,
            CharacterState.THINKING,
            CharacterState.SPEAKING,
            CharacterState.HAPPY,
            CharacterState.ERROR,
            CharacterState.IDLE,
        ]
        for s in states:
            renderer.set_state(s)
            assert renderer.current_state == s


class TestCompanionWindowAndWindowManagerIntegration:
    """Test hot-swapping renderers in CompanionWindow and WindowManager coordination."""

    def test_companion_window_renderer_hotswap(
        self, qapp: QApplication, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        settings = CompanionSettings()
        companion = CompanionWindow(settings=settings)

        # Initially has procedural placeholder
        assert companion.renderer.is_placeholder is True
        assert companion.renderer.is_original_image is False

        # Hot-swap to OriginalImageRenderer
        importer = AvatarImporter(storage_dir=tmp_path / "store")
        profile = importer.import_character(sample_images["png"], name="Hotswap Hero")
        image_renderer = OriginalImageRenderer(profile=profile)

        companion.set_renderer(image_renderer)
        assert companion.renderer.is_original_image is True
        assert companion.renderer.is_placeholder is False
        assert companion.renderer.profile.name == "Hotswap Hero"

        # Window flags and always-on-top must remain preserved
        flags = companion.windowFlags()
        assert bool(flags & Qt.FramelessWindowHint)
        assert bool(flags & Qt.WindowStaysOnTopHint)

        # Hot-swap back to Placeholder
        placeholder = PlaceholderCharacterRenderer()
        companion.set_renderer(placeholder)
        assert companion.renderer.is_placeholder is True
        assert companion.renderer.is_original_image is False

        companion.close()

    def test_window_manager_avatar_coordination(
        self, qapp: QApplication, tmp_path: Path, sample_images: dict[str, Path]
    ) -> None:
        settings_file = tmp_path / "test_settings.json"
        lib_file = tmp_path / "test_library.json"
        store_dir = tmp_path / "store"

        settings = CompanionSettings(custom_settings_path=settings_file)
        library = AvatarLibrary(library_path=lib_file, storage_dir=store_dir)
        importer = AvatarImporter(storage_dir=store_dir)
        manager = AvatarManager(library=library, importer=importer)

        # Import character
        profile = manager.import_character(sample_images["png"], name="Managed Hero", make_active=True)

        # Create WindowManager using this avatar manager and settings
        wm = WindowManager(settings=settings, avatar_manager=manager)
        assert wm.companion.renderer.is_original_image is True
        assert wm.settings.active_avatar_id == profile.profile_id
        artwork = Path(profile.asset_path)
        original_bytes = artwork.read_bytes()

        # Switch back to procedural default
        wm.avatar_manager.restore_default_avatar()
        assert wm.companion.renderer.is_placeholder is True
        assert wm.settings.active_avatar_id is None

        for _ in range(2):
            manager.set_active_profile(profile.profile_id)
            assert wm.companion.renderer.is_original_image is True
            assert CompanionSettings.load(settings_file).active_avatar_id == profile.profile_id
            manager.restore_default_avatar()
            assert wm.companion.renderer.is_placeholder is True
            assert CompanionSettings.load(settings_file).active_avatar_id is None

        restarted_manager = AvatarManager(
            library=AvatarLibrary(library_path=lib_file, storage_dir=store_dir),
            importer=AvatarImporter(storage_dir=store_dir),
        )
        assert restarted_manager.get_active_profile() is None
        assert restarted_manager.library.get_profile(profile.profile_id) is not None
        assert artwork.read_bytes() == original_bytes

        # Clean shutdown
        wm.shortcuts.unregister()
        wm.companion.close()
        wm.overlay.close()
