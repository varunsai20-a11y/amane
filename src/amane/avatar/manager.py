"""Avatar Manager Coordinator for Amane Desktop Companion.

Central orchestration service for character appearance:
- Coordinates the AvatarLibrary and AvatarImporter.
- Instantiates appropriate renderers (OriginalImageRenderer vs PlaceholderCharacterRenderer).
- Provides non-destructive background removal, preview, apply, and restore workflows.
- Emits reactive signals on avatar changes and display mode toggles.
- Validates asset integrity and provides safe fallbacks.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from amane.avatar.background_removal import process_character_image_file
from amane.avatar.character_profile import CharacterProfile
from amane.avatar.character_store import CharacterStore
from amane.avatar.importer import AvatarImporter
from amane.avatar.library import AvatarLibrary
from amane.avatar.renderers.base import BaseCharacterRenderer
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer

logger = logging.getLogger(__name__)


class AvatarManager(QObject):
    """Coordinates character appearance profiles, import workflow, and active rendering."""

    active_avatar_changed = Signal(object)  # CharacterProfile | None
    profiles_updated = Signal()

    def __init__(
        self,
        library: AvatarLibrary | None = None,
        importer: AvatarImporter | None = None,
        storage_dir: Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.importer: AvatarImporter = importer or AvatarImporter(storage_dir=storage_dir)
        self.library: AvatarLibrary = library or AvatarLibrary(storage_dir=self.importer.storage_dir)
        self.characters = CharacterStore()

    def list_profiles(self) -> list[CharacterProfile]:
        """Return list of all registered character profiles."""
        return self.library.list_profiles()

    def get_profile(self, profile_id: str) -> CharacterProfile | None:
        """Lookup profile by unique ID."""
        return self.library.get_profile(profile_id)

    def get_active_profile(self) -> CharacterProfile | None:
        """Return currently active CharacterProfile, or None for procedural default."""
        return self.library.get_active_profile()

    def set_active_profile(self, profile_id: str | None) -> None:
        """Set the active character profile (or None to restore procedural placeholder)."""
        current = self.get_active_profile()
        current_id = current.profile_id if current else None

        if profile_id == current_id:
            return

        self.library.set_active_profile(profile_id)
        active = self.get_active_profile()
        logger.info(
            "Active avatar set to: %s",
            active.name if active else "Default Procedural Amane",
        )
        self.active_avatar_changed.emit(active)
        self.profiles_updated.emit()

    def restore_default_avatar(self) -> None:
        """Restore the default procedural anime avatar."""
        self.set_active_profile(None)

    def import_character(
        self,
        source_path: Path | str,
        name: str | None = None,
        make_active: bool = False,
    ) -> CharacterProfile:
        """Import an image file, register in library, and optionally activate."""
        profile = self.importer.import_character(source_path, name=name)
        self.library.add_profile(profile)

        if make_active:
            self.set_active_profile(profile.profile_id)
        else:
            self.profiles_updated.emit()

        return profile

    def rename_profile(self, profile_id: str, new_name: str) -> bool:
        """Rename an existing character profile."""
        success = self.library.rename_profile(profile_id, new_name)
        if success:
            active = self.get_active_profile()
            if active and active.profile_id == profile_id:
                self.active_avatar_changed.emit(active)
            self.profiles_updated.emit()
        return success

    def delete_profile(self, profile_id: str) -> bool:
        """Delete profile and safely unlink its dedicated original and processed asset files."""
        active = self.get_active_profile()
        was_active = bool(active and active.profile_id == profile_id)

        success = self.library.delete_profile(profile_id, delete_asset=True)
        if success:
            if was_active:
                logger.info("Deleted active avatar; falling back to default procedural avatar.")
                self.set_active_profile(None)
            else:
                self.profiles_updated.emit()
        return success

    def process_character_background(
        self,
        profile_id: str,
        save_to_profile: bool = True,
        color_tolerance: float = 35.0,
        feather_radius: float = 0.9,
    ) -> Path:
        """Generate a transparent PNG version of the character artwork.

        CRITICAL: Never touches the original imported asset file or its byte hash.
        Writes to `<storage_dir>/<profile_id>_transparent.png`.
        """
        profile = self.library.get_profile(profile_id)
        if not profile:
            raise KeyError(f"Profile '{profile_id}' not found.")

        src_path = Path(profile.asset_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Original asset file missing: {src_path}")

        storage_dir = self.importer.storage_dir
        storage_dir.mkdir(parents=True, exist_ok=True)
        dst_path = storage_dir / f"{profile_id}_transparent.png"

        process_character_image_file(
            source_path=src_path,
            output_path=dst_path,
            color_tolerance=color_tolerance,
            feather_radius=feather_radius,
            defringe=True,
        )

        if save_to_profile:
            meta = {
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "method": "topological_boundary_seed_feather",
                "color_tolerance": color_tolerance,
                "feather_radius": feather_radius,
            }
            self.library.update_processed_asset(
                profile_id=profile_id,
                processed_path=str(dst_path),
                status="PROCESSED",
                metadata=meta,
            )
            self.profiles_updated.emit()

        return dst_path

    def apply_processed_background(self, profile_id: str) -> bool:
        """Switch active display mode to TRANSPARENT."""
        profile = self.library.get_profile(profile_id)
        if not profile or not profile.has_processed_asset():
            return False

        success = self.library.set_display_mode(profile_id, "TRANSPARENT")
        if success:
            active = self.get_active_profile()
            if active and active.profile_id == profile_id:
                self.active_avatar_changed.emit(active)
            self.profiles_updated.emit()
        return success

    def restore_original_background(self, profile_id: str) -> bool:
        """Switch active display mode back to ORIGINAL untouched artwork."""
        profile = self.library.get_profile(profile_id)
        if not profile:
            return False

        success = self.library.set_display_mode(profile_id, "ORIGINAL")
        if success:
            active = self.get_active_profile()
            if active and active.profile_id == profile_id:
                self.active_avatar_changed.emit(active)
            self.profiles_updated.emit()
        return success

    def delete_processed_asset(self, profile_id: str) -> bool:
        """Safely delete only the processed transparent asset file, keeping the original intact."""
        success = self.library.delete_processed_asset(profile_id)
        if success:
            active = self.get_active_profile()
            if active and active.profile_id == profile_id:
                self.active_avatar_changed.emit(active)
            self.profiles_updated.emit()
        return success

    def create_test_renderer(self, parent: QWidget) -> BaseCharacterRenderer:
        """Build the session-only renderer without changing the active avatar profile."""
        import sys
        if sys.platform == "linux":
            from amane.avatar.renderers.isolated_proxy import IsolatedRendererProxy
            return IsolatedRendererProxy(parent)
        from amane.avatar.renderers.webgl_renderer import WebGLTestRenderer
        return WebGLTestRenderer(parent)

    def load_experimental_character(self):
        """Validate the approved local character without changing the active avatar profile."""
        from amane.avatar.character_store import load_seed_character

        return load_seed_character()

    def create_active_renderer(self, parent: QWidget | None = None) -> BaseCharacterRenderer:
        """Instantiate the appropriate renderer for the currently active profile.

        If active profile is set and asset file exists, returns OriginalImageRenderer
        configured with profile.get_effective_asset_path().
        If active profile asset is missing or corrupt, logs warning and falls back to
        PlaceholderCharacterRenderer.
        If no profile is active, returns PlaceholderCharacterRenderer.
        """
        active = self.get_active_profile()
        if active is not None:
            eff_path = Path(active.get_effective_asset_path())
            if eff_path.is_file():
                logger.info(
                    "Creating OriginalImageRenderer for '%s' (mode: %s, file: %s)",
                    active.name,
                    active.active_display_mode,
                    eff_path.name,
                )
                return OriginalImageRenderer(profile=active, parent=parent)
            elif active.asset_exists():
                logger.info("Falling back to original asset for '%s'", active.name)
                return OriginalImageRenderer(profile=active, parent=parent)
            else:
                logger.warning(
                    "Active avatar '%s' asset missing (%s); falling back to default placeholder.",
                    active.name,
                    active.asset_path,
                )

        # Fallback to procedural placeholder
        from amane.desktop.character_renderer import PlaceholderCharacterRenderer

        return PlaceholderCharacterRenderer(parent=parent)
