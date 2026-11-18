"""Character Library for Amane Avatar Subsystem.

Manages persistent profile records stored in %LOCALAPPDATA%\\Amane\\avatar_profiles.json:
- Profile registration and lookup
- Active character switching
- Safe profile deletion (unlinking only its dedicated original and processed asset files)
- Renaming
- Non-destructive display mode switching (Original vs Transparent)
- Atomic JSON persistence
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from amane.avatar.character_profile import CharacterProfile

logger = logging.getLogger(__name__)


def get_default_library_path() -> Path:
    """Return default profile metadata JSON path in %LOCALAPPDATA%\\Amane."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base_dir = Path(local_app_data) / "Amane"
    else:
        base_dir = Path.home() / ".amane"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / "avatar_profiles.json"


class AvatarLibrary:
    """Persistent registry of imported character appearance profiles."""

    def __init__(
        self,
        library_path: Path | None = None,
        storage_dir: Path | None = None,
    ) -> None:
        self.library_path: Path = library_path or get_default_library_path()
        self.storage_dir: Path | None = storage_dir
        self._profiles: dict[str, CharacterProfile] = {}
        self.load()

    def load(self) -> None:
        """Load profiles from JSON file or initialize empty dictionary."""
        self._profiles.clear()
        if not self.library_path.is_file():
            logger.debug("Avatar library file does not exist yet: %s", self.library_path)
            return

        try:
            content = self.library_path.read_text(encoding="utf-8")
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "profile_id" in item:
                        prof = CharacterProfile.from_dict(item)
                        self._profiles[prof.profile_id] = prof
            elif isinstance(data, dict):
                profiles_dict = data.get("profiles", {})
                for pid, pdata in profiles_dict.items():
                    if isinstance(pdata, dict):
                        pdata["profile_id"] = pid
                        self._profiles[pid] = CharacterProfile.from_dict(pdata)
            logger.info("Loaded %d avatar profiles from %s", len(self._profiles), self.library_path)
        except Exception as exc:
            logger.warning(
                "Failed to parse avatar library from %s: %s; starting empty.",
                self.library_path,
                exc,
            )

    def save(self) -> None:
        """Save all profiles atomically to JSON file."""
        self.library_path.parent.mkdir(parents=True, exist_ok=True)
        data = [p.to_dict() for p in self._profiles.values()]
        tmp_path = self.library_path.with_suffix(".tmp")
        try:
            tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp_path.replace(self.library_path)
        except Exception as exc:
            logger.error("Failed to save avatar library to %s: %s", self.library_path, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def list_profiles(self) -> list[CharacterProfile]:
        """Return list of all registered character profiles sorted by name."""
        return sorted(self._profiles.values(), key=lambda p: p.name.lower())

    def get_profile(self, profile_id: str) -> CharacterProfile | None:
        """Retrieve profile by ID."""
        return self._profiles.get(profile_id)

    def add_profile(self, profile: CharacterProfile) -> None:
        """Register a new character profile and persist to disk."""
        self._profiles[profile.profile_id] = profile
        self.save()

    def update_profile(self, profile: CharacterProfile) -> None:
        """Update an existing character profile record and persist."""
        self._profiles[profile.profile_id] = profile
        self.save()

    def rename_profile(self, profile_id: str, new_name: str) -> bool:
        """Rename an existing profile."""
        clean_name = new_name.strip()
        if not clean_name or profile_id not in self._profiles:
            return False

        self._profiles[profile_id].name = clean_name
        self.save()
        return True

    def set_display_mode(self, profile_id: str, mode: str) -> bool:
        """Set active display mode ('ORIGINAL' or 'TRANSPARENT') for a profile."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return False

        profile.active_display_mode = "TRANSPARENT" if mode.upper() == "TRANSPARENT" else "ORIGINAL"
        self.save()
        return True

    def update_processed_asset(
        self,
        profile_id: str,
        processed_path: str,
        status: str = "PROCESSED",
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Update processed asset path and status for a profile."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return False

        profile.processed_asset_path = processed_path
        profile.processing_status = status
        if metadata:
            profile.processing_metadata.update(metadata)
        self.save()
        return True

    def delete_processed_asset(self, profile_id: str) -> bool:
        """Safely delete only the processed transparent asset file, keeping the original intact."""
        profile = self._profiles.get(profile_id)
        if not profile or not profile.processed_asset_path:
            return False

        proc_path = Path(profile.processed_asset_path)
        try:
            if proc_path.is_file():
                proc_path.unlink()
                logger.info("Unlinked processed asset file: %s", proc_path)
        except OSError as exc:
            logger.warning("Could not unlink processed asset file %s: %s", proc_path, exc)

        profile.processed_asset_path = None
        profile.processing_status = "UNPROCESSED"
        profile.active_display_mode = "ORIGINAL"
        self.save()
        return True

    def delete_profile(self, profile_id: str, delete_asset: bool = True) -> bool:
        """Remove profile and optionally delete its dedicated asset files.

        Safety: Only removes the specific asset files pointed to by
        profile.asset_path and profile.processed_asset_path.
        Never touches unrelated files or other character assets.
        """
        profile = self._profiles.pop(profile_id, None)
        if not profile:
            return False

        if delete_asset:
            # Delete original asset
            if profile.asset_path:
                asset = Path(profile.asset_path)
                try:
                    if asset.is_file():
                        asset.unlink()
                        logger.info("Unlinked original asset file for profile '%s': %s", profile.name, asset)
                except OSError as exc:
                    logger.warning("Could not delete asset file %s: %s", asset, exc)

            # Delete processed asset if it exists
            if profile.processed_asset_path:
                proc_asset = Path(profile.processed_asset_path)
                try:
                    if proc_asset.is_file():
                        proc_asset.unlink()
                        logger.info("Unlinked processed asset file for profile '%s': %s", profile.name, proc_asset)
                except OSError as exc:
                    logger.warning("Could not delete processed asset file %s: %s", proc_asset, exc)

        self.save()
        return True

    def set_active_profile(self, profile_id: str | None) -> None:
        """Set the active character profile.

        If profile_id is None, deactivates all profiles (reverting to procedural default).
        """
        for pid, prof in self._profiles.items():
            prof.is_active = (pid == profile_id)
        self.save()

    def get_active_profile(self) -> CharacterProfile | None:
        """Return currently active CharacterProfile, or None if procedural default is active."""
        for prof in self._profiles.values():
            if prof.is_active:
                return prof
        return None
