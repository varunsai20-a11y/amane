"""Character Image Importer for Amane Avatar Subsystem.

Enforces the core principle: THE IMPORTED IMAGE MUST REMAIN UNCHANGED.
- Copies original bytes without any re-encoding or compression.
- Retains transparency for PNG and WebP formats.
- Verifies byte-level SHA-256 checksum after import.
- Validates supported image formats: PNG, JPG/JPEG, WebP.
- Detects corrupted, empty, or unsupported files gracefully.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from amane.avatar.character_profile import CharacterProfile

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_FORMAT_NAMES: set[str] = {"png", "jpeg", "jpg", "webp"}


class AvatarImportError(Exception):
    """Base exception for avatar import failures."""


class UnsupportedFormatError(AvatarImportError):
    """Raised when the selected image format is not supported."""


class CorruptedImageError(AvatarImportError):
    """Raised when the image file is corrupted, truncated, or unreadable."""


def get_default_avatar_dir() -> Path:
    """Return default avatar storage directory in %LOCALAPPDATA%\\Amane\\avatars."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base_dir = Path(local_app_data) / "Amane" / "avatars"
    else:
        base_dir = Path.home() / ".amane" / "avatars"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _inspect_image_header(file_path: Path) -> tuple[str, tuple[int, int]]:
    """Validate image file integrity and extract format and dimensions.

    Uses PIL to inspect header metadata without modifying or re-saving the file.
    Returns (normalized_format, (width, height)).
    """
    try:
        from PIL import Image

        with Image.open(file_path) as img:
            img_format = (img.format or "").lower()
            if img_format == "jpeg":
                img_format = "jpg"
            w, h = img.size
            if w <= 0 or h <= 0:
                raise CorruptedImageError(f"Invalid image dimensions: {w}x{h}")
            # Verify the image data can be parsed
            img.verify()
            return img_format, (w, h)
    except (UnsupportedFormatError, CorruptedImageError):
        raise
    except Exception as exc:
        raise CorruptedImageError(f"Failed to decode image '{file_path.name}': {exc}") from exc


class AvatarImporter:
    """Imports external character artwork without altering original bytes."""

    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir: Path = storage_dir or get_default_avatar_dir()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def import_character(
        self,
        source_path: Path | str,
        name: str | None = None,
        profile_id: str | None = None,
    ) -> CharacterProfile:
        """Import an image file into the Amane character library.

        Steps:
        1. Validates that file exists, is non-empty, and has a supported extension.
        2. Inspects format and dimensions to verify data integrity.
        3. Computes source SHA-256 hash.
        4. Copies the original bytes directly to the storage directory.
        5. Computes destination SHA-256 hash and verifies exact byte equality.
        6. Constructs and returns a CharacterProfile record.

        Args:
            source_path: Path to source image file on local filesystem.
            name: Optional display name for the character profile.
            profile_id: Optional explicit profile ID (generated if omitted).

        Returns:
            CharacterProfile with metadata and validated asset path.

        Raises:
            FileNotFoundError: If source file does not exist.
            UnsupportedFormatError: If image format is not PNG, JPG, or WebP.
            CorruptedImageError: If image file is empty or corrupted.
            AvatarImportError: If byte verification fails.
        """
        source = Path(source_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Source image file not found: {source}")

        file_size = source.stat().st_size
        if file_size == 0:
            raise CorruptedImageError(f"Image file is empty (0 bytes): {source.name}")

        ext = source.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedFormatError(
                f"Unsupported image extension '{ext}'. Supported formats: {supported}"
            )

        # Inspect format and dimensions
        fmt_name, dimensions = _inspect_image_header(source)
        if fmt_name not in SUPPORTED_FORMAT_NAMES and ext[1:] not in SUPPORTED_FORMAT_NAMES:
            raise UnsupportedFormatError(
                f"Unsupported detected image format '{fmt_name}'."
            )

        # Compute source SHA-256 hash
        source_bytes = source.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()

        # Generate unique profile ID and safe destination filename
        pid = profile_id or uuid.uuid4().hex[:12]
        # Preserve original extension
        dest_filename = f"{pid}{ext}"
        dest_path = self.storage_dir / dest_filename

        # Prevent accidental overwriting of existing character assets
        if dest_path.exists():
            dest_filename = f"{pid}_{uuid.uuid4().hex[:6]}{ext}"
            dest_path = self.storage_dir / dest_filename

        # Copy original bytes directly (never re-encode)
        try:
            shutil.copy2(source, dest_path)
        except OSError as exc:
            raise AvatarImportError(f"Failed to copy image to storage: {exc}") from exc

        # Verify byte-level hash integrity of stored asset
        dest_bytes = dest_path.read_bytes()
        dest_hash = hashlib.sha256(dest_bytes).hexdigest()
        if dest_hash != source_hash:
            if dest_path.exists():
                try:
                    dest_path.unlink()
                except OSError:
                    pass
            raise AvatarImportError(
                f"Byte integrity verification failed for '{source.name}'. "
                f"Source hash {source_hash[:8]} != Dest hash {dest_hash[:8]}"
            )

        # Determine display name
        display_name = (name or source.stem).strip()
        if not display_name:
            display_name = f"Character {pid[:6]}"

        profile = CharacterProfile(
            profile_id=pid,
            name=display_name,
            asset_path=str(dest_path.resolve()),
            format=fmt_name,
            dimensions=dimensions,
            is_active=False,
            file_hash=source_hash,
            file_size=file_size,
        )

        logger.info(
            "Successfully imported character profile '%s' (ID: %s, %dx%d, %s, %d bytes)",
            profile.name,
            profile.profile_id,
            profile.width,
            profile.height,
            profile.format,
            profile.file_size,
        )
        return profile
