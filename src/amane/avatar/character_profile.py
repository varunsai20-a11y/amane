"""Character Profile Data Model for Amane Avatar Subsystem.

Defines the metadata structure for imported character appearances:
- Profile identifier
- Display name
- Stored original asset file path (preserved byte-for-byte)
- Stored processed asset file path (optional transparent PNG)
- Active display mode: "ORIGINAL" vs "TRANSPARENT"
- Image format and dimensions
- Byte-level SHA-256 checksum for original asset integrity verification
- Active state flag
- Creation timestamp
- Processing metadata (method, timestamp, parameters)
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CharacterProfile:
    """Metadata record for a character appearance profile."""

    profile_id: str
    name: str
    asset_path: str
    format: str
    dimensions: tuple[int, int]  # (width, height)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    is_active: bool = False
    file_hash: str = ""
    file_size: int = 0
    processed_asset_path: str | None = None
    active_display_mode: str = "ORIGINAL"  # "ORIGINAL" or "TRANSPARENT"
    processing_status: str = "UNPROCESSED"  # "UNPROCESSED", "PROCESSED", "FAILED"
    processing_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        """Original image width in pixels."""
        return self.dimensions[0] if self.dimensions else 0

    @property
    def height(self) -> int:
        """Original image height in pixels."""
        return self.dimensions[1] if self.dimensions else 0

    @property
    def aspect_ratio(self) -> float:
        """Original image aspect ratio (width / height)."""
        if self.height > 0:
            return self.width / self.height
        return 1.0

    def asset_exists(self) -> bool:
        """Check if the physical original asset file exists on disk."""
        return Path(self.asset_path).is_file()

    def has_processed_asset(self) -> bool:
        """Check if an optional processed transparent asset exists on disk."""
        return bool(
            self.processed_asset_path and Path(self.processed_asset_path).is_file()
        )

    def get_effective_asset_path(self) -> str:
        """Return the active asset path based on active_display_mode.

        If active_display_mode is 'TRANSPARENT' and the processed asset exists,
        returns processed_asset_path; otherwise returns the untouched original asset_path.
        """
        if (
            self.active_display_mode == "TRANSPARENT"
            and self.processed_asset_path
            and Path(self.processed_asset_path).is_file()
        ):
            return self.processed_asset_path
        return self.asset_path

    def verify_integrity(self) -> bool:
        """Verify that the stored original asset file matches its recorded SHA-256 hash.

        Returns True if the file exists and the byte hash matches exactly.
        Returns False if the file is missing, unreadable, or modified.
        """
        p = Path(self.asset_path)
        if not p.is_file():
            return False

        if not self.file_hash:
            return True

        try:
            current_hash = hashlib.sha256(p.read_bytes()).hexdigest()
            return current_hash.lower() == self.file_hash.lower()
        except OSError:
            return False

    def to_dict(self) -> dict[str, Any]:
        """Convert profile to serializable dictionary."""
        data = asdict(self)
        data["dimensions"] = list(self.dimensions)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterProfile:
        """Construct CharacterProfile from dictionary with backward compatibility."""
        dims = data.get("dimensions", [0, 0])
        if isinstance(dims, (list, tuple)) and len(dims) >= 2:
            dimensions = (int(dims[0]), int(dims[1]))
        else:
            dimensions = (0, 0)

        return cls(
            profile_id=str(data["profile_id"]),
            name=str(data.get("name", "Unnamed Character")),
            asset_path=str(data.get("asset_path", "")),
            format=str(data.get("format", "png")).lower(),
            dimensions=dimensions,
            created_at=str(data.get("created_at", "")),
            is_active=bool(data.get("is_active", False)),
            file_hash=str(data.get("file_hash", "")),
            file_size=int(data.get("file_size", 0)),
            processed_asset_path=data.get("processed_asset_path"),
            active_display_mode=str(data.get("active_display_mode", "ORIGINAL")),
            processing_status=str(data.get("processing_status", "UNPROCESSED")),
            processing_metadata=dict(data.get("processing_metadata", {})),
        )
