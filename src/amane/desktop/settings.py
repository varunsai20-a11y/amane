"""Desktop Companion Settings Model and Local Persistence.

Stores UI preferences in %LOCALAPPDATA%\\Amane\\companion_settings.json.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from amane.paths import config_dir

logger = logging.getLogger(__name__)

COMPANION_SIZES: dict[str, tuple[int, int]] = {
    "small": (180, 240),
    "medium": (240, 320),
    "large": (300, 400),
}

SUPPORTED_VOICE_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "ja": "Japanese (日本語)",
    "en": "English",
}

SUPPORTED_CONVERSATION_MODES: dict[str, str] = {
    "en": "English",
    "ja": "Japanese (日本語)",
}


def animation_preferences(value: Any = None) -> dict[str, bool | float]:
    data = value if isinstance(value, dict) else {}
    flags = {key: data[key] if type(data.get(key)) is bool else True
             for key in ("idle", "blink", "expressions", "gestures")}
    intensity = data.get("intensity", 0.7)
    if type(intensity) not in (float, int) or not 0 <= intensity <= 1 or not math.isfinite(intensity):
        intensity = 0.7
    return {**flags, "intensity": float(intensity)}


def voice_preferences(value: Any = None) -> dict:
    data = value if isinstance(value, dict) else {}
    result = {}
    for key, default, low, high in (
        ("speed", 1.0, 0.5, 2.0), ("volume", 1.0, 0.1, 2.0),
        ("subtitle_offset_ms", 0, -500, 500), ("subtitle_size", 10, 8, 24),
    ):
        candidate = data.get(key)
        valid = type(candidate) in (int, float) and low <= candidate <= high
        result[key] = type(default)(candidate) if valid else default
    speaker = data.get("japanese_style")
    result["japanese_style"] = speaker if type(speaker) is int and speaker >= 0 else None
    fallback = data.get("translation_fallback")
    result["translation_fallback"] = fallback if fallback in ("notice", "english", "text") else "notice"
    result["subtitles_visible"] = data.get("subtitles_visible") is not False
    result["subtitle_position"] = "top" if data.get("subtitle_position") == "top" else "bottom"
    for key in ("input_device", "output_device", "windows_voice"):
        candidate = data.get(key)
        result[key] = candidate.strip() if isinstance(candidate, str) else ""
    return result


def get_default_settings_path() -> Path:
    """Return default settings JSON file path in %LOCALAPPDATA%\\Amane."""
    directory = config_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "companion_settings.json"


@dataclass
class CompanionSettings:
    """Configuration model for Amane Desktop Companion."""

    theme: str = "dark"  # "system", "dark", "light"
    companion_size: str = "medium"  # "small", "medium", "large"
    companion_visible: bool = True
    reduced_motion: bool = False
    start_minimized: bool = False
    window_x: int | None = None
    window_y: int | None = None
    overlay_width: int = 360
    overlay_height: int = 440
    always_on_top: bool = True
    active_avatar_id: str | None = None  # None indicates default procedural placeholder
    default_character_id: str | None = None  # Optional managed VRM at startup
    animation: dict[str, bool | float] = field(default_factory=animation_preferences)
    lip_sync: bool = True
    mouth_intensity: float = 0.85
    voice: dict = field(default_factory=voice_preferences)
    piper_model_path: str = ""  # Optional Linux English voice ONNX; restart to apply
    voice_language: str = "auto"  # "auto", "ja", "en"
    conversation_mode: str = "en"  # "en", "ja"
    custom_settings_path: Path | None = field(default=None, repr=False)

    @property
    def dimensions(self) -> tuple[int, int]:
        """Return width, height tuple for current companion size."""
        return COMPANION_SIZES.get(self.companion_size.lower(), COMPANION_SIZES["medium"])

    @classmethod
    def load(cls, settings_path: Path | None = None) -> CompanionSettings:
        """Load settings from JSON file or return defaults if missing/corrupt."""
        path = settings_path or get_default_settings_path()
        if not path.is_file():
            return cls(custom_settings_path=settings_path)

        try:
            raw = path.read_text(encoding="utf-8")
            data: dict[str, Any] = json.loads(raw)
            if not isinstance(data, dict):
                logger.warning("Invalid settings format in %s; using defaults.", path)
                return cls(custom_settings_path=settings_path)

            raw_lang = str(data.get("voice_language", "auto")).lower().strip()
            voice_lang = raw_lang if raw_lang in SUPPORTED_VOICE_LANGUAGES else "auto"

            raw_mode = str(data.get("conversation_mode", "en")).lower().strip()
            conv_mode = raw_mode if raw_mode in SUPPORTED_CONVERSATION_MODES else "en"

            return cls(
                theme=str(data.get("theme", "dark")).lower(),
                companion_size=str(data.get("companion_size", "medium")).lower(),
                companion_visible=bool(data.get("companion_visible", True)),
                reduced_motion=bool(data.get("reduced_motion", False)),
                start_minimized=bool(data.get("start_minimized", False)),
                window_x=data.get("window_x"),
                window_y=data.get("window_y"),
                overlay_width=int(data.get("overlay_width", 360)),
                overlay_height=int(data.get("overlay_height", 440)),
                always_on_top=bool(data.get("always_on_top", True)),
                active_avatar_id=data.get("active_avatar_id"),
                default_character_id=data.get("default_character_id"),
                animation=animation_preferences(data.get("animation")),
                lip_sync=data.get("lip_sync") is not False,
                mouth_intensity=animation_preferences({"intensity": data.get("mouth_intensity", 0.85)})["intensity"],
                voice=voice_preferences(data.get("voice")),
                piper_model_path=data.get("piper_model_path", "") if isinstance(data.get("piper_model_path", ""), str) else "",
                voice_language=voice_lang,
                conversation_mode=conv_mode,
                custom_settings_path=settings_path,
            )
        except Exception as exc:
            logger.warning("Failed to load companion settings from %s: %s; using defaults.", path, exc)
            return cls(custom_settings_path=settings_path)

    def save(self, settings_path: Path | None = None) -> None:
        """Persist settings to JSON file atomically."""
        path = settings_path or self.custom_settings_path or get_default_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data.pop("custom_settings_path", None)
        if data["animation"] == animation_preferences():
            data.pop("animation")
        if data["lip_sync"] is True:
            data.pop("lip_sync")
        if data["mouth_intensity"] == 0.85:
            data.pop("mouth_intensity")

        if data["voice"] == voice_preferences():
            data.pop("voice")
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=".companion-", delete=False) as stream:
                tmp_path = Path(stream.name)
                json.dump(data, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            tmp_path.replace(path)
        except Exception as exc:
            logger.error("Failed to save companion settings to %s: %s", path, exc)
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
