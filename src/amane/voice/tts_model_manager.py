"""VOICEVOX Core runtime asset and model management for Amane.

Provides secure discovery, validation, and retrieval of VOICEVOX Core runtime assets:
- ONNX Runtime dynamic library (voicevox_onnxruntime.dll)
- Open JTalk UTF-8 dictionary (open_jtalk_dic_utf_8-1.11)
- Pre-trained voice models (.vvm files, e.g. 0.vvm, 1.vvm)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import httpx


class TTSModelError(Exception):
    """Base exception for TTS asset and model management errors."""


class TTSModelNotFoundError(TTSModelError):
    """Raised when a required TTS asset or model cannot be found."""


class TTSModelCorruptError(TTSModelError):
    """Raised when an asset or model file is empty, truncated, or malformed."""


class TTSModelDownloadError(TTSModelError):
    """Raised when downloading a TTS runtime asset fails."""


# Official verified VOICEVOX runtime asset sources
DEFAULT_ASSET_URLS: dict[str, dict[str, Any]] = {
    "onnxruntime": {
        "url": "https://github.com/VOICEVOX/onnxruntime-builder/releases/download/voicevox_onnxruntime-1.23.2/voicevox_onnxruntime-win-x64-1.23.2.tgz",
        "size_bytes": 5414881,
        "description": "VOICEVOX ONNX Runtime Windows x64 CPU dynamic library",
    },
    "open_jtalk_dic": {
        "url": "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz",
        "size_bytes": 23646843,
        "description": "Open JTalk UTF-8 dictionary",
    },
    "0.vvm": {
        "url": "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.0/0.vvm",
        "size_bytes": 59308488,
        "description": "Voice Model 0 (Shikoku Metan, Zundamon, Tsumugi, Hau)",
    },
    "1.vvm": {
        "url": "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.0/1.vvm",
        "size_bytes": 60571189,
        "description": "Voice Model 1 (Meimei Himari)",
    },
}


def get_default_voicevox_dir() -> Path:
    """Resolve the default directory for VOICEVOX Core runtime assets.

    Matches Amane's local storage convention (%LOCALAPPDATA%\\Amane\\voicevox).
    """
    env_dir = os.environ.get("AMANE_VOICE_TTS_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip())

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "voicevox"
    return Path.home() / ".amane" / "voicevox"


class TTSModelManager:
    """Manages discovery and validation of VOICEVOX Core runtime assets."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        if base_dir is not None:
            self.base_dir = Path(base_dir)
        else:
            self.base_dir = get_default_voicevox_dir()

        self._http_client = http_client

    def get_onnxruntime_path(self) -> Path:
        """Resolve the path to voicevox_onnxruntime.dll.

        Searches within base_dir/onnxruntime recursively for voicevox_onnxruntime.dll.
        """
        # Direct check in common extraction layouts
        candidates = [
            self.base_dir / "onnxruntime" / "lib" / "voicevox_onnxruntime.dll",
            self.base_dir / "onnxruntime" / "voicevox_onnxruntime.dll",
        ]
        for candidate in candidates:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate

        # Recursive search in onnxruntime directory
        ort_dir = self.base_dir / "onnxruntime"
        if ort_dir.is_dir():
            for dll in ort_dir.rglob("voicevox_onnxruntime.dll"):
                if dll.is_file() and dll.stat().st_size > 0:
                    return dll

        # Also check base_dir itself
        for dll in self.base_dir.glob("voicevox_onnxruntime*.dll"):
            if dll.is_file() and dll.stat().st_size > 0:
                return dll

        raise TTSModelNotFoundError(
            f"VOICEVOX ONNX Runtime DLL not found in {self.base_dir / 'onnxruntime'}."
        )

    def get_open_jtalk_dict_path(self) -> Path:
        """Resolve the path to the Open JTalk UTF-8 dictionary directory."""
        candidates = [
            self.base_dir / "open_jtalk_dic_utf_8-1.11",
            self.base_dir / "dict" / "open_jtalk_dic_utf_8-1.11",
            self.base_dir / "dict",
        ]
        for candidate in candidates:
            if candidate.is_dir() and (candidate / "sys.dic").is_file():
                return candidate

        # Search for sys.dic anywhere under base_dir
        for sys_dic in self.base_dir.rglob("sys.dic"):
            if sys_dic.is_file() and sys_dic.stat().st_size > 0:
                return sys_dic.parent

        raise TTSModelNotFoundError(
            f"Open JTalk dictionary not found in {self.base_dir} (expected sys.dic)."
        )

    def get_model_path(self, model_name: str = "1.vvm") -> Path:
        """Resolve the path to a specific .vvm voice model file."""
        if not model_name.endswith(".vvm"):
            model_name = f"{model_name}.vvm"

        candidates = [
            self.base_dir / "models" / model_name,
            self.base_dir / model_name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                if candidate.stat().st_size == 0:
                    raise TTSModelCorruptError(f"Voice model file {candidate} is 0 bytes.")
                return candidate

        raise TTSModelNotFoundError(
            f"Voice model '{model_name}' not found in {self.base_dir / 'models'}."
        )

    def list_available_models(self) -> list[str]:
        """List filenames of all available .vvm voice models in the models directory."""
        models_dir = self.base_dir / "models"
        if not models_dir.is_dir():
            return []

        models: list[str] = []
        for vvm in models_dir.glob("*.vvm"):
            if vvm.is_file() and vvm.stat().st_size > 0:
                models.append(vvm.name)
        return sorted(models)

    def is_ready(self) -> bool:
        """Check whether all required runtime components (ONNX runtime, dict, model 1.vvm) exist."""
        try:
            self.get_onnxruntime_path()
            self.get_open_jtalk_dict_path()
            self.get_model_path("1.vvm")
            return True
        except (TTSModelNotFoundError, TTSModelCorruptError):
            return False
