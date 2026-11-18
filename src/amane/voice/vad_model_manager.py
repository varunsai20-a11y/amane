"""VAD Model management and validation for Silero VAD ONNX in Amane.

Provides secure model path resolution under %LOCALAPPDATA%\\Amane\\models,
file integrity checks via SHA-256, and atomic downloads from official sources.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable
import httpx


class VADModelError(Exception):
    """Base exception for VAD model management errors."""


class VADModelNotFoundError(VADModelError):
    """Raised when the requested VAD model file cannot be found."""


class VADModelCorruptError(VADModelError):
    """Raised when a VAD model file is empty, truncated, or has an invalid checksum."""


class VADModelDownloadError(VADModelError):
    """Raised when downloading a VAD model fails or connection is interrupted."""


DEFAULT_VAD_MODEL_NAME = "silero_vad"

# Verified official Silero VAD v5 ONNX release from snakers4/silero-vad
KNOWN_VAD_MODELS: dict[str, dict[str, Any]] = {
    "silero_vad": {
        "filename": "silero_vad.onnx",
        "url": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        "sha256": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
        "size_bytes": 2333763,
        "description": "Silero VAD v5 ONNX (~2.2 MB, multilingual CPU voice activity detector)",
    },
}


def get_default_models_dir() -> Path:
    """Resolve the default models storage directory in local application data.

    Matches Amane's local storage convention (%LOCALAPPDATA%\\Amane\\models).
    Never stores models inside OneDrive or cloud-synced folders.
    """
    env_dir = os.environ.get("AMANE_VOICE_VAD_MODEL_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip())

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "models"

    return Path.home() / ".local" / "share" / "amane" / "models"


class VADModelManager:
    """Manages the lifecycle, validation, and atomic installation of Silero VAD models."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        """Initialize manager with target directory.

        Args:
            models_dir: Optional custom models directory. If None, uses default.
        """
        self.models_dir = Path(models_dir) if models_dir is not None else get_default_models_dir()

    def get_model_path(self, model_name: str = DEFAULT_VAD_MODEL_NAME) -> Path:
        """Resolve the expected path for a model without checking disk existence."""
        model_info = KNOWN_VAD_MODELS.get(model_name)
        if model_info is None:
            raise VADModelNotFoundError(f"Unknown VAD model '{model_name}'. Known: {list(KNOWN_VAD_MODELS)}")
        return self.models_dir / model_info["filename"]

    def is_model_available(self, model_name: str = DEFAULT_VAD_MODEL_NAME) -> bool:
        """Check if the model file exists on disk and is non-empty."""
        try:
            path = self.get_model_path(model_name)
            return path.is_file() and path.stat().st_size > 0
        except (VADModelError, OSError):
            return False

    def validate_model(self, model_name: str = DEFAULT_VAD_MODEL_NAME) -> Path:
        """Validate that the model file exists, is non-empty, and matches SHA-256.

        Returns:
            Resolved Path to validated model file.

        Raises:
            VADModelNotFoundError: If file does not exist.
            VADModelCorruptError: If file is empty or checksum fails.
        """
        path = self.get_model_path(model_name)
        model_info = KNOWN_VAD_MODELS[model_name]

        if not path.is_file():
            raise VADModelNotFoundError(
                f"VAD model file '{path.name}' not found at {path}. "
                f"Download required: {model_info['description']}."
            )

        file_size = path.stat().st_size
        if file_size == 0:
            raise VADModelCorruptError(f"VAD model file '{path}' is empty (0 bytes).")

        expected_sha = model_info.get("sha256")
        if expected_sha:
            computed_sha = self.compute_sha256(path)
            if computed_sha.lower() != expected_sha.lower():
                raise VADModelCorruptError(
                    f"VAD model '{path.name}' failed SHA-256 verification.\n"
                    f"Expected: {expected_sha}\n"
                    f"Computed: {computed_sha}"
                )

        return path

    def download_model(
        self,
        model_name: str = DEFAULT_VAD_MODEL_NAME,
        force: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
        client: httpx.Client | None = None,
    ) -> Path:
        """Download model atomically from official source with SHA-256 verification.

        Downloads to a temporary file (.tmp) first, validates checksum, and performs
        an atomic rename to prevent corrupt or partial model files on disk.
        """
        model_info = KNOWN_VAD_MODELS.get(model_name)
        if model_info is None:
            raise VADModelNotFoundError(f"Unknown VAD model '{model_name}'.")

        target_path = self.get_model_path(model_name)
        if not force and self.is_model_available(model_name):
            try:
                return self.validate_model(model_name)
            except VADModelCorruptError:
                pass  # Re-download corrupt file

        self.models_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".onnx.tmp")

        url = model_info["url"]
        expected_sha = model_info.get("sha256")

        try:
            http_client = client or httpx.Client(follow_redirects=True, timeout=60.0)
            with http_client.stream("GET", url) as response:
                response.raise_for_status()
                total_bytes = int(response.headers.get("content-length", 0))
                downloaded_bytes = 0

                with open(tmp_path, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        f.write(chunk)
                        downloaded_bytes += len(chunk)
                        if progress_callback:
                            progress_callback(downloaded_bytes, total_bytes)

            if tmp_path.stat().st_size == 0:
                raise VADModelCorruptError("Downloaded model file is empty (0 bytes).")

            if expected_sha:
                computed_sha = self.compute_sha256(tmp_path)
                if computed_sha.lower() != expected_sha.lower():
                    raise VADModelCorruptError(
                        f"Downloaded model failed SHA-256 validation.\n"
                        f"Expected: {expected_sha}\n"
                        f"Computed: {computed_sha}"
                    )

            # Atomic rename / replace
            tmp_path.replace(target_path)
            return target_path

        except Exception as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, (VADModelError, VADModelCorruptError)):
                raise
            raise VADModelDownloadError(f"Failed to download VAD model from {url}: {exc}") from exc

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute the SHA-256 hash of a file on disk."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
