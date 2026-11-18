"""Model management and validation for whisper.cpp models in Amane.

Provides secure model path resolution, file validation, SHA-256 checksum checks,
and atomic downloads from verified official whisper.cpp Hugging Face repositories.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable
import httpx


class STTModelError(Exception):
    """Base exception for STT model management errors."""


class ModelNotFoundError(STTModelError):
    """Raised when a requested STT model file cannot be found."""


class ModelCorruptError(STTModelError):
    """Raised when a model file is empty, truncated, or has an invalid checksum."""


class ModelDownloadError(STTModelError):
    """Raised when downloading a model fails or network connection is interrupted."""


DEFAULT_MODEL_NAME = "ggml-base"

# Verified official whisper.cpp models hosted on Hugging Face (ggerganov/whisper.cpp)
KNOWN_MODELS: dict[str, dict[str, Any]] = {
    "ggml-base": {
        "filename": "ggml-base.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        "sha256": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
        "size_bytes": 147951465,
        "description": "Base multilingual (~141 MB, recommended default CPU model)",
    },
    "ggml-tiny": {
        "filename": "ggml-tiny.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        "sha256": "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
        "size_bytes": 77691713,
        "description": "Tiny multilingual (~74 MB, lightweight fallback model)",
    },
    "ggml-large-v3-turbo-q5_0": {
        "filename": "ggml-large-v3-turbo-q5_0.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        "sha256": "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        "size_bytes": 574041195,
        "description": "Large v3 Turbo (5-bit quantized, ~547 MB, optional high-capacity model)",
    },
}


def get_default_models_dir() -> Path:
    """Resolve the default models storage directory in local application data.

    Matches Amane's local SQLite persistence location (%LOCALAPPDATA%\\Amane\\models).
    """
    env_dir = os.environ.get("AMANE_VOICE_STT_MODEL_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip())

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "models"
    return Path.home() / ".amane" / "models"


class STTModelManager:
    """Manages whisper.cpp model discovery, validation, and safe downloads."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        if models_dir is not None:
            self.models_dir = Path(models_dir)
        else:
            self.models_dir = get_default_models_dir()

        self._http_client = http_client

    def ensure_models_dir(self) -> Path:
        """Create and return the models directory if it does not already exist."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return self.models_dir

    def resolve_model_path(self, model_spec: str | Path) -> Path:
        """Resolve a model name or file path to an absolute Path object.

        Args:
            model_spec: Model key (e.g. 'ggml-base'), filename, or full path.

        Returns:
            Resolved Path object (may or may not exist yet).
        """
        spec_str = str(model_spec).strip()
        candidate_path = Path(spec_str)

        # 1. Direct path exists
        if candidate_path.is_file():
            return candidate_path.resolve()

        # 2. Check catalog filename
        if spec_str in KNOWN_MODELS:
            return (self.models_dir / KNOWN_MODELS[spec_str]["filename"]).resolve()

        # 3. Check directly inside models_dir
        in_dir = self.models_dir / spec_str
        if in_dir.is_file():
            return in_dir.resolve()

        # 4. Check with .bin extension
        if not spec_str.endswith(".bin"):
            in_dir_bin = self.models_dir / f"{spec_str}.bin"
            if in_dir_bin.is_file():
                return in_dir_bin.resolve()

        # Default to expected path in models_dir with .bin
        target_name = spec_str if spec_str.endswith(".bin") else f"{spec_str}.bin"
        return (self.models_dir / target_name).resolve()

    def is_model_available(self, model_spec: str | Path) -> bool:
        """Check if a model exists, is a regular file, and has non-zero size."""
        try:
            path = self.resolve_model_path(model_spec)
            return path.is_file() and path.stat().st_size > 0
        except Exception:
            return False

    def validate_model(
        self,
        model_spec: str | Path,
        verify_checksum: bool = False,
    ) -> Path:
        """Verify that a model file exists, is non-empty, and optionally matches its SHA-256 hash.

        Args:
            model_spec: Model name, filename, or Path.
            verify_checksum: If True, computes and checks SHA-256 against known catalog.

        Returns:
            Validated Path.

        Raises:
            ModelNotFoundError: If file does not exist.
            ModelCorruptError: If file is 0 bytes or checksum does not match.
        """
        path = self.resolve_model_path(model_spec)
        if not path.is_file():
            catalog_info = KNOWN_MODELS.get(str(model_spec), {})
            hint = f" Expected at: {path}."
            if catalog_info:
                hint += f" You can download it with: amane --download-stt-model {model_spec}"
            raise ModelNotFoundError(
                f"STT model '{model_spec}' not found.{hint}"
            )

        size = path.stat().st_size
        if size == 0:
            raise ModelCorruptError(
                f"STT model file '{path}' is empty (0 bytes). Delete it and re-download."
            )

        if verify_checksum:
            spec_key = str(model_spec)
            expected_sha = None
            if spec_key in KNOWN_MODELS:
                expected_sha = KNOWN_MODELS[spec_key]["sha256"]
            elif path.name in [info["filename"] for info in KNOWN_MODELS.values()]:
                for info in KNOWN_MODELS.values():
                    if info["filename"] == path.name:
                        expected_sha = info["sha256"]
                        break

            if expected_sha:
                computed_sha = self._compute_sha256(path)
                if computed_sha.lower() != expected_sha.lower():
                    raise ModelCorruptError(
                        f"Checksum mismatch for model '{path.name}'. "
                        f"Expected {expected_sha[:16]}..., got {computed_sha[:16]}..."
                    )

        return path

    def download_model(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        force: bool = False,
        progress_fn: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Safely download a verified model from Hugging Face to local models directory.

        Downloads to a temporary .part file and atomically renames upon completion.
        Never overwrites a valid existing model unless force=True.

        Args:
            model_name: Known model identifier in KNOWN_MODELS.
            force: Force re-download even if already present and valid.
            progress_fn: Optional callback receiving (downloaded_bytes, total_bytes).

        Returns:
            Path to downloaded model.

        Raises:
            STTModelError: If model is not in known verified catalog.
            ModelDownloadError: If download fails, is interrupted, or checksum fails.
        """
        if model_name not in KNOWN_MODELS:
            known_keys = ", ".join(KNOWN_MODELS.keys())
            raise STTModelError(
                f"Unknown model '{model_name}'. Known verified models: {known_keys}"
            )

        model_info = KNOWN_MODELS[model_name]
        self.ensure_models_dir()
        target_path = self.models_dir / model_info["filename"]

        if not force and target_path.is_file() and target_path.stat().st_size > 0:
            try:
                self.validate_model(target_path, verify_checksum=True)
                return target_path
            except ModelCorruptError:
                target_path.unlink(missing_ok=True)

        part_path = target_path.with_suffix(".part")
        part_path.unlink(missing_ok=True)

        url = model_info["url"]
        expected_sha = model_info["sha256"]
        hasher = hashlib.sha256()

        try:
            client_ctx = self._http_client if self._http_client is not None else httpx.Client(
                follow_redirects=True, timeout=180.0
            )
            with client_ctx as client:
                with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise ModelDownloadError(
                            f"Failed to download model from {url}: HTTP {response.status_code}"
                        )

                    total_bytes = int(response.headers.get("content-length", 0))
                    downloaded_bytes = 0

                    with open(part_path, "wb") as f:
                        for chunk in response.iter_bytes(chunk_size=131072):
                            if chunk:
                                f.write(chunk)
                                hasher.update(chunk)
                                downloaded_bytes += len(chunk)
                                if progress_fn and total_bytes > 0:
                                    progress_fn(downloaded_bytes, total_bytes)

            # Checksum validation
            downloaded_sha = hasher.hexdigest().lower()
            if downloaded_sha != expected_sha.lower():
                part_path.unlink(missing_ok=True)
                raise ModelDownloadError(
                    f"Downloaded model checksum mismatch for '{model_name}'. "
                    f"Expected {expected_sha[:16]}..., got {downloaded_sha[:16]}..."
                )

            # Atomic rename from .part to final file
            part_path.replace(target_path)
            return target_path

        except Exception as exc:
            part_path.unlink(missing_ok=True)
            if isinstance(exc, (ModelDownloadError, STTModelError)):
                raise
            raise ModelDownloadError(f"Error downloading model '{model_name}': {exc}") from exc

    def list_known_models(self) -> list[dict[str, Any]]:
        """Return catalog of known models with local installation status."""
        results = []
        for key, info in KNOWN_MODELS.items():
            path = self.models_dir / info["filename"]
            is_installed = path.is_file() and path.stat().st_size > 0
            size_mb = round(info["size_bytes"] / (1024 * 1024), 1)
            results.append(
                {
                    "name": key,
                    "filename": info["filename"],
                    "installed": is_installed,
                    "size_mb": size_mb,
                    "description": info["description"],
                    "path": str(path) if is_installed else None,
                }
            )
        return results

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        """Compute SHA-256 hash of a local file in 64KB blocks."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
