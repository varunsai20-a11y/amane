"""KWS Model management and validation for sherpa-onnx Zipformer KWS in Amane.

Provides secure model directory resolution under %LOCALAPPDATA%\\Amane\\models,
file integrity checks via SHA-256, atomic downloads/extraction from official sources,
and keyword rule generation.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import shutil
import tarfile
from typing import Any, Callable
import httpx


class KWSModelError(Exception):
    """Base exception for Keyword Spotter model management errors."""


class KWSModelNotFoundError(KWSModelError):
    """Raised when the requested KWS model files cannot be found on disk."""


class KWSModelCorruptError(KWSModelError):
    """Raised when a KWS model file is empty, truncated, or fails checksum verification."""


class KWSModelDownloadError(KWSModelError):
    """Raised when downloading or extracting a KWS model fails."""


DEFAULT_KWS_MODEL_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"

# Official verified release from k2-fsa/sherpa-onnx (Apache-2.0)
KNOWN_KWS_MODELS: dict[str, dict[str, Any]] = {
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        "archive_sha256": "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a",
        "archive_size": 17626723,
        "dir_name": "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
        "description": "sherpa-onnx GigaSpeech 3.3M Zipformer English KWS (~16.8 MB, Apache-2.0)",
        "files": {
            "tokens.txt": {
                "sha256": "fd2ded4050a55d2b1578870ba8697d02371980217806b7558bd0a5cc60f3ba53",
                "size": 5006,
            },
            "bpe.model": {
                "sha256": "c8a2a0129c4ab8e463164c142f82d25649661b122c8cd0b7aab5c9e80b90ad24",
                "size": 244837,
            },
            "encoder.onnx": {
                "filename": "encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                "sha256": "063fbc1aeae8a9b574607a331a00e60371846ef9eaa3c1d9ea48176665dfc693",
                "size": 12174219,
            },
            "encoder.int8.onnx": {
                "filename": "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                "sha256": "1e721676515bcd42a186979733981213c66c80db680e1cc582dfedf3be76e678",
                "size": 4807159,
            },
            "decoder.onnx": {
                "filename": "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                "sha256": "f61ebd3eed3773a44d088d53dfae92dbb6aec4839f4dcaee2d402414741663a3",
                "size": 1063189,
            },
            "decoder.int8.onnx": {
                "filename": "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                "sha256": "e40ff43297abe815e8898494c17e71bba2152d9d40fa3eb803f75d0f7533329a",
                "size": 277985,
            },
            "joiner.onnx": {
                "filename": "joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
                "sha256": "0d7a37e749d8055223029318d6ffae82db1dae2d315d0892a68ba5dad17c1d2d",
                "size": 642462,
            },
            "joiner.int8.onnx": {
                "filename": "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                "sha256": "eae9da0c7e1e6c6a3f4cc42d167899c388f6c6701b94cb96320e4f55df79624c",
                "size": 163380,
            },
        },
    },
}


def get_default_models_dir() -> Path:
    """Resolve the default models storage directory in local application data.

    Matches Amane's local storage convention (%LOCALAPPDATA%\\Amane\\models).
    Never stores models inside OneDrive or cloud-synced folders.
    """
    env_dir = os.environ.get("AMANE_VOICE_KWS_MODEL_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip())

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None and local_app_data.strip():
        return Path(local_app_data) / "Amane" / "models"

    return Path.home() / ".local" / "share" / "amane" / "models"


class KWSModelPaths:
    """Container holding resolved paths to individual KWS model assets."""

    def __init__(
        self,
        model_dir: Path,
        tokens: Path,
        encoder: Path,
        decoder: Path,
        joiner: Path,
        bpe_model: Path | None = None,
        keywords_file: Path | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.tokens = tokens
        self.encoder = encoder
        self.decoder = decoder
        self.joiner = joiner
        self.bpe_model = bpe_model
        self.keywords_file = keywords_file

    def __repr__(self) -> str:
        return (
            f"KWSModelPaths(model_dir={self.model_dir}, "
            f"encoder={self.encoder.name}, "
            f"decoder={self.decoder.name}, "
            f"joiner={self.joiner.name})"
        )


class KWSModelManager:
    """Manages the discovery, SHA-256 validation, and atomic installation of KWS models."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        """Initialize KWS model manager.

        Args:
            models_dir: Optional custom models directory. If None, uses default.
        """
        self.models_dir = Path(models_dir) if models_dir is not None else get_default_models_dir()

    def get_model_dir(self, model_name: str = DEFAULT_KWS_MODEL_NAME) -> Path:
        """Resolve expected model directory path."""
        info = KNOWN_KWS_MODELS.get(model_name)
        if info is None:
            raise KWSModelNotFoundError(f"Unknown KWS model '{model_name}'. Known: {list(KNOWN_KWS_MODELS)}")
        return self.models_dir / info["dir_name"]

    def is_model_available(
        self,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        use_int8: bool = False,
    ) -> bool:
        """Check if all required model files are present and non-empty on disk."""
        try:
            paths = self.get_model_paths(model_name=model_name, use_int8=use_int8)
            required = [paths.tokens, paths.encoder, paths.decoder, paths.joiner]
            return all(p.is_file() and p.stat().st_size > 0 for p in required)
        except (KWSModelError, OSError):
            return False

    def get_model_paths(
        self,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        use_int8: bool = False,
    ) -> KWSModelPaths:
        """Resolve the paths for the constituent ONNX models, tokens, and BPE tokenizer."""
        info = KNOWN_KWS_MODELS.get(model_name)
        if info is None:
            raise KWSModelNotFoundError(f"Unknown KWS model '{model_name}'.")

        model_dir = self.get_model_dir(model_name)
        tokens_path = model_dir / "tokens.txt"
        bpe_path = model_dir / "bpe.model"

        if use_int8:
            encoder_name = info["files"]["encoder.int8.onnx"]["filename"]
            decoder_name = info["files"]["decoder.int8.onnx"]["filename"]
            joiner_name = info["files"]["joiner.int8.onnx"]["filename"]
        else:
            encoder_name = info["files"]["encoder.onnx"]["filename"]
            decoder_name = info["files"]["decoder.onnx"]["filename"]
            joiner_name = info["files"]["joiner.onnx"]["filename"]

        return KWSModelPaths(
            model_dir=model_dir,
            tokens=tokens_path,
            encoder=model_dir / encoder_name,
            decoder=model_dir / decoder_name,
            joiner=model_dir / joiner_name,
            bpe_model=bpe_path if bpe_path.exists() else None,
            keywords_file=model_dir / "keywords.txt",
        )

    def validate_model(
        self,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        use_int8: bool = False,
        verify_checksums: bool = True,
    ) -> KWSModelPaths:
        """Validate that all required model assets exist, are non-empty, and match SHA-256.

        Returns:
            KWSModelPaths with validated asset paths.

        Raises:
            KWSModelNotFoundError: If model directory or any required file is missing.
            KWSModelCorruptError: If any file is empty or fails checksum verification.
        """
        paths = self.get_model_paths(model_name=model_name, use_int8=use_int8)
        info = KNOWN_KWS_MODELS[model_name]

        if not paths.model_dir.is_dir():
            raise KWSModelNotFoundError(
                f"KWS model directory '{paths.model_dir.name}' not found at {paths.model_dir}. "
                f"Installation required: {info['description']}."
            )

        # Check required files
        check_list = [
            ("tokens.txt", paths.tokens, info["files"]["tokens.txt"]["sha256"]),
            (
                "encoder.int8.onnx" if use_int8 else "encoder.onnx",
                paths.encoder,
                info["files"]["encoder.int8.onnx" if use_int8 else "encoder.onnx"]["sha256"],
            ),
            (
                "decoder.int8.onnx" if use_int8 else "decoder.onnx",
                paths.decoder,
                info["files"]["decoder.int8.onnx" if use_int8 else "decoder.onnx"]["sha256"],
            ),
            (
                "joiner.int8.onnx" if use_int8 else "joiner.onnx",
                paths.joiner,
                info["files"]["joiner.int8.onnx" if use_int8 else "joiner.onnx"]["sha256"],
            ),
        ]

        if paths.bpe_model and paths.bpe_model.exists():
            check_list.append(("bpe.model", paths.bpe_model, info["files"]["bpe.model"]["sha256"]))

        for label, file_path, expected_sha in check_list:
            if not file_path.is_file():
                raise KWSModelNotFoundError(f"KWS model file '{label}' ({file_path.name}) not found at {file_path}")
            if file_path.stat().st_size == 0:
                raise KWSModelCorruptError(f"KWS model file '{label}' is empty (0 bytes).")
            if verify_checksums and expected_sha:
                computed_sha = self.compute_sha256(file_path)
                if computed_sha.lower() != expected_sha.lower():
                    raise KWSModelCorruptError(
                        f"KWS model file '{label}' failed SHA-256 verification.\n"
                        f"Expected: {expected_sha}\n"
                        f"Computed: {computed_sha}"
                    )

        return paths

    def download_model(
        self,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        force: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
        client: httpx.Client | None = None,
    ) -> KWSModelPaths:
        """Download model archive from official repository, verify checksum, and extract atomically.

        Downloads archive to a temporary file (.tmp), verifies SHA-256, extracts to
        a temporary folder (.tmp_extract), and performs atomic rename to prevent
        corrupted or partial installations.
        """
        info = KNOWN_KWS_MODELS.get(model_name)
        if info is None:
            raise KWSModelNotFoundError(f"Unknown KWS model '{model_name}'.")

        target_dir = self.get_model_dir(model_name)
        if not force and self.is_model_available(model_name):
            try:
                return self.validate_model(model_name, verify_checksums=True)
            except KWSModelCorruptError:
                pass  # Re-download corrupt installation

        self.models_dir.mkdir(parents=True, exist_ok=True)
        tmp_archive = target_dir.with_suffix(".tar.bz2.tmp")
        tmp_extract_dir = target_dir.with_name(f"{target_dir.name}.extract_tmp")

        url = info["url"]
        expected_archive_sha = info.get("archive_sha256")

        try:
            http_client = client or httpx.Client(follow_redirects=True, timeout=120.0)
            with http_client.stream("GET", url) as response:
                response.raise_for_status()
                total_bytes = int(response.headers.get("content-length", 0))
                downloaded_bytes = 0

                with open(tmp_archive, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        f.write(chunk)
                        downloaded_bytes += len(chunk)
                        if progress_callback:
                            progress_callback(downloaded_bytes, total_bytes)

            if tmp_archive.stat().st_size == 0:
                raise KWSModelCorruptError("Downloaded KWS archive is empty (0 bytes).")

            if expected_archive_sha:
                computed_sha = self.compute_sha256(tmp_archive)
                if computed_sha.lower() != expected_archive_sha.lower():
                    raise KWSModelCorruptError(
                        f"Downloaded KWS archive failed SHA-256 verification.\n"
                        f"Expected: {expected_archive_sha}\n"
                        f"Computed: {computed_sha}"
                    )

            # Extract archive
            if tmp_extract_dir.exists():
                shutil.rmtree(tmp_extract_dir, ignore_errors=True)
            tmp_extract_dir.mkdir(parents=True, exist_ok=True)

            with tarfile.open(tmp_archive, mode="r:bz2") as tar:
                tar.extractall(path=tmp_extract_dir)

            # Inside the extracted tar, files are typically under info["dir_name"]
            extracted_sub = tmp_extract_dir / info["dir_name"]
            source_dir = extracted_sub if extracted_sub.is_dir() else tmp_extract_dir

            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)

            # Move/rename into target_dir
            source_dir.rename(target_dir)

            # Clean up temporary archive and extract folder
            if tmp_archive.exists():
                tmp_archive.unlink(missing_ok=True)
            if tmp_extract_dir.exists():
                shutil.rmtree(tmp_extract_dir, ignore_errors=True)

            return self.validate_model(model_name, verify_checksums=False)

        except Exception as exc:
            if tmp_archive.exists():
                tmp_archive.unlink(missing_ok=True)
            if tmp_extract_dir.exists():
                shutil.rmtree(tmp_extract_dir, ignore_errors=True)
            if isinstance(exc, (KWSModelError, KWSModelCorruptError)):
                raise
            raise KWSModelDownloadError(f"Failed to download and extract KWS model from {url}: {exc}") from exc

    def create_keywords_file(
        self,
        keywords: list[str] | str,
        target_path: Path | str | None = None,
        model_name: str = DEFAULT_KWS_MODEL_NAME,
        boost_score: float = 1.5,
        threshold: float = 0.25,
    ) -> Path:
        """Create a formatted keywords.txt file for sherpa-onnx KeywordSpotter.

        Supports wake words such as 'Amane'. Tokenizes into BPE tokens using bpe.model
        or canonical verified token mapping. Each line contains space-separated tokens.
        """
        paths = self.get_model_paths(model_name=model_name)
        out_file = Path(target_path) if target_path is not None else paths.keywords_file
        assert out_file is not None

        if isinstance(keywords, str):
            keyword_list = [keywords]
        else:
            keyword_list = list(keywords)

        lines: list[str] = []
        for kw in keyword_list:
            kw_clean = kw.strip()
            if not kw_clean:
                continue

            # Tokenize using verified BPE rule or bpe.model
            token_str = self.tokenize_keyword(kw_clean, bpe_model_path=paths.bpe_model)
            lines.append(token_str)

        content = "\n".join(lines) + "\n"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(content, encoding="utf-8")
        return out_file

    @staticmethod
    def tokenize_keyword(keyword: str, bpe_model_path: Path | None = None) -> str:
        """Tokenize an English keyword into BPE tokens for GigaSpeech 3.3M Zipformer.

        For example, 'Amane' -> '▁A MAN E'.
        Uses SentencePieceProcessor if available and bpe_model_path exists;
        otherwise uses verified canonical token mapping.
        """
        kw_upper = keyword.strip().upper()

        # Canonical token mappings for common keywords
        KNOWN_MAPPINGS: dict[str, str] = {
            "AMANE": "▁A MAN E",
            "AMANI": "▁A MAN I",
            "HELLO WORLD": "▁HE LL O ▁WORLD",
            "ALEXA": "▁A LE X A",
            "HEY SIRI": "▁HE Y ▁S I RI",
            "HI GOOGLE": "▁HI ▁GO O G LE",
        }
        if kw_upper in KNOWN_MAPPINGS:
            return KNOWN_MAPPINGS[kw_upper]

        if bpe_model_path and bpe_model_path.is_file():
            try:
                import sentencepiece as spm
                sp = spm.SentencePieceProcessor()
                sp.load(str(bpe_model_path))
                pieces = sp.encode_as_pieces(kw_upper)
                return " ".join(pieces)
            except Exception:
                pass

        # Fallback: simple character/subword mapping
        return "▁" + " ".join(list(kw_upper))

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute SHA-256 hash of a file on disk."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
