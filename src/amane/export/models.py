"""Data models and exception definitions for the CV Export subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ExportFormat = Literal["PDF", "DOCX"]


class ExportError(Exception):
    """Base exception for all export subsystem errors."""


class ExportIntegrityError(ExportError):
    """Raised when tailored CV approval, hash integrity, or child CV document relationship fails."""


class ExportValidationError(ExportError):
    """Raised when generated document fails post-export readability, content, or hash validation."""


class ExportFileExistsError(ExportError):
    """Raised when target export file already exists and overwrite confirmation was not provided."""


class PathTraversalError(ExportError):
    """Raised when export destination or filename attempts to escape the designated export directory."""


class PDFUnicodeError(ExportError):
    """Raised when candidate profile text contains characters or scripts not supported by embedded fonts."""


@dataclass(frozen=True)
class ExportValidationResult:
    """Detailed result of automated document validation."""

    is_valid: bool
    format: str
    file_sha256: str
    extracted_text: str = ""
    sections_found: list[str] = field(default_factory=list)
    page_or_item_count: int = 0
    validation_notes: list[str] = field(default_factory=list)
    error_message: str | None = None


@dataclass(frozen=True)
class ExportArtifact:
    """Represents a successfully exported, validated, and persisted tailored CV document."""

    attachment_id: str
    application_id: str
    tailored_cv_id: str
    format: str  # "PDF" or "DOCX"
    storage_path: Path
    file_sha256: str
    file_size_bytes: int
    created_at: str
    validation_status: str = "VALIDATED"
    exporter_version: str = "1.0.0"
    sections_included: list[str] = field(default_factory=list)
