"""Secure local document parser for PDF and DOCX CVs.

Validates extensions, magic byte signatures, file size, and page bounds.
Rejects encrypted, password-protected, or malformed documents.
Does not execute embedded scripts or macros.
"""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import docx
import pypdf
import pypdf.errors

# Validation thresholds
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_PAGE_COUNT = 20
MAX_TEXT_CHARACTERS = 500_000

# DOCX archive safety thresholds (Zip Bomb & Path Traversal defense)
MAX_DOCX_ENTRY_COUNT = 500
MAX_DOCX_SINGLE_ENTRY_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_DOCX_COMPRESSION_RATIO = 100.0

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"


class DocumentValidationError(Exception):
    """Base error for document validation failures."""


class UnsupportedFormatError(DocumentValidationError):
    """Raised when file extension or magic signature is unsupported."""


class EncryptedDocumentError(DocumentValidationError):
    """Raised when document is password-protected or encrypted."""


class MalformedDocumentError(DocumentValidationError):
    """Raised when document is corrupted, malformed, or cannot be parsed."""


class DocumentLimitExceededError(DocumentValidationError):
    """Raised when document exceeds size or page count limits."""


def validate_docx_archive(zf: zipfile.ZipFile, doc_name: str = "document") -> None:
    """Validate DOCX zip archive against zip bomb, path traversal, entry count, and structure bounds.

    Pure in-memory inspection. Never extracts entries to disk or executes embedded macros.
    """
    infolist = zf.infolist()
    if len(infolist) > MAX_DOCX_ENTRY_COUNT:
        raise DocumentLimitExceededError(
            f"DOCX archive '{doc_name}' exceeds maximum entry count limit ({len(infolist)} > {MAX_DOCX_ENTRY_COUNT})."
        )

    namelist = set()
    total_uncompressed = 0

    for info in infolist:
        fname = info.filename
        namelist.add(fname)

        # Path traversal checks
        norm_path = Path(fname)
        if (
            norm_path.is_absolute()
            or ".." in norm_path.parts
            or fname.startswith(("/", "\\"))
            or ":" in fname
        ):
            raise MalformedDocumentError(
                f"DOCX archive contains unsafe path traversal entry: '{fname}'."
            )

        # Entry uncompressed size check
        if info.file_size > MAX_DOCX_SINGLE_ENTRY_BYTES:
            raise DocumentLimitExceededError(
                f"DOCX entry '{fname}' exceeds uncompressed size limit ({info.file_size} > {MAX_DOCX_SINGLE_ENTRY_BYTES} bytes)."
            )

        total_uncompressed += info.file_size
        if total_uncompressed > MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES:
            raise DocumentLimitExceededError(
                f"DOCX archive total uncompressed size exceeds limit ({total_uncompressed} > {MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES} bytes)."
            )

        # Excessive compression ratio check (Zip Bomb defense)
        if info.file_size > 1024 * 1024:  # Only evaluate non-trivial entries (>1MB) to avoid tiny metadata false positives
            compressed = max(info.compress_size, 1)
            ratio = info.file_size / compressed
            if ratio > MAX_DOCX_COMPRESSION_RATIO:
                raise DocumentLimitExceededError(
                    f"DOCX entry '{fname}' exhibits excessive compression ratio ({ratio:.1f} > {MAX_DOCX_COMPRESSION_RATIO})."
                )

    if "word/document.xml" not in namelist:
        raise UnsupportedFormatError(
            f"File '{doc_name}' is a ZIP archive but does not contain a valid Word document (missing word/document.xml)."
        )


def validate_document_file(file_path: Path | str) -> tuple[Path, str]:
    """Validate file existence, extension, magic signature, and size bounds.

    Returns:
        tuple[Path, str]: (resolved_path, normalized_format ['pdf' | 'docx'])
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document file not found at: {path}")

    if not path.is_file():
        raise DocumentValidationError(f"Path is not a regular file: {path}")

    size = path.stat().st_size
    if size == 0:
        raise DocumentValidationError(f"Document file is empty (0 bytes): {path.name}")
    if size > MAX_FILE_SIZE_BYTES:
        raise DocumentLimitExceededError(
            f"Document exceeds maximum allowed size ({size} bytes > {MAX_FILE_SIZE_BYTES} bytes)."
        )

    ext = path.suffix.lower()
    if ext not in (".pdf", ".docx"):
        raise UnsupportedFormatError(
            f"Unsupported file extension '{ext}'. Only .pdf and .docx documents are supported."
        )

    # Read header magic bytes
    try:
        with open(path, "rb") as f:
            header = f.read(1024)
    except Exception as exc:
        raise DocumentValidationError(f"Failed to read document header: {exc}") from exc

    if ext == ".pdf":
        if not header.startswith(PDF_MAGIC):
            raise UnsupportedFormatError(
                f"File '{path.name}' has .pdf extension but lacks valid PDF magic signature (%PDF-)."
            )
        return path, "pdf"

    if ext == ".docx":
        if not header.startswith(ZIP_MAGIC):
            raise UnsupportedFormatError(
                f"File '{path.name}' has .docx extension but lacks valid ZIP magic signature."
            )
        try:
            with zipfile.ZipFile(path, "r") as zf:
                validate_docx_archive(zf, path.name)
        except (DocumentValidationError, DocumentLimitExceededError, UnsupportedFormatError, MalformedDocumentError):
            raise
        except zipfile.BadZipFile as exc:
            raise MalformedDocumentError(f"Corrupted or invalid DOCX archive: {exc}") from exc
        return path, "docx"

    raise UnsupportedFormatError(f"Unhandled file extension: {ext}")


def parse_pdf(file_bytes: bytes) -> str:
    """Parse text from PDF bytes securely with page and size bounds."""
    try:
        stream = io.BytesIO(file_bytes)
        reader = pypdf.PdfReader(stream)
    except Exception as exc:
        raise MalformedDocumentError(f"Failed to parse PDF document: {exc}") from exc

    if reader.is_encrypted:
        raise EncryptedDocumentError(
            "Encrypted or password-protected PDF documents are not supported. "
            "Please provide a decrypted or standard PDF."
        )

    num_pages = len(reader.pages)
    if num_pages > MAX_PAGE_COUNT:
        raise DocumentLimitExceededError(
            f"PDF has {num_pages} pages, which exceeds the maximum limit of {MAX_PAGE_COUNT} pages."
        )

    text_parts: list[str] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            raise MalformedDocumentError(f"Error extracting text from page {idx + 1}: {exc}") from exc

        total_chars += len(page_text)
        if total_chars > MAX_TEXT_CHARACTERS:
            raise DocumentLimitExceededError(
                f"Extracted document text exceeds {MAX_TEXT_CHARACTERS} characters."
            )
        text_parts.append(page_text)

    return "\n\n".join(text_parts).strip()


def parse_docx(file_bytes: bytes) -> str:
    """Parse text from DOCX bytes securely from paragraphs and tables."""
    stream = io.BytesIO(file_bytes)
    try:
        with zipfile.ZipFile(stream, "r") as zf:
            validate_docx_archive(zf, "in-memory-docx")
    except (DocumentValidationError, DocumentLimitExceededError, UnsupportedFormatError, MalformedDocumentError):
        raise
    except Exception as exc:
        raise MalformedDocumentError(f"Failed to inspect DOCX archive: {exc}") from exc

    stream.seek(0)
    try:
        doc = docx.Document(stream)
    except Exception as exc:
        raise MalformedDocumentError(f"Failed to parse DOCX document: {exc}") from exc

    text_parts: list[str] = []
    total_chars = 0

    # Extract paragraphs
    for p in doc.paragraphs:
        p_text = p.text.strip()
        if p_text:
            text_parts.append(p_text)
            total_chars += len(p_text)

    # Extract tables (resumes often use tables for layout)
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                row_str = " | ".join(row_cells)
                text_parts.append(row_str)
                total_chars += len(row_str)

    if total_chars > MAX_TEXT_CHARACTERS:
        raise DocumentLimitExceededError(
            f"Extracted document text exceeds {MAX_TEXT_CHARACTERS} characters."
        )

    return "\n".join(text_parts).strip()


def parse_document(file_path: Path | str) -> tuple[str, str, bytes]:
    """Validate and parse a document file on disk.

    Returns:
        tuple[str, str, bytes]: (extracted_text, file_format, raw_bytes)
    """
    path, fmt = validate_document_file(file_path)
    raw_bytes = path.read_bytes()

    if fmt == "pdf":
        extracted_text = parse_pdf(raw_bytes)
    elif fmt == "docx":
        extracted_text = parse_docx(raw_bytes)
    else:
        raise UnsupportedFormatError(f"Unsupported format: {fmt}")

    return extracted_text, fmt, raw_bytes
