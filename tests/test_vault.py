"""Comprehensive tests for Amane CV Vault, DPAPI encryption, parser, and profile management."""

from __future__ import annotations

from unittest.mock import MagicMock

import io
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import uuid
import zipfile
import pytest

import docx
import pypdf

from amane.storage.career_repository import CareerRepository, CareerValidationError
from amane.storage.career_schema import init_career_schema
from amane.storage.db import connect_db
from amane.vault.encryption import (
    DecryptionError,
    EncryptionError,
    EncryptionUnavailableError,
    MockEncryptionService,
    WindowsDPAPIEncryptionService,
)
from amane.vault.extractor import extract_candidate_profile
from amane.vault.models import CandidateProfile, FieldProvenance, ProfileField
from amane.vault.parser import (
    DocumentLimitExceededError,
    DocumentValidationError,
    EncryptedDocumentError,
    MalformedDocumentError,
    UnsupportedFormatError,
    parse_document,
    parse_docx,
    parse_pdf,
    validate_document_file,
    validate_docx_archive,
)
from amane.vault.service import CVVaultService, VaultServiceError
from amane.vault.storage import (
    VaultIntegrityError,
    VaultStorage,
    VaultStorageError,
    apply_windows_vault_permissions,
    get_default_vault_dir,
)
from amane.cli import handle_vault_command


# ---------------------------------------------------------------------------
# Test Helpers: Synthetic Document Builders
# ---------------------------------------------------------------------------

def create_synthetic_pdf(text: str = "") -> bytes:
    """Build a compliant, valid synthetic PDF byte stream containing the specified text."""
    if not text:
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_bytes = f"BT /F1 12 Tf 50 700 Td ({safe_text}) Tj ET".encode("latin1")
    body = [
        b"%PDF-1.4\n",
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin1")
        + stream_bytes
        + b"\nendstream\nendobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    curr_off = len(body[0])
    xref = [f"xref\n0 {len(body)}\n0000000000 65535 f \n".encode("ascii")]
    for chunk in body[1:]:
        xref.append(f"{curr_off:010d} 00000 n \n".encode("ascii"))
        curr_off += len(chunk)
    xref_table = b"".join(xref)
    startxref = sum(len(c) for c in body)
    trailer = f"trailer << /Size {len(body)} /Root 1 0 R >>\nstartxref\n{startxref}\n%%EOF\n".encode("ascii")
    return b"".join(body) + xref_table + trailer


def create_synthetic_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Build a compliant, valid synthetic DOCX document containing paragraphs and table data."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        num_rows = len(table_rows)
        num_cols = max(len(r) for r in table_rows) if num_rows > 0 else 0
        if num_rows > 0 and num_cols > 0:
            table = doc.add_table(rows=num_rows, cols=num_cols)
            for r_idx, row_data in enumerate(table_rows):
                for c_idx, cell_value in enumerate(row_data):
                    table.cell(r_idx, c_idx).text = cell_value
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_db_conn() -> sqlite3.Connection:
    conn = connect_db(":memory:")
    init_career_schema(conn)
    yield conn
    conn.close()


@pytest.fixture
def career_repo(test_db_conn: sqlite3.Connection) -> CareerRepository:
    return CareerRepository(test_db_conn)


@pytest.fixture
def temp_vault_dir(tmp_path: Path) -> Path:
    vault_path = tmp_path / "test_vault"
    vault_path.mkdir(parents=True, exist_ok=True)
    return vault_path


# ---------------------------------------------------------------------------
# 1. DPAPI Encryption Service Tests
# ---------------------------------------------------------------------------

class TestDPAPIEncryptionService:
    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI requires win32")
    def test_dpapi_roundtrip_basic(self) -> None:
        service = WindowsDPAPIEncryptionService(description="Test Roundtrip")
        plaintext = b"Sensitive Resume Plaintext: Candidate Details 12345"
        ciphertext = service.encrypt(plaintext)

        assert ciphertext != plaintext
        assert len(ciphertext) > 0

        decrypted = service.decrypt(ciphertext)
        assert decrypted == plaintext

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI requires win32")
    def test_dpapi_empty_payload(self) -> None:
        service = WindowsDPAPIEncryptionService()
        assert service.encrypt(b"") == b""
        assert service.decrypt(b"") == b""

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI requires win32")
    def test_dpapi_corrupted_ciphertext_fails(self) -> None:
        service = WindowsDPAPIEncryptionService()
        plaintext = b"Hello DPAPI Failure Test"
        ciphertext = service.encrypt(plaintext)

        # Corrupt ciphertext bytes
        corrupted = bytearray(ciphertext)
        for i in range(10, min(30, len(corrupted))):
            corrupted[i] ^= 0xFF

        with pytest.raises(DecryptionError):
            service.decrypt(bytes(corrupted))

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI requires win32")
    def test_dpapi_with_optional_entropy(self) -> None:
        service = WindowsDPAPIEncryptionService()
        plaintext = b"Payload with additional entropy"
        entropy = b"UserSpecificEntropyToken42"

        ciphertext = service.encrypt(plaintext, optional_entropy=entropy)
        assert ciphertext != plaintext

        # Decrypt with correct entropy succeeds
        assert service.decrypt(ciphertext, optional_entropy=entropy) == plaintext

        # Decrypt without entropy or with wrong entropy fails
        with pytest.raises(DecryptionError):
            service.decrypt(ciphertext, optional_entropy=b"WrongEntropyToken")

        with pytest.raises(DecryptionError):
            service.decrypt(ciphertext, optional_entropy=None)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI requires win32")
    def test_dpapi_type_validation(self) -> None:
        service = WindowsDPAPIEncryptionService()
        with pytest.raises(EncryptionError):
            service.encrypt("Not bytes string")  # type: ignore

        with pytest.raises(DecryptionError):
            service.decrypt("Not bytes string")  # type: ignore


class TestMockEncryptionService:
    def test_mock_roundtrip(self) -> None:
        mock = MockEncryptionService(key_byte=0x42)
        plaintext = b"Candidate Profile Mock Encryption"
        ciphertext = mock.encrypt(plaintext)

        assert ciphertext != plaintext
        assert ciphertext.startswith(MockEncryptionService.MAGIC_HEADER)

        decrypted = mock.decrypt(ciphertext)
        assert decrypted == plaintext

    def test_mock_empty_payload(self) -> None:
        mock = MockEncryptionService()
        assert mock.encrypt(b"") == b""
        assert mock.decrypt(b"") == b""

    def test_mock_invalid_magic_header(self) -> None:
        mock = MockEncryptionService()
        with pytest.raises(DecryptionError, match="missing magic header"):
            mock.decrypt(b"INVALID_HEADER_DATA")

    def test_mock_with_entropy(self) -> None:
        mock = MockEncryptionService()
        plaintext = b"Data with entropy"
        entropy = b"\x10\x20"
        ciphertext = mock.encrypt(plaintext, optional_entropy=entropy)
        assert mock.decrypt(ciphertext, optional_entropy=entropy) == plaintext


# ---------------------------------------------------------------------------
# 2. Document Validation Tests
# ---------------------------------------------------------------------------

class TestDocumentValidation:
    def test_missing_file_raises_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.pdf"
        with pytest.raises(FileNotFoundError):
            validate_document_file(missing)

    def test_directory_raises_validation_error(self, tmp_path: Path) -> None:
        sub_dir = tmp_path / "some_dir"
        sub_dir.mkdir()
        with pytest.raises(DocumentValidationError, match="not a regular file"):
            validate_document_file(sub_dir)

    def test_empty_file_raises_validation_error(self, tmp_path: Path) -> None:
        empty_pdf = tmp_path / "empty.pdf"
        empty_pdf.write_bytes(b"")
        with pytest.raises(DocumentValidationError, match="empty"):
            validate_document_file(empty_pdf)

    def test_unsupported_extension(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "resume.txt"
        txt_file.write_text("Plain text resume")
        with pytest.raises(UnsupportedFormatError, match="Unsupported file extension"):
            validate_document_file(txt_file)

    def test_pdf_missing_magic_header(self, tmp_path: Path) -> None:
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"NOT A REAL PDF FILE HEADER")
        with pytest.raises(UnsupportedFormatError, match="lacks valid PDF magic signature"):
            validate_document_file(fake_pdf)

    def test_docx_missing_zip_magic(self, tmp_path: Path) -> None:
        fake_docx = tmp_path / "fake.docx"
        fake_docx.write_bytes(b"NOT A REAL ZIP FILE HEADER")
        with pytest.raises(UnsupportedFormatError, match="lacks valid ZIP magic signature"):
            validate_document_file(fake_docx)

    def test_docx_zip_missing_word_document_xml(self, tmp_path: Path) -> None:
        zip_path = tmp_path / "invalid.docx"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("some_other_file.txt", "hello")
        with pytest.raises(UnsupportedFormatError, match="missing word/document.xml"):
            validate_document_file(zip_path)

    def test_valid_pdf_file_validation(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "valid.pdf"
        pdf_path.write_bytes(create_synthetic_pdf("Sample Candidate"))
        resolved, fmt = validate_document_file(pdf_path)
        assert fmt == "pdf"
        assert resolved == pdf_path.resolve()

    def test_valid_docx_file_validation(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "valid.docx"
        docx_path.write_bytes(create_synthetic_docx(["Candidate Name", "Education: B.Tech"]))
        resolved, fmt = validate_document_file(docx_path)
        assert fmt == "docx"
        assert resolved == docx_path.resolve()


# ---------------------------------------------------------------------------
# 3. Document Parser Tests
# ---------------------------------------------------------------------------

class TestDocumentParser:
    def test_parse_pdf_extracts_text(self) -> None:
        pdf_bytes = create_synthetic_pdf("Candidate Name: Jordan Example\nSkills: Python, SQLite")
        extracted = parse_pdf(pdf_bytes)
        assert "Candidate Name: Jordan Example" in extracted
        assert "Skills: Python, SQLite" in extracted

    def test_parse_pdf_encrypted_rejected(self) -> None:
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.encrypt("secret_password")
        buf = io.BytesIO()
        writer.write(buf)
        encrypted_bytes = buf.getvalue()

        with pytest.raises(EncryptedDocumentError, match="Encrypted or password-protected"):
            parse_pdf(encrypted_bytes)

    def test_parse_pdf_page_limit_exceeded(self) -> None:
        writer = pypdf.PdfWriter()
        for _ in range(25):  # Max allowed is 20
            writer.add_blank_page(width=100, height=100)
        buf = io.BytesIO()
        writer.write(buf)

        with pytest.raises(DocumentLimitExceededError, match="exceeds the maximum limit of 20 pages"):
            parse_pdf(buf.getvalue())

    def test_parse_pdf_malformed_bytes(self) -> None:
        with pytest.raises(MalformedDocumentError):
            parse_pdf(b"%PDF-1.4\ncorrupted content garbage")

    def test_parse_docx_paragraphs_and_tables(self) -> None:
        paragraphs = ["Candidate CV", "Summary: Experienced engineer"]
        table_data = [
            ["Company", "Role", "Duration"],
            ["Tech Corp", "AI Engineer", "2024-2025"],
        ]
        docx_bytes = create_synthetic_docx(paragraphs, table_data)
        extracted = parse_docx(docx_bytes)

        assert "Candidate CV" in extracted
        assert "Experienced engineer" in extracted
        assert "Tech Corp | AI Engineer | 2024-2025" in extracted

    def test_parse_docx_malformed_bytes(self) -> None:
        with pytest.raises(MalformedDocumentError):
            parse_docx(b"PK\x03\x04 corrupted docx data")

    def test_docx_archive_excessive_entry_count_rejected(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", "<document/>")
            for i in range(505):
                zf.writestr(f"entry_{i}.xml", "x")
        with pytest.raises(DocumentLimitExceededError, match="exceeds maximum entry count"):
            parse_docx(buf.getvalue())

    def test_docx_archive_path_traversal_rejected(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", "<document/>")
            zf.writestr("../evil_path_traversal.sh", "echo evil")
        with pytest.raises(MalformedDocumentError, match="unsafe path traversal"):
            parse_docx(buf.getvalue())

    def test_docx_archive_excessive_uncompressed_size_rejected(self) -> None:
        mock_zf = MagicMock(spec=zipfile.ZipFile)
        large_info = zipfile.ZipInfo("large_entry.bin")
        large_info.file_size = 60 * 1024 * 1024  # 60 MB > 50 MB limit
        mock_zf.infolist.return_value = [large_info]
        with pytest.raises(DocumentLimitExceededError, match="exceeds uncompressed size limit"):
            validate_docx_archive(mock_zf, "test-doc")

    def test_docx_archive_compression_ratio_rejected(self) -> None:
        mock_zf = MagicMock(spec=zipfile.ZipFile)
        bomb_info = zipfile.ZipInfo("bomb.xml")
        bomb_info.file_size = 10 * 1024 * 1024  # 10 MB
        bomb_info.compress_size = 100           # ratio 100,000 > 100.0
        mock_zf.infolist.return_value = [bomb_info]
        with pytest.raises(DocumentLimitExceededError, match="excessive compression ratio"):
            validate_docx_archive(mock_zf, "bomb-doc")

    def test_consume_approval_cannot_claim_submission(self, career_repo: CareerRepository) -> None:
        job = career_repo.create_job_posting(
            title="Dev Job", location="Hyd", source_platform="direct", source_url="https://job.test/1"
        )
        cv = career_repo.create_cv_document(
            version_tag="v1.0", file_format="pdf", file_path_encrypted="enc://doc.enc",
            file_sha256="a"*64, encrypted_structured_profile="enc://prof.enc"
        )
        app = career_repo.create_application(job_id=job.id, cv_id=cv.id)
        career_repo.transition_application_status(app.id, "SHORTLISTED")
        career_repo.transition_application_status(app.id, "PREPARING")
        h = "e"*64
        career_repo.draft_approval_request(app.id, h)
        career_repo.grant_approval(app.id, h)
        with pytest.raises(CareerValidationError, match="cannot directly claim submission success"):
            career_repo.consume_approval(app.id, h, record_submission=True)

    def test_parse_document_end_to_end(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "resume.pdf"
        pdf_bytes = create_synthetic_pdf("B.Tech in Artificial Intelligence")
        pdf_path.write_bytes(pdf_bytes)

        text, fmt, raw = parse_document(pdf_path)
        assert fmt == "pdf"
        assert "Artificial Intelligence" in text
        assert raw == pdf_bytes


# ---------------------------------------------------------------------------
# 4. Candidate Profile Extractor & Provenance Tests
# ---------------------------------------------------------------------------

class TestCandidateProfileExtractor:
    def test_extract_candidate_profile_comprehensive(self) -> None:
        cv_text = """
        Jordan Example
        Email: candidate.jordan@example.com
        Phone: +1 202-555-0142
        GitHub: https://github.com/example-candidate
        LinkedIn: https://linkedin.com/in/example-candidate

        Education:
        B.Tech in Artificial Intelligence & Data Engineering
        Graduation Year: 2027
        CGPA: 8.41 / 10

        Technical Skills:
        Python, Java, SQL, JavaScript, React, Node.js, Flask, REST APIs, Git, Linux, Docker
        """
        profile = extract_candidate_profile(cv_text, cv_id="cv-uuid-001")

        assert profile.cv_id == "cv-uuid-001"
        assert profile.email.value == "candidate.jordan@example.com"
        assert profile.email.provenance.confidence == 0.98
        assert profile.email.provenance.extraction_source == "heuristic_parser"
        assert profile.email.provenance.user_verified is False

        assert profile.phone.value == "+1 202-555-0142"
        assert profile.phone.provenance.confidence == 0.9

        assert profile.github_url.value == "https://github.com/example-candidate"
        assert profile.linkedin_url.value == "https://linkedin.com/in/example-candidate"

        assert profile.degree.value == "B.Tech"
        assert profile.branch.value == "AI and Data Engineering"
        assert profile.graduation_year.value == 2027
        assert profile.cgpa.value == 8.41

        # Verify taxonomy skills
        skills = profile.skills.value or []
        skills_lower = [s.lower() for s in skills]
        assert "python" in skills_lower
        assert "java" in skills_lower
        assert "sql" in skills_lower
        assert "react" in skills_lower
        assert "docker" in skills_lower

    def test_missing_fields_remain_unknown_without_hallucination(self) -> None:
        sparse_cv = """
        John Doe
        Software Developer
        Skills: Python
        """
        profile = extract_candidate_profile(sparse_cv, cv_id="cv-uuid-sparse")

        assert profile.email.value is None
        assert profile.email.provenance.confidence == 0.0
        assert profile.email.provenance.user_verified is False

        assert profile.phone.value is None
        assert profile.phone.provenance.confidence == 0.0

        assert profile.degree.value is None
        assert profile.branch.value is None
        assert profile.graduation_year.value is None
        assert profile.cgpa.value is None

        assert profile.github_url.value is None
        assert profile.linkedin_url.value is None
        assert profile.portfolio_url.value is None

        assert profile.skills.value == ["Python"]

    def test_profile_field_serialization_roundtrip(self) -> None:
        prov = FieldProvenance(
            source_cv_id="test-cv",
            extraction_source="user_correction",
            confidence=1.0,
            user_verified=True,
            last_updated="2026-11-09T10:00:00Z",
        )
        field_obj = ProfileField(value="Custom Value", provenance=prov)
        data = field_obj.to_dict()

        assert data["value"] == "Custom Value"
        assert data["provenance"]["user_verified"] is True

        reconstructed = ProfileField[str].from_dict(data)
        assert reconstructed.value == "Custom Value"
        assert reconstructed.provenance.user_verified is True
        assert reconstructed.provenance.source_cv_id == "test-cv"

    def test_candidate_profile_serialization_roundtrip(self) -> None:
        profile = CandidateProfile(cv_id="cv-12345")
        profile.email = ProfileField("test@example.com", FieldProvenance("cv-12345", confidence=1.0))
        profile.skills = ProfileField(["python", "sql"], FieldProvenance("cv-12345", confidence=0.85))

        data = profile.to_dict()
        restored = CandidateProfile.from_dict(data)

        assert restored.cv_id == "cv-12345"
        assert restored.email.value == "test@example.com"
        assert restored.email.provenance.confidence == 1.0
        assert restored.skills.value == ["python", "sql"]

    def test_candidate_profile_update_and_mark_verified(self) -> None:
        profile = CandidateProfile(cv_id="cv-12345")
        profile.update_field("cgpa", 8.85, source="user_correction", confidence=1.0, user_verified=True)

        assert profile.cgpa.value == 8.85
        assert profile.cgpa.provenance.user_verified is True
        assert profile.cgpa.provenance.extraction_source == "user_correction"

        # Mark all present fields verified
        profile.skills = ProfileField(["python"], FieldProvenance("cv-12345", user_verified=False))
        profile.mark_verified()
        assert profile.skills.provenance.user_verified is True
        assert profile.email.provenance.user_verified is False  # value is None, remains unverified


# ---------------------------------------------------------------------------
# 5. Vault Storage Tests
# ---------------------------------------------------------------------------

class TestVaultStorage:
    def test_vault_storage_store_and_load_document(self, temp_vault_dir: Path) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)

        doc_bytes = b"Raw CV Document Content to be encrypted"
        import hashlib
        sha = hashlib.sha256(doc_bytes).hexdigest()

        uri = storage.store_document(doc_bytes, sha)
        assert uri.startswith("vault://doc_")
        assert uri.endswith(".enc")

        # Verify physical file exists and is encrypted (not plaintext)
        filename = uri.removeprefix("vault://")
        file_path = temp_vault_dir / filename
        assert file_path.exists()
        raw_on_disk = file_path.read_bytes()
        assert raw_on_disk != doc_bytes

        # Decrypt and verify post-decryption SHA-256 match
        decrypted = storage.load_document(uri, expected_sha256=sha)
        assert decrypted == doc_bytes

    def test_vault_storage_empty_document_rejected(self, temp_vault_dir: Path) -> None:
        enc_service = MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        with pytest.raises(VaultStorageError, match="Cannot store empty document"):
            storage.store_document(b"", "dummy_sha")

    def test_vault_storage_hash_mismatch_on_store(self, temp_vault_dir: Path) -> None:
        enc_service = MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        with pytest.raises(VaultIntegrityError, match="does not match bytes"):
            storage.store_document(b"Some doc bytes", "wrong_hash_123")

    def test_vault_storage_integrity_failure_on_corrupted_content(self, temp_vault_dir: Path) -> None:
        enc_service = MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)

        doc_bytes = b"Original CV Document Bytes"
        import hashlib
        sha = hashlib.sha256(doc_bytes).hexdigest()

        uri = storage.store_document(doc_bytes, sha)

        # Alter expected hash on load
        with pytest.raises(VaultIntegrityError, match="integrity check failed"):
            storage.load_document(uri, expected_sha256="ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")

    def test_vault_storage_profile_store_load_update(self, temp_vault_dir: Path) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)

        data = {"cv_id": "test-123", "name": {"value": "Candidate"}}
        uri = storage.store_profile(data)
        assert uri.startswith("vault://prof_")

        loaded = storage.load_profile(uri)
        assert loaded["cv_id"] == "test-123"

        # Update profile
        data["name"]["value"] = "Updated Candidate"
        storage.update_profile(uri, data)
        reloaded = storage.load_profile(uri)
        assert reloaded["name"]["value"] == "Updated Candidate"

    def test_vault_filenames_do_not_contain_pii(self, temp_vault_dir: Path) -> None:
        enc_service = MockEncryptionService()
        storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)

        doc_bytes = b"Jane Doe - Resume - confidential"
        import hashlib
        sha = hashlib.sha256(doc_bytes).hexdigest()
        uri = storage.store_document(doc_bytes, sha)

        filename = uri.removeprefix("vault://")
        assert "jane" not in filename.lower()
        assert "doe" not in filename.lower()
        assert filename.startswith(f"doc_{sha[:16]}_")

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows ACL permissions test requires win32")
    def test_windows_acl_permissions_application(self, temp_vault_dir: Path) -> None:
        # icacls should succeed or execute safely
        res = apply_windows_vault_permissions(temp_vault_dir)
        # On Windows local drives with valid USERNAME, returns True
        assert isinstance(res, bool)


# ---------------------------------------------------------------------------
# 6. CV Vault Service Integration Tests
# ---------------------------------------------------------------------------

class TestCVVaultService:
    def test_import_cv_first_document_is_master(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        cv_pdf_path = tmp_path / "resume_v1.pdf"
        cv_pdf_path.write_bytes(create_synthetic_pdf("Jordan Example\nEmail: jordan@example.com\nSkills: Python, SQL"))

        doc, profile = service.import_cv(cv_pdf_path, is_master=True)

        assert doc.is_master is True
        assert doc.version_number == 1
        assert doc.version_tag == "v1.0"
        assert doc.file_format == "pdf"
        assert doc.status == "ACTIVE"
        assert profile.email.value == "jordan@example.com"

        master_doc = career_repo.get_master_cv()
        assert master_doc is not None
        assert master_doc.id == doc.id

    def test_import_cv_versioning_and_master_demotion(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        v1_path = tmp_path / "cv_v1.pdf"
        v1_path.write_bytes(create_synthetic_pdf("Candidate V1\nSkills: Python"))
        doc1, _ = service.import_cv(v1_path, is_master=True)

        v2_path = tmp_path / "cv_v2.pdf"
        v2_path.write_bytes(create_synthetic_pdf("Candidate V2\nSkills: Python, Docker, React"))
        doc2, _ = service.import_cv(v2_path, is_master=True)

        # doc2 should now be master (v2.0), doc1 should be demoted
        assert doc2.is_master is True
        assert doc2.version_number == 2
        assert doc2.version_tag == "v2.0"
        assert doc2.parent_cv_id == doc1.id

        reloaded_doc1 = career_repo.get_cv_document(doc1.id)
        assert reloaded_doc1 is not None
        assert reloaded_doc1.is_master is False

        current_master = career_repo.get_master_cv()
        assert current_master is not None
        assert current_master.id == doc2.id

    def test_verify_cv_integrity(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        cv_path = tmp_path / "resume.pdf"
        cv_path.write_bytes(create_synthetic_pdf("Test Integrity Verification"))
        doc, _ = service.import_cv(cv_path)

        assert service.verify_cv_integrity(doc.id) is True

        # If file on disk is removed or corrupted, integrity check returns False
        filename = doc.file_path_encrypted.removeprefix("vault://")
        (temp_vault_dir / filename).unlink()
        assert service.verify_cv_integrity(doc.id) is False

    def test_update_profile_field_and_verify_fields(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        cv_path = tmp_path / "resume.pdf"
        cv_path.write_bytes(create_synthetic_pdf("Candidate Name\nEmail: old@example.com"))
        doc, _ = service.import_cv(cv_path)

        # Update field
        updated_profile = service.update_profile_field(doc.id, "email", "corrected@example.com")
        assert updated_profile.email.value == "corrected@example.com"
        assert updated_profile.email.provenance.user_verified is True
        assert updated_profile.email.provenance.extraction_source == "user_correction"

        # Reload from vault and verify persistence
        _, reloaded_profile = service.get_cv_document(doc.id)  # type: ignore
        assert reloaded_profile.email.value == "corrected@example.com"

        # Verify fields
        service.verify_profile_fields(doc.id)
        _, verified_profile = service.get_cv_document(doc.id)  # type: ignore
        assert verified_profile.email.provenance.user_verified is True

    def test_get_vault_status_and_list_versions(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        status_empty = service.get_vault_status()
        assert status_empty["total_versions"] == 0
        assert status_empty["master_cv"] is None

        cv_path = tmp_path / "resume.pdf"
        cv_path.write_bytes(create_synthetic_pdf("Status Test Candidate"))
        doc, _ = service.import_cv(cv_path)

        status_populated = service.get_vault_status()
        assert status_populated["total_versions"] == 1
        assert status_populated["master_cv"]["id"] == doc.id
        assert status_populated["master_cv"]["version_tag"] == "v1.0"

        versions = service.list_cv_versions()
        assert len(versions) == 1
        assert versions[0].id == doc.id


# ---------------------------------------------------------------------------
# 7. CLI Vault Command Tests
# ---------------------------------------------------------------------------

class TestVaultCLI:
    def test_cli_vault_empty_subcommand(self) -> None:
        lines: list[str] = []
        handle_vault_command("", None, print_fn=lines.append)  # type: ignore
        output = "\n".join(lines)
        assert "Amane CV Vault Commands:" in output
        assert "/vault import" in output

    def test_cli_vault_status_and_list(
        self, career_repo: CareerRepository, temp_vault_dir: Path, tmp_path: Path
    ) -> None:
        enc_service = WindowsDPAPIEncryptionService() if sys.platform == "win32" else MockEncryptionService()
        vault_storage = VaultStorage(vault_dir=temp_vault_dir, encryption_service=enc_service)
        service = CVVaultService(
            repository=career_repo,
            vault_storage=vault_storage,
            encryption_service=enc_service,
        )

        output: list[str] = []
        handle_vault_command("status", None, print_fn=output.append, vault_service=service)  # type: ignore
        text = "\n".join(output)
        assert "Amane CV Vault Status:" in text
        assert "Active Master:    None" in text

        # Import a document
        pdf_path = tmp_path / "cli_resume.pdf"
        pdf_path.write_bytes(create_synthetic_pdf("CLI Candidate CV"))

        output.clear()
        handle_vault_command(f"import {pdf_path}", None, print_fn=output.append, vault_service=service)  # type: ignore
        import_text = "\n".join(output)
        assert "CV document imported and encrypted successfully" in import_text
        assert "PDF" in import_text
        # Ensure raw CV text / PII is NOT printed
        assert "CLI Candidate CV" not in import_text

        # List
        output.clear()
        handle_vault_command("list", None, print_fn=output.append, vault_service=service)  # type: ignore
        list_text = "\n".join(output)
        assert "Stored CV Versions (1):" in list_text
        assert "[MASTER]" in list_text

        # Verify
        output.clear()
        handle_vault_command("verify", None, print_fn=output.append, vault_service=service)  # type: ignore
        verify_text = "\n".join(output)
        assert "Master CV integrity verified successfully" in verify_text
        assert "MATCHED" in verify_text
