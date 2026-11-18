"""Integration tests for CVExportService security, approval prerequisites, atomicity rollback, and encrypted attachment persistence."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import pytest

from amane.export.models import (
    ExportFileExistsError,
    ExportIntegrityError,
    PathTraversalError,
)
from amane.export.service import CVExportService, is_reparse_point_or_symlink, write_exclusive_file
from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile


@pytest.fixture
def repo() -> CareerRepository:
    """Fixture providing a CareerRepository backed by an in-memory database."""
    conn = connect_db(":memory:")
    return CareerRepository(conn, own_connection=True)


@pytest.fixture
def seed_environment(repo: CareerRepository) -> tuple[str, str, str, str]:
    """Helper to seed verified job, active master CV, linked child CV document, and approved tailored CV."""
    emp = repo.create_employer(name="Skynet Cybernetics", domain="skynet.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="AI Distributed Architect",
        location="Tokyo, Japan",
        work_mode="hybrid",
        role_type="experienced",
        required_skills="Python, Distributed Systems, PyTorch",
        preferred_skills="Docker, Kubernetes",
        description="Design scalable neural distributed processing nodes using Python.",
        source_platform="direct",
        source_url="https://skynet.example.com/jobs/node-01",
    )
    master_cv = repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://vault/master.pdf.enc",
        file_sha256="1" * 64,
        encrypted_structured_profile="enc://vault/master_profile.json.enc",
        status="ACTIVE",
    )
    # Linked child CV document representing the tailored CV in vault
    child_cv = repo.create_cv_document(
        version_tag="tailored-v1.0-node01",
        version_number=1,
        is_master=False,
        file_format="pdf",
        file_path_encrypted="enc://vault/child.pdf.enc",
        file_sha256="2" * 64,
        encrypted_structured_profile="enc://vault/child_profile.json.enc",
        parent_cv_id=master_cv.id,
        status="ACTIVE",
    )

    profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Candidate Marcus Wright",
        email="marcus@example.com",
        phone="+81-3-1234-5678",
        summary="Distributed Architect with 8+ years expertise in Python and high-concurrency neural processing.",
        skills=["Python", "Distributed Systems", "PyTorch", "Docker"],
        work_experience=[
            {
                "title": "Principal Systems Engineer",
                "company": "Cyberdyne Core",
                "duration": "2021 - Present",
                "bullets": ["Architected distributed model synchronization across 64 clusters."],
            }
        ],
        projects=[
            {
                "name": "Neural Mesh",
                "technologies": ["Python", "PyTorch"],
                "bullets": ["Engineered low-latency RPC protocol for distributed neural weights."],
            }
        ],
        education=[
            {
                "degree": "M.S.",
                "branch": "Computer Science",
                "institution": "Tokyo Institute of Technology",
                "graduation_year": 2020,
            }
        ],
    )

    claims = [
        ClaimProvenance(
            claim_id="c-001",
            section="skills",
            item_index=0,
            tailored_text="Python",
            verdict="SUPPORTED",
            rationale="Grounded in master CV.",
        )
    ]

    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_cv.id,
        cv_document_id=child_cv.id,
        tailored_profile=profile,
        claims=claims,
    )

    # Approve draft
    approved_tcv = repo.approve_tailored_cv(tcv.id, user_confirmation=True)
    return job.id, master_cv.id, child_cv.id, approved_tcv.id


class TestCVExportService:
    """Integration tests for CVExportService."""

    def test_export_pdf_success_and_encrypted_persistence(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Verify successful PDF export, validation, and encrypted storage in application_attachments."""
        job_id, master_cv_id, child_cv_id, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        artifact = service.export_cv(tcv_id, format_type="PDF")

        assert artifact.attachment_id is not None
        assert artifact.format == "PDF"
        assert artifact.storage_path.exists()
        assert artifact.file_size_bytes > 1000
        assert artifact.validation_status == "VALIDATED"
        assert len(artifact.file_sha256) == 64

        # Verify exact SHA-256 matches disk bytes
        disk_bytes = artifact.storage_path.read_bytes()
        assert hashlib.sha256(disk_bytes).hexdigest() == artifact.file_sha256

        # Inspect raw SQLite table: plaintext path MUST NOT exist in database!
        raw_row = repo._conn.execute(
            "SELECT * FROM application_attachments WHERE id = ?;", (artifact.attachment_id,)
        ).fetchone()
        assert raw_row is not None
        assert isinstance(raw_row["storage_path_encrypted"], bytes)
        assert str(artifact.storage_path).encode("utf-8") not in raw_row["storage_path_encrypted"]
        assert raw_row["tailored_cv_id"] == tcv_id

        # Repository attachment list returns decrypted path
        att_list = repo.list_attachments_for_tailored_cv(tcv_id)
        assert len(att_list) == 1
        assert att_list[0].storage_path == str(artifact.storage_path)

    def test_export_docx_success(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Verify successful DOCX export and validation."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        artifact = service.export_cv(tcv_id, format_type="DOCX")

        assert artifact.format == "DOCX"
        assert artifact.storage_path.exists()
        assert artifact.storage_path.suffix == ".docx"
        assert artifact.file_size_bytes > 1000

    def test_export_both_success(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Verify export_both generates both PDF and DOCX artifacts."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        pdf_art, docx_art = service.export_both(tcv_id)

        assert pdf_art.format == "PDF"
        assert docx_art.format == "DOCX"
        assert pdf_art.storage_path.exists()
        assert docx_art.storage_path.exists()

        exports = service.list_exports(tcv_id)
        assert len(exports) == 2

    def test_reject_unapproved_tailored_cv(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must refuse if tailored CV is in DRAFT or PENDING_REVIEW state."""
        job_id, master_cv_id, child_cv_id, _ = seed_environment
        # Create fresh draft without approving
        profile = TailoredProfile(cv_id=child_cv_id, name="Test User", skills=["Python"])
        draft = repo.save_tailored_cv(
            job_id=job_id, master_cv_id=master_cv_id, cv_document_id=child_cv_id, tailored_profile=profile, claims=[]
        )
        service = CVExportService(repository=repo, export_dir=tmp_path)

        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(draft.id, format_type="PDF")

        assert "Cannot export unapproved tailored CV" in str(exc_info.value)

    def test_reject_stale_tailored_cv(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must refuse if tailored CV is marked as stale."""
        _, _, _, tcv_id = seed_environment
        repo._conn.execute(
            "UPDATE tailored_cv_metadata SET is_stale = 1, staleness_reason = 'Manual stale flag.' WHERE id = ?;",
            (tcv_id,),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "Cannot export stale tailored CV" in str(exc_info.value)

    def test_reject_missing_child_cv_document(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must refuse if cv_document_id is None."""
        _, _, _, tcv_id = seed_environment
        repo._conn.execute(
            "UPDATE tailored_cv_metadata SET cv_document_id = NULL WHERE id = ?;",
            (tcv_id,),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "cv_document_id is None" in str(exc_info.value)

    def test_reject_child_cv_parent_mismatch(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must refuse if child CV document parent_cv_id does not match master CV ID."""
        _, _, child_cv_id, tcv_id = seed_environment
        other_master = repo.create_cv_document(
            version_tag="v2.0",
            version_number=2,
            is_master=False,
            file_format="pdf",
            file_path_encrypted="enc://vault/other.pdf.enc",
            file_sha256="3" * 64,
            encrypted_structured_profile="enc://vault/other.json.enc",
            status="ACTIVE",
        )
        repo._conn.execute(
            "UPDATE cv_documents SET parent_cv_id = ? WHERE id = ?;",
            (other_master.id, child_cv_id),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "child CV document parent mismatch" in str(exc_info.value)

    def test_reject_child_cv_marked_as_master(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must refuse if child CV document is marked as is_master=1."""
        _, _, child_cv_id, tcv_id = seed_environment
        repo._conn.execute(
            "UPDATE cv_documents SET is_master = 1 WHERE id = ?;",
            (child_cv_id,),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "marked as a master CV" in str(exc_info.value)

    def test_reject_job_hash_mutation(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must detect mutated job description, reject export, and invalidate draft."""
        job_id, _, _, tcv_id = seed_environment
        repo._conn.execute(
            "UPDATE job_postings SET description = 'Mutated job description.' WHERE id = ?;",
            (job_id,),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "target job posting content has changed" in str(exc_info.value)
        reloaded = repo.get_tailored_cv(tcv_id, decrypt=False)
        assert reloaded.is_stale is True

    def test_reject_master_cv_hash_mutation(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Export must detect mutated master CV content hash, reject export, and invalidate draft."""
        _, master_cv_id, _, tcv_id = seed_environment
        repo._conn.execute(
            "UPDATE cv_documents SET file_sha256 = ? WHERE id = ?;",
            ("9" * 64, master_cv_id),
        )
        repo._conn.commit()

        service = CVExportService(repository=repo, export_dir=tmp_path)
        with pytest.raises(ExportIntegrityError) as exc_info:
            service.export_cv(tcv_id)

        assert "master CV content hash differs" in str(exc_info.value)
        reloaded = repo.get_tailored_cv(tcv_id, decrypt=False)
        assert reloaded.is_stale is True

    def test_path_traversal_prevention(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Attempting to export with path traversal filename must raise PathTraversalError."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        with pytest.raises(PathTraversalError):
            service.export_cv(tcv_id, filename="../../etc/passwd.pdf")

        with pytest.raises(PathTraversalError):
            service.export_cv(tcv_id, filename="sub/dir/test.pdf")

        with pytest.raises(PathTraversalError):
            service.export_cv(tcv_id, filename="..\\windows\\system32.pdf")

    def test_reserved_windows_device_names_rejected(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Filenames matching Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9) must be rejected."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        reserved_samples = ["CON", "CON.pdf", "prn.docx", "AUX.pdf", "Nul.pdf", "com1.pdf", "LPT9.docx"]
        for bad_name in reserved_samples:
            with pytest.raises(PathTraversalError) as exc_info:
                service.export_cv(tcv_id, filename=bad_name)
            assert "Reserved Windows device name rejected" in str(exc_info.value)

    def test_symlink_destination_rejected(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path, monkeypatch
    ) -> None:
        """Destination pointing to a symbolic link must be rejected."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "link_target.pdf")

        with pytest.raises(PathTraversalError) as exc_info:
            service.export_cv(tcv_id, filename="link_target.pdf")
        assert "symbolic link" in str(exc_info.value) or "reparse point" in str(exc_info.value)

    def test_windows_directory_junction_rejected(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Directory junctions created via mklink /J on Windows must be detected as reparse points and rejected."""
        if os.name != "nt":
            pytest.skip("Windows-specific directory junction test.")

        _, _, _, tcv_id = seed_environment
        real_outside_dir = tmp_path / "real_outside"
        real_outside_dir.mkdir()
        junction_dir = tmp_path / "junction_export_dir"

        # Create NTFS directory junction
        cmd = f'cmd /c mklink /J "{junction_dir}" "{real_outside_dir}"'
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if res.returncode != 0:
            pytest.skip(f"mklink /J not permitted in current filesystem: {res.stderr}")

        try:
            assert is_reparse_point_or_symlink(junction_dir) is True

            # Attempting to use junction directory as export target must fail
            with pytest.raises(PathTraversalError) as exc_info:
                CVExportService(repository=repo, export_dir=junction_dir)
            assert "reparse point" in str(exc_info.value) or "symbolic link" in str(exc_info.value)

            # Attempting to use junction directory as custom_dir must fail
            service = CVExportService(repository=repo, export_dir=tmp_path)
            with pytest.raises(PathTraversalError) as exc_info:
                service.export_cv(tcv_id, custom_dir=junction_dir)
            assert "reparse point" in str(exc_info.value) or "symbolic link" in str(exc_info.value)
        finally:
            subprocess.run(f'cmd /c rmdir "{junction_dir}"', shell=True, capture_output=True)

    def test_reparse_point_attribute_detection(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path, monkeypatch
    ) -> None:
        """Files or directories with FILE_ATTRIBUTE_REPARSE_POINT (0x400) must be detected and rejected."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        # Mock os.lstat to simulate a reparse point attribute on the target file
        orig_lstat = os.lstat

        class FakeStat:
            st_file_attributes = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT

        def mock_lstat(path, *args, **kwargs):
            if "reparse_file" in str(path):
                return FakeStat()
            return orig_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", mock_lstat)

        with pytest.raises(PathTraversalError) as exc_info:
            service.export_cv(tcv_id, filename="reparse_file.pdf")
        assert "reparse point" in str(exc_info.value) or "symbolic link" in str(exc_info.value)

    def test_exclusive_creation_prevents_preplanted_file_overwriting(self, tmp_path: Path) -> None:
        """write_exclusive_file must raise FileExistsError and never overwrite a pre-existing or planted file."""
        target = tmp_path / "planted.pdf"
        initial_bytes = b"PRE_PLANTED_ATTACKER_CONTENT"
        target.write_bytes(initial_bytes)

        with pytest.raises(FileExistsError):
            write_exclusive_file(target, b"NEW_BYTES")

        # Crucial: content must not be overwritten!
        assert target.read_bytes() == initial_bytes

    def test_toctou_junction_at_destination_fails_safely(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """If a junction appears at destination path during replacement, Windows NTFS / Amane must refuse overwrite."""
        if os.name != "nt":
            pytest.skip("Windows-specific junction test.")

        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        outside_dir = tmp_path / "outside_victim"
        outside_dir.mkdir()
        victim_file = outside_dir / "victim.txt"
        victim_file.write_text("SENSITIVE FILE THAT MUST NOT BE CORRUPTED")

        junction_dest = tmp_path / "junction_cv.pdf"
        cmd = f'cmd /c mklink /J "{junction_dest}" "{outside_dir}"'
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if res.returncode != 0:
            pytest.skip(f"mklink /J not permitted: {res.stderr}")

        try:
            # Exporting to a filename that resolves to a junction directory must fail
            with pytest.raises(PathTraversalError) as exc_info:
                service.export_cv(tcv_id, filename="junction_cv.pdf", overwrite=True)
            assert "reparse point" in str(exc_info.value) or "symbolic link" in str(exc_info.value)

            # Victim file inside the junction target must remain untouched!
            assert victim_file.read_text() == "SENSITIVE FILE THAT MUST NOT BE CORRUPTED"
        finally:
            subprocess.run(f'cmd /c rmdir "{junction_dest}"', shell=True, capture_output=True)

    def test_existing_file_collision_and_overwrite(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Colliding export file without overwrite flag must raise ExportFileExistsError; with overwrite must replace."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        filename = "test_custom_resume.pdf"
        # First export succeeds
        art1 = service.export_cv(tcv_id, filename=filename, overwrite=False)
        assert art1.storage_path.exists()

        # Second export without overwrite flag fails
        with pytest.raises(ExportFileExistsError):
            service.export_cv(tcv_id, filename=filename, overwrite=False)

        # Third export with overwrite=True succeeds
        art2 = service.export_cv(tcv_id, filename=filename, overwrite=True)
        assert art2.storage_path.exists()

    def test_overwrite_rollback_on_database_failure(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path, monkeypatch
    ) -> None:
        """When overwriting an existing file, if SQLite insertion fails, the prior file must be restored from backup."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        filename = "existing_cv.pdf"
        dest_path = tmp_path / filename
        initial_content = b"%PDF-1.4 INITIAL USER CONTENT THAT MUST BE PRESERVED"
        dest_path.write_bytes(initial_content)

        # Force repository.create_attachment to fail with a database error
        def failing_create_attachment(*args, **kwargs):
            raise sqlite3.OperationalError("Simulated database disk I/O failure during attachment record insertion.")

        monkeypatch.setattr(repo, "create_attachment", failing_create_attachment)

        with pytest.raises(sqlite3.OperationalError):
            service.export_cv(tcv_id, filename=filename, overwrite=True)

        # Crucial: The prior user file MUST be restored intact!
        assert dest_path.exists()
        assert dest_path.read_bytes() == initial_content

        # All temporary files and backup files must be cleaned up
        leftover_hidden = list(tmp_path.glob(".*"))
        assert leftover_hidden == []

    def test_fresh_export_cleanup_on_database_failure(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path, monkeypatch
    ) -> None:
        """On a fresh export, if SQLite insertion fails, the newly created artifact must be unlinked without leaving orphans."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        filename = "fresh_cv_to_fail.pdf"
        dest_path = tmp_path / filename
        assert not dest_path.exists()

        def failing_create_attachment(*args, **kwargs):
            raise sqlite3.IntegrityError("Simulated unique constraint violation.")

        monkeypatch.setattr(repo, "create_attachment", failing_create_attachment)

        with pytest.raises(sqlite3.IntegrityError):
            service.export_cv(tcv_id, filename=filename)

        # The new file must NOT remain on disk as an orphaned file
        assert not dest_path.exists()

        # No temporary files left behind
        leftover_hidden = list(tmp_path.glob(".*"))
        assert leftover_hidden == []

    def test_export_preserves_application_lifecycle_invariances(
        self, repo: CareerRepository, seed_environment: tuple[str, str, str, str], tmp_path: Path
    ) -> None:
        """Exporting must never change application status to APPLIED, seal package, or authorize submission."""
        _, _, _, tcv_id = seed_environment
        service = CVExportService(repository=repo, export_dir=tmp_path)

        art = service.export_cv(tcv_id)
        app = repo.get_application(art.application_id)

        # Invariant: status must remain SAVED, submission_status NOT_ATTEMPTED
        assert app.status in ("SAVED", "PREPARING", "AWAITING_APPROVAL")
        assert app.status != "APPLIED"
        assert app.submission_status == "NOT_ATTEMPTED"
        assert app.approval_status != "APPROVED"
