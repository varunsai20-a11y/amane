"""Tests for /jobs tailor export and /jobs tailor exports CLI commands."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from amane.cli import handle_jobs_command
from amane.export.models import ExportArtifact
from amane.export.service import CVExportService
from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db
from amane.tailoring.models import ClaimProvenance, TailoredProfile


@pytest.fixture
def repo() -> CareerRepository:
    conn = connect_db(":memory:")
    return CareerRepository(conn, own_connection=True)


@pytest.fixture
def approved_tcv(repo: CareerRepository) -> tuple[str, str]:
    """Seed approved tailored CV with linked child document."""
    emp = repo.create_employer(name="Acme Tech", domain="acme.example.com")
    job = repo.create_job_posting(
        employer_id=emp.id,
        title="Full Stack Engineer",
        location="Remote",
        source_platform="direct",
        source_url="https://acme.example.com/job/1",
    )
    master_cv = repo.create_cv_document(
        version_tag="v1.0",
        file_format="pdf",
        file_path_encrypted="enc://vault/doc.enc",
        file_sha256="a" * 64,
        encrypted_structured_profile="enc://vault/prof.enc",
        is_master=True,
    )
    child_cv = repo.create_cv_document(
        version_tag="tailored-v1.0",
        file_format="pdf",
        file_path_encrypted="enc://vault/child.enc",
        file_sha256="b" * 64,
        encrypted_structured_profile="enc://vault/child_prof.enc",
        parent_cv_id=master_cv.id,
        is_master=False,
    )
    profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Morgan Freeman",
        email="morgan@example.com",
        skills=["Python", "FastAPI"],
    )
    claims = [
        ClaimProvenance(
            claim_id="clm-1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            verdict="SUPPORTED",
        )
    ]
    tcv = repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_cv.id,
        cv_document_id=child_cv.id,
        tailored_profile=profile,
        claims=claims,
    )
    approved = repo.approve_tailored_cv(tcv.id, user_confirmation=True)
    return approved.id, job.id


class TestJobsTailorExportCLI:
    """CLI interaction tests for export and exports subcommands."""

    def test_export_missing_args(self, repo: CareerRepository) -> None:
        """Invoking export without tcv_id prints usage."""
        printed: list[str] = []
        handle_jobs_command("tailor export", repo, print_fn=printed.append)
        output = "\n".join(printed)
        assert "Usage: /jobs tailor export <tcv_id>" in output

    def test_exports_missing_args(self, repo: CareerRepository) -> None:
        """Invoking exports without tcv_id prints usage."""
        printed: list[str] = []
        handle_jobs_command("tailor exports", repo, print_fn=printed.append)
        output = "\n".join(printed)
        assert "Usage: /jobs tailor exports <tcv_id>" in output

    def test_export_invalid_format(self, repo: CareerRepository, approved_tcv: tuple[str, str]) -> None:
        """Invoking export with unknown format displays error."""
        tcv_id, _ = approved_tcv
        printed: list[str] = []
        handle_jobs_command(f"tailor export {tcv_id} --format txt", repo, print_fn=printed.append)
        output = "\n".join(printed)
        assert "Invalid format 'TXT'" in output

    def test_export_pdf_via_cli(
        self, repo: CareerRepository, approved_tcv: tuple[str, str], tmp_path: Path
    ) -> None:
        """Successfully export PDF document via CLI."""
        tcv_id, _ = approved_tcv
        export_svc = CVExportService(repository=repo, export_dir=tmp_path)
        printed: list[str] = []

        handle_jobs_command(
            f"tailor export {tcv_id} --format pdf",
            repo,
            print_fn=printed.append,
            export_service=export_svc,
        )
        output = "\n".join(printed)
        assert "[Tailored CV Export Complete]" in output
        assert "[PDF]" in output
        assert "VALIDATED" in output
        assert "Attachment Record" in output

    def test_export_all_formats_via_cli(
        self, repo: CareerRepository, approved_tcv: tuple[str, str], tmp_path: Path
    ) -> None:
        """Successfully export both PDF and DOCX documents via CLI."""
        tcv_id, _ = approved_tcv
        export_svc = CVExportService(repository=repo, export_dir=tmp_path)
        printed: list[str] = []

        handle_jobs_command(
            f"tailor export {tcv_id} --format all",
            repo,
            print_fn=printed.append,
            export_service=export_svc,
        )
        output = "\n".join(printed)
        assert "[Tailored CV Export Complete - Both Formats]" in output
        assert "[PDF]" in output
        assert "[DOCX]" in output

    def test_list_exports_via_cli(
        self, repo: CareerRepository, approved_tcv: tuple[str, str], tmp_path: Path
    ) -> None:
        """Export documents and then list them with /jobs tailor exports."""
        tcv_id, _ = approved_tcv
        export_svc = CVExportService(repository=repo, export_dir=tmp_path)

        # Before export: list indicates empty
        printed_empty: list[str] = []
        handle_jobs_command(f"tailor exports {tcv_id}", repo, print_fn=printed_empty.append, export_service=export_svc)
        assert "No exported document artifacts recorded" in "\n".join(printed_empty)

        # Export both formats
        export_svc.export_both(tcv_id)

        # After export: list displays artifacts
        printed_list: list[str] = []
        handle_jobs_command(f"tailor exports {tcv_id}", repo, print_fn=printed_list.append, export_service=export_svc)
        list_output = "\n".join(printed_list)
        assert f"[Exported Document Artifacts for Tailored CV: {tcv_id}]" in list_output
        assert "[PDF]" in list_output
        assert "[DOCX]" in list_output
        assert "VALIDATED" in list_output
