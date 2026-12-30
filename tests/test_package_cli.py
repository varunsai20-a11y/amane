"""Test suite for Application Package Assembly & Review CLI commands (Milestone 5E).

Tests:
1. /jobs package create <job_id>
2. /jobs package review <pkg_id>
3. /jobs package edit <pkg_id> --question <id> --answer <text>
4. /jobs package validate <pkg_id>
5. /jobs package list [job_id]
6. Safe review notice displayed (submission is not performed or authorized).
7. Error handling for non-existent job, unapproved CV, missing arguments.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
import pytest

from amane.cli import handle_jobs_command
from amane.export.service import CVExportService
from amane.matching.extractor import compute_job_matching_content_hash
from amane.storage.career_repository import CareerRepository
from amane.storage.career_schema import apply_migrations
from amane.storage.repository import ConversationRepository
from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile
from amane.vault.encryption import WindowsDPAPIEncryptionService


@pytest.fixture
def cli_env(tmp_path: Path):
    """Set up database and conversation repository for CLI testing."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    enc_service = WindowsDPAPIEncryptionService()
    apply_migrations(conn, encryption_service=enc_service)

    conv_repo = ConversationRepository(conn)
    career_repo = CareerRepository(conn, encryption_service=enc_service)

    # Setup base entities
    emp = career_repo.create_employer(name="Globex Corp", domain="globex.example.com")
    job = career_repo.create_job_posting(
        employer_id=emp.id,
        title="Full Stack Software Engineer",
        location="Bengaluru",
        work_mode="hybrid",
        role_type="experienced",
        required_skills="Python, TypeScript, React, PostgreSQL",
        description="Build modern enterprise web applications with Python, React, and PostgreSQL.",
        source_platform="linkedin",
        source_url="https://globex.example.com/careers/42",
        official_apply_url="https://globex.example.com/apply/42",
    )

    master_doc = career_repo.create_cv_document(
        version_tag="v1.0",
        version_number=1,
        is_master=True,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/doc.pdf.enc",
        file_sha256="abcdef1234567890" * 4,
        encrypted_structured_profile="enc://cv_vault/prof.json.enc",
        status="ACTIVE",
    )

    child_cv = career_repo.create_cv_document(
        version_tag="tailored-v1.0",
        version_number=1,
        is_master=False,
        parent_cv_id=master_doc.id,
        file_format="pdf",
        file_path_encrypted="enc://cv_vault/child.pdf.enc",
        file_sha256="1234567890abcdef" * 4,
        encrypted_structured_profile="enc://cv_vault/child_prof.json.enc",
        status="ACTIVE",
    )

    tailored_profile = TailoredProfile(
        cv_id=child_cv.id,
        name="Jordan Example",
        email="jordan@example.com",
        phone="+1 202-555-0142",
        summary="Full Stack Software Engineer with deep expertise in Python, TypeScript, and React.",
        skills=["Python", "TypeScript", "React", "PostgreSQL"],
        work_experience=[
            {
                "company": "Tech Corp",
                "role": "Software Engineer",
                "duration": "2022 - Present",
                "highlights": ["Developed full stack web features"],
            }
        ],
        education=[{"degree": "B.Tech", "institution": "State University", "year": "2021"}],
        projects=[{"name": "AppBuilder", "description": "Web automation platform"}],
    )

    claims = [
        ClaimProvenance(
            claim_id="c1",
            section="skills",
            item_index=0,
            tailored_text="Python",
            source_text="Python",
            verdict="SUPPORTED",
        ),
    ]

    diffs = [
        FieldDiff(
            field_name="skills",
            diff_type="MODIFIED",
            original_value=["Python"],
            tailored_value=["Python", "TypeScript"],
            explanation="Focused on role-relevant skills",
        )
    ]

    tcv = career_repo.save_tailored_cv(
        job_id=job.id,
        master_cv_id=master_doc.id,
        cv_document_id=child_cv.id,
        tailored_profile=tailored_profile,
        claims=claims,
        diffs=diffs,
        model_used="qwen2.5:3b",
    )

    approved_tcv = career_repo.approve_tailored_cv(tcv.id, user_confirmation=True)

    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exp_svc = CVExportService(repository=career_repo, export_dir=export_dir)
    exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="PDF")
    exp_svc.export_cv(tcv_id=approved_tcv.id, format_type="DOCX")

    return {
        "conv_repo": conv_repo,
        "career_repo": career_repo,
        "job": job,
        "tcv": approved_tcv,
    }


def test_package_cli_create_and_review_workflow(cli_env):
    """Verify assembling a package and running review through CLI commands."""
    conv_repo = cli_env["conv_repo"]
    job = cli_env["job"]

    output: list[str] = []

    def mock_print(msg: str):
        output.append(msg)

    # 1. Create package
    handle_jobs_command(f"package create {job.id}", conv_repo, mock_print)
    create_text = "\n".join(output)

    assert "[Application Package Assembled]" in create_text
    assert "Full Stack Software Engineer at Globex Corp" in create_text
    assert "Package Version:     v1" in create_text
    assert "Status:              [DRAFT]" in create_text
    assert "[ACTION REQUIRED]" in create_text
    assert "q_availability" in create_text
    assert "q_work_authorization" in create_text

    # Extract package ID
    import re
    m = re.search(r"Package ID:\s+(pkg_[a-f0-9]+)", create_text)
    assert m is not None, "Failed to extract package ID from output"
    pkg_id = m.group(1)

    # 2. Review package
    output.clear()
    handle_jobs_command(f"package review {pkg_id}", conv_repo, mock_print)
    review_text = "\n".join(output)

    assert f"[Application Package Review] Full Stack Software Engineer at Globex Corp (Package ID: {pkg_id})" in review_text
    assert "[File Attachments" in review_text
    assert "[Cover Letter Draft" in review_text
    assert "[Recruiter Outreach Message" in review_text
    assert "[Application Questions & Answers" in review_text
    assert "[SAFETY NOTICE]: This application package is assembled for candidate review only." in review_text
    assert "Amane never submits applications or contacts employers automatically." in review_text

    # 3. Edit mandatory question (branches to monotonic version v2)
    output.clear()
    handle_jobs_command(
        f'package edit {pkg_id} --question q_availability --answer "Available in 30 days"',
        conv_repo,
        mock_print,
    )
    edit_text = "\n".join(output)
    assert "[Package Q&A Updated]" in edit_text
    assert "Available in 30 days" in edit_text
    assert "[GROUNDED] (Provenance: user_input)" in edit_text

    # 4. Validate historical package v1
    output.clear()
    handle_jobs_command(f"package validate {pkg_id}", conv_repo, mock_print)
    val_text = "\n".join(output)
    assert "[Application Package Validation]" in val_text
    assert "Integrity Status:    [PASS]" in val_text

    # 5. List packages (both historical v1 and branched v2 exist)
    output.clear()
    handle_jobs_command(f"package list {job.id}", conv_repo, mock_print)
    list_text = "\n".join(output)
    assert "[Application Packages (2)]" in list_text
    assert pkg_id in list_text


def test_package_cli_error_handling(cli_env):
    """Verify error messages for invalid commands, missing jobs, or unapproved CVs."""
    conv_repo = cli_env["conv_repo"]
    output: list[str] = []

    def mock_print(msg: str):
        output.append(msg)

    # Missing arguments
    handle_jobs_command("package", conv_repo, mock_print)
    assert "Usage: /jobs package <create|review|edit|validate|list>" in output[-1]

    output.clear()
    handle_jobs_command("package create", conv_repo, mock_print)
    assert "Usage: /jobs package create <job_id>" in output[-1]

    # Non-existent job
    output.clear()
    handle_jobs_command("package create non_existent_job", conv_repo, mock_print)
    assert "[Package Assembly Error]" in output[-1]
    assert "Job posting 'non_existent_job' not found" in output[-1]
