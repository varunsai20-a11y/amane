"""Automated post-export document validation for ATS readability and content integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import docx
import pypdf

from amane.export.models import ExportValidationResult
from amane.tailoring.models import TailoredProfile


class ExportValidator:
    """Validates generated PDF and DOCX documents for ATS parsability, content fidelity, and cryptographic integrity."""

    @staticmethod
    def validate_bytes(
        data: bytes,
        format_type: str,
        expected_profile: TailoredProfile,
        expected_sha256: str | None = None,
    ) -> ExportValidationResult:
        """Validate in-memory bytes by writing to a temporary buffer and running format validation."""
        import io

        actual_sha = hashlib.sha256(data).hexdigest()
        if expected_sha256 and actual_sha != expected_sha256:
            return ExportValidationResult(
                is_valid=False,
                format=format_type.upper(),
                file_sha256=actual_sha,
                error_message=f"Cryptographic hash mismatch (expected: {expected_sha256}, actual: {actual_sha}).",
            )

        fmt = format_type.strip().upper()
        if fmt == "PDF":
            try:
                reader = pypdf.PdfReader(io.BytesIO(data))
                if len(reader.pages) == 0:
                    return ExportValidationResult(
                        is_valid=False,
                        format="PDF",
                        file_sha256=actual_sha,
                        error_message="Generated PDF contains zero pages.",
                    )
                pages_text = [p.extract_text() or "" for p in reader.pages]
                full_text = " ".join(pages_text).strip()
                return ExportValidator._check_text_and_profile(
                    full_text=full_text,
                    expected_profile=expected_profile,
                    format_type="PDF",
                    file_sha=actual_sha,
                    count=len(reader.pages),
                )
            except Exception as exc:
                return ExportValidationResult(
                    is_valid=False,
                    format="PDF",
                    file_sha256=actual_sha,
                    error_message=f"PDF reading error: {exc}",
                )

        elif fmt == "DOCX":
            try:
                doc = docx.Document(io.BytesIO(data))
                full_text = " ".join(p.text for p in doc.paragraphs).strip()
                return ExportValidator._check_text_and_profile(
                    full_text=full_text,
                    expected_profile=expected_profile,
                    format_type="DOCX",
                    file_sha=actual_sha,
                    count=len(doc.paragraphs),
                )
            except Exception as exc:
                return ExportValidationResult(
                    is_valid=False,
                    format="DOCX",
                    file_sha256=actual_sha,
                    error_message=f"DOCX reading error: {exc}",
                )

        else:
            return ExportValidationResult(
                is_valid=False,
                format=fmt,
                file_sha256=actual_sha,
                error_message=f"Unsupported format '{fmt}'.",
            )

    @classmethod
    def validate_file(
        cls,
        file_path: Path | str,
        expected_profile: TailoredProfile,
        expected_sha256: str | None = None,
        format_type: str | None = None,
    ) -> ExportValidationResult:
        """Validate an exported document on disk."""
        path = Path(file_path)
        if not path.is_file():
            return ExportValidationResult(
                is_valid=False,
                format="UNKNOWN",
                file_sha256="",
                error_message=f"Export file not found: {path}",
            )

        data = path.read_bytes()
        if len(data) == 0:
            return ExportValidationResult(
                is_valid=False,
                format="UNKNOWN",
                file_sha256="",
                error_message="Export file is empty (0 bytes).",
            )

        fmt = (
            format_type.upper()
            if format_type
            else ("PDF" if path.suffix.lower() == ".pdf" else ("DOCX" if path.suffix.lower() == ".docx" else "UNKNOWN"))
        )
        return cls.validate_bytes(
            data=data,
            format_type=fmt,
            expected_profile=expected_profile,
            expected_sha256=expected_sha256,
        )

    @staticmethod
    def _check_text_and_profile(
        full_text: str,
        expected_profile: TailoredProfile,
        format_type: str,
        file_sha: str,
        count: int,
    ) -> ExportValidationResult:
        notes: list[str] = []
        sections_found: list[str] = []

        # 1. Detect empty or image-only output
        if len(full_text) < 25:
            return ExportValidationResult(
                is_valid=False,
                format=format_type,
                file_sha256=file_sha,
                extracted_text=full_text,
                error_message=f"Generated {format_type} output is empty or image-only (insufficient extractable text: {len(full_text)} chars).",
            )

        lower_text = full_text.lower()

        # 2. Check Candidate Name
        if expected_profile.name and expected_profile.name.strip():
            expected_name = expected_profile.name.strip().lower()
            if expected_name not in lower_text:
                return ExportValidationResult(
                    is_valid=False,
                    format=format_type,
                    file_sha256=file_sha,
                    extracted_text=full_text,
                    error_message=f"Candidate name '{expected_profile.name}' missing from extracted {format_type} text.",
                )
            notes.append("Candidate name verified.")

        # 3. Check Contact Info
        if expected_profile.email and expected_profile.email.strip():
            if expected_profile.email.strip().lower() in lower_text:
                notes.append("Email address verified.")

        # 4. Check Section Headings & Content
        if expected_profile.summary and expected_profile.summary.strip():
            if "summary" in lower_text or expected_profile.summary.strip()[:30].lower() in lower_text:
                sections_found.append("summary")

        if expected_profile.skills:
            clean_skills = [s.strip().lower() for s in expected_profile.skills if s and s.strip()]
            if clean_skills:
                sections_found.append("skills")
                # Ensure top skills are present
                matched_skills = [s for s in clean_skills if s in lower_text]
                if not matched_skills and len(clean_skills) > 0:
                    return ExportValidationResult(
                        is_valid=False,
                        format=format_type,
                        file_sha256=file_sha,
                        extracted_text=full_text,
                        error_message="Expected skills completely missing from extracted document text.",
                    )
                notes.append(f"Skills verified ({len(matched_skills)}/{len(clean_skills)} matched).")

        if expected_profile.work_experience:
            clean_exp = [w for w in expected_profile.work_experience if isinstance(w, dict) and w]
            if clean_exp:
                sections_found.append("work_experience")
                # Verify company or role is in text
                for exp in clean_exp:
                    company = (exp.get("company") or "").strip().lower()
                    title = (exp.get("title") or exp.get("role") or "").strip().lower()
                    if company and company in lower_text:
                        notes.append(f"Experience '{company}' verified.")
                    elif title and title in lower_text:
                        notes.append(f"Experience role '{title}' verified.")

        if expected_profile.internships:
            clean_intern = [i for i in expected_profile.internships if isinstance(i, dict) and i]
            if clean_intern:
                sections_found.append("internships")

        if expected_profile.projects:
            clean_proj = [p for p in expected_profile.projects if isinstance(p, dict) and p]
            if clean_proj:
                sections_found.append("projects")
                for proj in clean_proj:
                    p_name = (proj.get("name") or proj.get("title") or "").strip().lower()
                    if p_name and p_name in lower_text:
                        notes.append(f"Project '{p_name}' verified.")

        if expected_profile.education:
            clean_edu = [e for e in expected_profile.education if isinstance(e, dict) and e]
            if clean_edu:
                sections_found.append("education")

        if expected_profile.certifications:
            clean_certs = [c.strip().lower() for c in expected_profile.certifications if c and c.strip()]
            if clean_certs:
                sections_found.append("certifications")

        if expected_profile.achievements:
            clean_ach = [a.strip().lower() for a in expected_profile.achievements if a and a.strip()]
            if clean_ach:
                sections_found.append("achievements")

        return ExportValidationResult(
            is_valid=True,
            format=format_type,
            file_sha256=file_sha,
            extracted_text=full_text,
            sections_found=sections_found,
            page_or_item_count=count,
            validation_notes=notes,
        )
