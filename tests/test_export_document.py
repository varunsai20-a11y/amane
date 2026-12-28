"""Tests for PDFExporter and DOCXExporter rendering, formatting, and unicode resilience."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pypdf
import pytest

from amane.export.docx import DOCXExporter
from amane.export.fonts import get_active_font_info
from amane.export.models import PDFUnicodeError
from amane.export.pdf import PDFExporter
from amane.tailoring.models import TailoredProfile


def _create_sample_profile() -> TailoredProfile:
    """Create a synthetic tailored candidate profile for unit tests."""
    return TailoredProfile(
        cv_id="cv-synth-001",
        name="Alex Morgan",
        email="alex.morgan@example.com",
        phone="+1-555-0147",
        summary="Senior Backend Engineer specializing in Python, distributed architectures, and scalable microservices.",
        skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "Redis", "Kafka"],
        work_experience=[
            {
                "title": "Senior Systems Engineer",
                "company": "Nexus Distributed Systems",
                "duration": "2022 - Present",
                "location": "Remote",
                "bullets": [
                    "Engineered high-throughput event processing pipelines handling 50k events/second.",
                    "Optimized PostgreSQL queries reducing p99 latency by 45%.",
                ],
            },
            {
                "title": "Software Engineer",
                "company": "CloudScale Solutions",
                "duration": "2020 - 2022",
                "location": "New York, NY",
                "bullets": [
                    "Built containerized REST microservices using FastAPI and Docker.",
                ],
            },
        ],
        internships=[
            {
                "role": "Backend Intern",
                "company": "DataStream Corp",
                "duration": "Summer 2019",
                "bullets": [
                    "Assisted with ETL pipeline maintenance and integration testing.",
                ],
            }
        ],
        projects=[
            {
                "name": "Distributed Job Queue",
                "technologies": ["Python", "Redis", "Docker"],
                "description": "Asynchronous task queue with priority scheduling and failure backoff.",
                "bullets": [
                    "Implemented worker nodes with heartbeat monitoring.",
                ],
            }
        ],
        education=[
            {
                "degree": "B.S.",
                "branch": "Computer Science",
                "institution": "State University of Technology",
                "graduation_year": 2020,
                "cgpa": 3.85,
            }
        ],
        certifications=["AWS Certified Solutions Architect - Associate", "Certified Kubernetes Application Developer"],
        achievements=["First Place, Annual Regional Hackathon 2021", "Dean's Honors List (All Semesters)"],
    )


class TestPDFExporter:
    """Tests for PDFExporter ATS formatting, content fidelity, and layout."""

    def test_pdf_export_full_profile(self, tmp_path: Path) -> None:
        """Verify full synthetic profile renders to PDF and extracts key text via pypdf."""
        profile = _create_sample_profile()
        exporter = PDFExporter()

        pdf_path = tmp_path / "test_resume.pdf"
        raw_bytes, sha256, sections = exporter.export(profile, pdf_path)

        assert pdf_path.exists()
        assert len(raw_bytes) > 1000
        assert len(sha256) == 64
        assert "summary" in sections
        assert "skills" in sections
        assert "work_experience" in sections
        assert "projects" in sections
        assert "education" in sections

        # Reopen with pypdf and extract text
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        assert len(reader.pages) >= 1
        full_text = " ".join(p.extract_text() for p in reader.pages)

        assert "Alex Morgan" in full_text
        assert "alex.morgan@example.com" in full_text
        assert "+1-555-0147" in full_text
        assert "Nexus Distributed Systems" in full_text
        assert "PostgreSQL" in full_text
        assert "State University of Technology" in full_text
        assert "AWS Certified Solutions Architect" in full_text
        assert "First Place, Annual Regional Hackathon" in full_text

    def test_pdf_export_missing_sections(self, tmp_path: Path) -> None:
        """Verify PDF exporter handles missing/empty sections gracefully."""
        sparse_profile = TailoredProfile(
            cv_id="cv-synth-002",
            name="Jordan Lee",
            email="jordan@example.com",
            phone="",
            summary=None,
            skills=["Python"],
            work_experience=[],
            projects=[],
            education=[],
        )
        exporter = PDFExporter()
        pdf_path = tmp_path / "sparse.pdf"
        raw_bytes, sha256, sections = exporter.export(sparse_profile, pdf_path)

        assert "skills" in sections
        assert "summary" not in sections
        assert "work_experience" not in sections

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        full_text = reader.pages[0].extract_text()
        assert "Jordan Lee" in full_text
        assert "Python" in full_text

    def test_pdf_unicode_and_special_characters(self, tmp_path: Path) -> None:
        """Verify PDF exporter handles typographic quotes, dashes, ampersands, and accented Latin without crash."""
        profile = TailoredProfile(
            cv_id="cv-synth-003",
            name="Renée O'Connor & Sons",
            email="renee@example.com",
            summary='Expert in C++ & "AI" systems – latency < 5ms & throughput > 10k.',
            skills=["C++17", "Python", "R&D", "Data & Algorithms"],
            work_experience=[
                {
                    "title": "Lead R&D Engineer",
                    "company": "Boulangerie & Café Tech",
                    "duration": "2020 – 2024",
                    "bullets": ["Engineered ‘smart’ caching; reduced downtime by ~99%."],
                }
            ],
        )
        exporter = PDFExporter()
        pdf_path = tmp_path / "unicode.pdf"
        raw_bytes, sha256, sections = exporter.export(profile, pdf_path)

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        text = reader.pages[0].extract_text()
        assert "Ren" in text
        assert "Café" in text or "Boulangerie" in text
        assert "latency" in text

    def test_pdf_rupee_currency_symbol_supported(self, tmp_path: Path) -> None:
        """Verify standalone monetary symbols like Indian Rupee (₹, U+20B9) render cleanly without requiring complex shaping."""
        font_info = get_active_font_info()
        if not font_info["supports_unicode"]:
            pytest.skip("Environment does not have TrueType Unicode font registered.")

        profile = TailoredProfile(
            cv_id="cv-synth-rupee-001",
            name="Vikram Sethi",
            email="vikram@example.com",
            summary="Fintech platform engineer managing budgets of ₹50,00,000+ with 99.99% ledger accuracy.",
            skills=["Python", "Ledger Accounting", "High-Throughput APIs"],
        )
        exporter = PDFExporter()
        pdf_path = tmp_path / "rupee_test.pdf"
        raw_bytes, sha256, sections = exporter.export(profile, pdf_path)

        assert pdf_path.exists()
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        extracted = reader.pages[0].extract_text()
        assert "₹50,00,000+" in extracted
        assert "Vikram Sethi" in extracted

    def test_pdf_mixed_japanese_english_and_indian_salary(self, tmp_path: Path) -> None:
        if not get_active_font_info()["details"].get("japanese_fallback"):
            pytest.skip("No compatible Japanese TrueType fallback available")
        profile = TailoredProfile(
            cv_id="cv-synth-multilingual",
            name="東京 太郎",
            summary="Data engineer — 給与は年間 ₹12,34,567。日本語の資料を作成。",
            skills=["Python", "データ分析"],
        )
        destination = tmp_path / "multilingual.pdf"
        PDFExporter().export(profile, destination)
        text = "".join(page.extract_text() for page in pypdf.PdfReader(destination).pages)
        for literal in ("東京", "太郎", "Data engineer", "給与は年間", "₹12,34,567", "日本語の資料を作成", "データ分析"):
            assert literal in text

    @pytest.mark.parametrize(
        ("script_name", "candidate_name", "sample_text"),
        [
            ("Devanagari", "आरव शर्मा (Aarav Sharma)", "प्रौद्योगिकी एवं वित्तीय प्रणाली विशेषज्ञ"),
            ("Bengali", "সৌরভ চক্রবর্তী (Sourav Chakraborty)", "সফ্টওয়্যার আর্কিটেক্ট"),
            ("Tamil", "சுந்தர் பிச்சை (Sundar Pichai)", "தொழில்நுட்ப மேலாளர்"),
            ("Telugu", "సత్య నాదెళ్ల (Satya Nadella)", "క్లౌడ్ కంప్యూటింగ్ ఆర్కిటెక్ట్"),
            ("Kannada", "ಬೆಂಗಳೂರು ತಂತ್ರಜ್ಞಾನ (Bengaluru Tech)", "ಕನ್ನಡ ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಸಾಫ್ಟ್‌ವೇರ್"),
            ("Mixed Latin and Indic", "Aarav Sharma", "Experienced engineer in भारत Tech Labs"),
        ],
    )
    def test_pdf_indic_complex_scripts_rejected_clearly(
        self, tmp_path: Path, script_name: str, candidate_name: str, sample_text: str
    ) -> None:
        """Verify that Indic complex scripts requiring OpenType GSUB/GPOS shaping are explicitly rejected with PDFUnicodeError."""
        profile = TailoredProfile(
            cv_id="cv-synth-complex-001",
            name=candidate_name,
            email="candidate@example.com",
            summary=sample_text,
            skills=["Python"],
        )
        exporter = PDFExporter()
        pdf_path = tmp_path / "should_reject.pdf"

        with pytest.raises(PDFUnicodeError) as exc_info:
            exporter.export(profile, pdf_path)

        err_msg = str(exc_info.value)
        assert "Complex script" in err_msg or "cannot be rendered" in err_msg
        assert "shaping" in err_msg or "PDF font" in err_msg
        assert not pdf_path.exists()

    def test_pdf_unsupported_script_fails_clearly(self, tmp_path: Path) -> None:
        """Verify that characters unsupported by the active font raise PDFUnicodeError rather than silently corrupting."""
        unsupported_profile = TailoredProfile(
            cv_id="cv-synth-unsupported-001",
            name="Candidate \U00013000 Hieroglyph",  # Egyptian Hieroglyph
            email="test@example.com",
            skills=["Python"],
        )
        exporter = PDFExporter()
        pdf_path = tmp_path / "should_fail.pdf"

        with pytest.raises(PDFUnicodeError) as exc_info:
            exporter.export(unsupported_profile, pdf_path)

        # Must report character and error diagnostics
        assert not pdf_path.exists()

    def test_pdf_multipage_generation(self, tmp_path: Path) -> None:
        """Verify PDF exporter generates multi-page document cleanly when content exceeds single page."""
        long_exp = [
            {
                "title": f"Senior Staff Engineer {i}",
                "company": f"Enterprise Systems Corp {i}",
                "duration": f"201{i} - 202{i}",
                "location": "San Francisco, CA",
                "bullets": [
                    f"Architected core infrastructure for distributed cluster {i} with 99.999% availability.",
                    f"Mentored engineering teams across {i * 3} product verticals.",
                    f"Published technical guidelines and automated CI/CD deployment pipelines for system {i}.",
                ],
            }
            for i in range(1, 9)
        ]
        profile = _create_sample_profile()
        profile.work_experience = long_exp

        exporter = PDFExporter()
        pdf_path = tmp_path / "multipage.pdf"
        raw_bytes, sha256, sections = exporter.export(profile, pdf_path)

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        assert len(reader.pages) >= 2


class TestDOCXExporter:
    """Tests for DOCXExporter ATS formatting, structure, and text extraction."""

    def test_docx_export_full_profile(self, tmp_path: Path) -> None:
        """Verify full synthetic profile renders to DOCX and reopens with python-docx."""
        profile = _create_sample_profile()
        exporter = DOCXExporter()

        docx_path = tmp_path / "test_resume.docx"
        raw_bytes, sha256, sections = exporter.export(profile, docx_path)

        assert docx_path.exists()
        assert len(raw_bytes) > 1000
        assert len(sha256) == 64
        assert "summary" in sections
        assert "skills" in sections
        assert "work_experience" in sections
        assert "projects" in sections
        assert "education" in sections

        # Reopen with python-docx
        doc = docx.Document(io.BytesIO(raw_bytes))
        all_text = "\n".join(p.text for p in doc.paragraphs)

        assert "Alex Morgan" in all_text
        assert "alex.morgan@example.com" in all_text
        assert "+1-555-0147" in all_text
        assert "PROFESSIONAL SUMMARY" in all_text
        assert "Nexus Distributed Systems" in all_text
        assert "Distributed Job Queue" in all_text
        assert "State University of Technology" in all_text
        assert "AWS Certified Solutions Architect" in all_text

    def test_docx_export_missing_sections(self, tmp_path: Path) -> None:
        """Verify DOCX exporter handles missing/empty sections gracefully."""
        sparse_profile = TailoredProfile(
            cv_id="cv-synth-004",
            name="Sam Taylor",
            email="sam@example.com",
            phone="",
            summary=None,
            skills=["Python", "FastAPI"],
            work_experience=[],
            projects=[],
            education=[],
        )
        exporter = DOCXExporter()
        docx_path = tmp_path / "sparse.docx"
        raw_bytes, sha256, sections = exporter.export(sparse_profile, docx_path)

        assert "skills" in sections
        assert "summary" not in sections

        doc = docx.Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "Sam Taylor" in text
        assert "TECHNICAL SKILLS" in text
        assert "PROFESSIONAL SUMMARY" not in text

    def test_docx_unicode_and_special_characters(self, tmp_path: Path) -> None:
        """Verify DOCX exporter handles special characters, unicode, and ampersands."""
        profile = TailoredProfile(
            cv_id="cv-synth-005",
            name="François Müller",
            email="francois@example.com",
            summary='Spécialiste en ingénierie logicielle & systèmes répartis “haute disponibilité”.',
            skills=["Python 3.11", "C++", "Architecture & Conception"],
            work_experience=[
                {
                    "title": "Ingénieur Logiciel Principal",
                    "company": "Société Générale & Co.",
                    "duration": "2021 – 2024",
                    "bullets": ["Développement de micro-services critiques; latence < 10ms."],
                }
            ],
        )
        exporter = DOCXExporter()
        docx_path = tmp_path / "unicode.docx"
        raw_bytes, sha256, sections = exporter.export(profile, docx_path)

        doc = docx.Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "François Müller" in text
        assert "Spécialiste en ingénierie" in text
        assert "Société Générale & Co." in text

    def test_docx_indic_scripts_supported(self, tmp_path: Path) -> None:
        """Verify DOCX exporter preserves Indic complex scripts (Devanagari, Bengali, Tamil, Telugu, Kannada) for Word/DirectWrite shaping."""
        profile = TailoredProfile(
            cv_id="cv-synth-indic-docx-001",
            name="आरव शर्मा (Aarav Sharma)",
            email="aarav@example.com",
            summary="Fintech engineer specializing in UPI (वित्तीय प्रणाली) with ₹50,000Cr scale.",
            skills=["Python", "ಕನ್ನಡ ತಂತ್ರಜ್ಞಾನ", "తెలుగు సాఫ్ట్‌వేర్", "தமிழ் மென்பொருள்"],
            work_experience=[
                {
                    "title": "वरिष्ठ सॉफ्टवेयर इंजीनियर",
                    "company": "ভারত টেক ল্যাবস (Bharat Tech Labs)",
                    "duration": "2021 - Present",
                    "bullets": ["Scaled high-concurrency microservices across India."],
                }
            ],
        )
        exporter = DOCXExporter()
        docx_path = tmp_path / "indic_cv.docx"
        raw_bytes, sha256, sections = exporter.export(profile, docx_path)

        assert docx_path.exists()
        doc = docx.Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "आरव शर्मा" in text
        assert "₹50,000Cr" in text
        assert "ಕನ್ನಡ" in text
        assert "తెలుగు" in text
        assert "தமிழ்" in text
        assert "ভারত" in text
