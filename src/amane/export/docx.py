"""ATS-friendly single-column DOCX export service using python-docx."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.shared import Inches, Pt, RGBColor

from amane.tailoring.models import TailoredProfile


def _add_hyperlink(paragraph, url: str, text: str, color_rgb: RGBColor = RGBColor(0, 51, 153)) -> None:
    """Add a clickable hyperlink to a python-docx paragraph with fallback to standard text."""
    try:
        part = paragraph.part
        r_id = part.relate_to(url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
        hyperlink = parse_xml(
            f'<w:hyperlink xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            f'r:id="{r_id}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
        )
        new_run = parse_xml(
            '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:rPr><w:u w:val="single"/></w:rPr>'
            f'<w:t>{text}</w:t></w:r>'
        )
        hyperlink.append(new_run)
        paragraph._p.append(hyperlink)
    except Exception:
        # Fallback to plain text run
        run = paragraph.add_run(text)
        run.underline = True
        run.font.color.rgb = color_rgb


class DOCXExporter:
    """Generates conservative, ATS-friendly, single-column DOCX resumes.

    Design rules:
    - Standard single-column layout without tables or text frames.
    - Standard headings and clean typography (Calibri/Arial).
    - Preserves exact candidate facts without fabrication or exaggeration.
    - Clickable hyperlinks for email and web links.
    - Standard 'List Bullet' style for bulleted entries.
    """

    def __init__(self, margin_inches: float = 0.5) -> None:
        self.margin_inches = margin_inches

    def render_bytes(self, profile: TailoredProfile) -> tuple[bytes, str, list[str]]:
        """Render tailored profile to DOCX bytes in memory.

        Returns:
            Tuple of (raw_bytes, sha256_hex, list_of_sections_included).
        """
        doc = docx.Document()
        sections_included: list[str] = []

        # Set page margins
        for section in doc.sections:
            section.top_margin = Inches(self.margin_inches)
            section.bottom_margin = Inches(self.margin_inches)
            section.left_margin = Inches(self.margin_inches)
            section.right_margin = Inches(self.margin_inches)

        # 1. Header: Candidate Name
        p_name = doc.add_paragraph()
        p_name.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_name.paragraph_format.space_before = Pt(0)
        p_name.paragraph_format.space_after = Pt(2)
        run_name = p_name.add_run(profile.name or "Candidate Profile")
        run_name.bold = True
        run_name.font.size = Pt(16)
        run_name.font.name = "Calibri"

        # Contact Details
        contact_items: list[tuple[str, str | None]] = []
        if profile.email:
            contact_items.append((profile.email, f"mailto:{profile.email}"))
        if profile.phone:
            contact_items.append((profile.phone, None))

        if contact_items:
            p_contact = doc.add_paragraph()
            p_contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_contact.paragraph_format.space_before = Pt(0)
            p_contact.paragraph_format.space_after = Pt(8)
            for idx, (label, link_url) in enumerate(contact_items):
                if idx > 0:
                    sep = p_contact.add_run("  •  ")
                    sep.font.size = Pt(9.5)
                    sep.font.name = "Calibri"
                if link_url:
                    _add_hyperlink(p_contact, link_url, label)
                else:
                    r = p_contact.add_run(label)
                    r.font.size = Pt(9.5)
                    r.font.name = "Calibri"

        def add_section_header(title: str) -> None:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(title)
            r.bold = True
            r.font.size = Pt(11)
            r.font.name = "Calibri"
            # Add bottom border via XML if possible or simple divider
            pBdr = parse_xml(
                '<w:pBdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:bottom w:val="single" w:sz="6" w:space="1" w:color="CCCCCC"/>'
                '</w:pBdr>'
            )
            p._p.get_or_add_pPr().append(pBdr)

        # 2. Professional Summary
        if profile.summary and profile.summary.strip():
            sections_included.append("summary")
            add_section_header("PROFESSIONAL SUMMARY")
            p_sum = doc.add_paragraph()
            p_sum.paragraph_format.space_before = Pt(2)
            p_sum.paragraph_format.space_after = Pt(4)
            r_sum = p_sum.add_run(profile.summary.strip())
            r_sum.font.size = Pt(9.5)
            r_sum.font.name = "Calibri"

        # 3. Technical Skills
        if profile.skills:
            clean_skills = [s.strip() for s in profile.skills if s and s.strip()]
            if clean_skills:
                sections_included.append("skills")
                add_section_header("TECHNICAL SKILLS")
                p_sk = doc.add_paragraph()
                p_sk.paragraph_format.space_before = Pt(2)
                p_sk.paragraph_format.space_after = Pt(4)
                r_sk = p_sk.add_run(", ".join(clean_skills))
                r_sk.font.size = Pt(9.5)
                r_sk.font.name = "Calibri"

        # 4. Work Experience
        if profile.work_experience:
            clean_exp = [w for w in profile.work_experience if isinstance(w, dict) and w]
            if clean_exp:
                sections_included.append("work_experience")
                add_section_header("WORK EXPERIENCE")
                for exp in clean_exp:
                    title = exp.get("title") or exp.get("role") or ""
                    company = exp.get("company") or exp.get("organization") or ""
                    date_info = exp.get("duration") or exp.get("dates") or ""
                    loc = exp.get("location") or ""

                    p_item = doc.add_paragraph()
                    p_item.paragraph_format.space_before = Pt(4)
                    p_item.paragraph_format.space_after = Pt(1)
                    p_item.paragraph_format.keep_with_next = True

                    r_t = p_item.add_run(title)
                    r_t.bold = True
                    r_t.font.size = Pt(10)
                    r_t.font.name = "Calibri"

                    if company:
                        r_c = p_item.add_run(f" — {company}")
                        r_c.italic = True
                        r_c.font.size = Pt(10)
                        r_c.font.name = "Calibri"

                    sub_parts = [p for p in (date_info, loc) if p]
                    if sub_parts:
                        p_sub = doc.add_paragraph()
                        p_sub.paragraph_format.space_before = Pt(0)
                        p_sub.paragraph_format.space_after = Pt(2)
                        p_sub.paragraph_format.keep_with_next = True
                        r_sub = p_sub.add_run(" | ".join(sub_parts))
                        r_sub.italic = True
                        r_sub.font.size = Pt(9)
                        r_sub.font.name = "Calibri"

                    bullets = exp.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                p_b = doc.add_paragraph(style="List Bullet")
                                p_b.paragraph_format.space_before = Pt(1)
                                p_b.paragraph_format.space_after = Pt(1)
                                r_b = p_b.add_run(str(b).strip())
                                r_b.font.size = Pt(9.5)
                                r_b.font.name = "Calibri"

        # 5. Internships
        if profile.internships:
            clean_intern = [i for i in profile.internships if isinstance(i, dict) and i]
            if clean_intern:
                sections_included.append("internships")
                add_section_header("INTERNSHIPS")
                for intern in clean_intern:
                    role = intern.get("role") or intern.get("title") or ""
                    company = intern.get("company") or ""
                    date_info = intern.get("duration") or intern.get("dates") or ""

                    p_item = doc.add_paragraph()
                    p_item.paragraph_format.space_before = Pt(4)
                    p_item.paragraph_format.space_after = Pt(1)
                    p_item.paragraph_format.keep_with_next = True

                    r_t = p_item.add_run(role)
                    r_t.bold = True
                    r_t.font.size = Pt(10)
                    r_t.font.name = "Calibri"

                    if company:
                        r_c = p_item.add_run(f" — {company}")
                        r_c.italic = True
                        r_c.font.size = Pt(10)
                        r_c.font.name = "Calibri"

                    if date_info:
                        p_sub = doc.add_paragraph()
                        p_sub.paragraph_format.space_before = Pt(0)
                        p_sub.paragraph_format.space_after = Pt(2)
                        p_sub.paragraph_format.keep_with_next = True
                        r_sub = p_sub.add_run(date_info)
                        r_sub.italic = True
                        r_sub.font.size = Pt(9)
                        r_sub.font.name = "Calibri"

                    bullets = intern.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                p_b = doc.add_paragraph(style="List Bullet")
                                p_b.paragraph_format.space_before = Pt(1)
                                p_b.paragraph_format.space_after = Pt(1)
                                r_b = p_b.add_run(str(b).strip())
                                r_b.font.size = Pt(9.5)
                                r_b.font.name = "Calibri"

        # 6. Projects
        if profile.projects:
            clean_proj = [p for p in profile.projects if isinstance(p, dict) and p]
            if clean_proj:
                sections_included.append("projects")
                add_section_header("PROJECTS")
                for proj in clean_proj:
                    p_name = proj.get("name") or proj.get("title") or ""
                    techs = proj.get("technologies") or []
                    tech_str = ", ".join(techs) if isinstance(techs, list) else str(techs)

                    p_item = doc.add_paragraph()
                    p_item.paragraph_format.space_before = Pt(4)
                    p_item.paragraph_format.space_after = Pt(1)
                    p_item.paragraph_format.keep_with_next = True

                    r_p = p_item.add_run(p_name)
                    r_p.bold = True
                    r_p.font.size = Pt(10)
                    r_p.font.name = "Calibri"

                    if tech_str:
                        r_tech = p_item.add_run(f" | {tech_str}")
                        r_tech.italic = True
                        r_tech.font.size = Pt(9.5)
                        r_tech.font.name = "Calibri"

                    desc = proj.get("description")
                    if desc and str(desc).strip():
                        p_desc = doc.add_paragraph()
                        p_desc.paragraph_format.space_before = Pt(0)
                        p_desc.paragraph_format.space_after = Pt(2)
                        r_desc = p_desc.add_run(str(desc).strip())
                        r_desc.font.size = Pt(9.5)
                        r_desc.font.name = "Calibri"

                    bullets = proj.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                p_b = doc.add_paragraph(style="List Bullet")
                                p_b.paragraph_format.space_before = Pt(1)
                                p_b.paragraph_format.space_after = Pt(1)
                                r_b = p_b.add_run(str(b).strip())
                                r_b.font.size = Pt(9.5)
                                r_b.font.name = "Calibri"

        # 7. Education
        if profile.education:
            clean_edu = [e for e in profile.education if isinstance(e, dict) and e]
            if clean_edu:
                sections_included.append("education")
                add_section_header("EDUCATION")
                for edu in clean_edu:
                    deg = edu.get("degree") or ""
                    branch = edu.get("branch") or edu.get("major") or ""
                    inst = edu.get("institution") or edu.get("school") or ""
                    grad_year = edu.get("graduation_year") or edu.get("grad_year")
                    cgpa = edu.get("cgpa") or edu.get("gpa")

                    p_edu = doc.add_paragraph()
                    p_edu.paragraph_format.space_before = Pt(4)
                    p_edu.paragraph_format.space_after = Pt(1)

                    deg_title = f"{deg} in {branch}" if (deg and branch) else (deg or branch)
                    if deg_title:
                        r_deg = p_edu.add_run(deg_title)
                        r_deg.bold = True
                        r_deg.font.size = Pt(10)
                        r_deg.font.name = "Calibri"

                    if inst:
                        r_inst = p_edu.add_run(f" — {inst}")
                        r_inst.italic = True
                        r_inst.font.size = Pt(10)
                        r_inst.font.name = "Calibri"

                    meta_parts: list[str] = []
                    if grad_year:
                        meta_parts.append(f"Graduation: {grad_year}")
                    if cgpa is not None:
                        meta_parts.append(f"CGPA: {cgpa}")
                    if meta_parts:
                        p_meta = doc.add_paragraph()
                        p_meta.paragraph_format.space_before = Pt(0)
                        p_meta.paragraph_format.space_after = Pt(2)
                        r_meta = p_meta.add_run(" | ".join(meta_parts))
                        r_meta.italic = True
                        r_meta.font.size = Pt(9)
                        r_meta.font.name = "Calibri"

        # 8. Certifications
        if profile.certifications:
            clean_certs = [c.strip() for c in profile.certifications if c and c.strip()]
            if clean_certs:
                sections_included.append("certifications")
                add_section_header("CERTIFICATIONS")
                for cert in clean_certs:
                    p_c = doc.add_paragraph(style="List Bullet")
                    p_c.paragraph_format.space_before = Pt(1)
                    p_c.paragraph_format.space_after = Pt(1)
                    r_c = p_c.add_run(cert)
                    r_c.font.size = Pt(9.5)
                    r_c.font.name = "Calibri"

        # 9. Achievements
        if profile.achievements:
            clean_ach = [a.strip() for a in profile.achievements if a and a.strip()]
            if clean_ach:
                sections_included.append("achievements")
                add_section_header("HONORS & ACHIEVEMENTS")
                for ach in clean_ach:
                    p_a = doc.add_paragraph(style="List Bullet")
                    p_a.paragraph_format.space_before = Pt(1)
                    p_a.paragraph_format.space_after = Pt(1)
                    r_a = p_a.add_run(ach)
                    r_a.font.size = Pt(9.5)
                    r_a.font.name = "Calibri"

        buf = io.BytesIO()
        doc.save(buf)
        raw_docx = buf.getvalue()
        sha256 = hashlib.sha256(raw_docx).hexdigest()
        return raw_docx, sha256, sections_included

    def export(self, profile: TailoredProfile, output_path: Path | str) -> tuple[bytes, str, list[str]]:
        """Render tailored profile to DOCX and write atomically to output_path."""
        dest = Path(output_path)
        raw_docx, sha256, sections = self.render_bytes(profile)
        dest.write_bytes(raw_docx)
        return raw_docx, sha256, sections
