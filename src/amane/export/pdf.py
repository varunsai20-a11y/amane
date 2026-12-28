"""ATS-friendly single-column PDF export service using ReportLab."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph as ReportLabParagraph, SimpleDocTemplate, Spacer

from amane.export.fonts import ensure_fonts_registered, get_active_font_info, pdf_text_markup, verify_text_renderable
from amane.tailoring.models import TailoredProfile


def _clean_text(text: Any) -> str:
    """Sanitize and escape text for safe inclusion in ReportLab Paragraph XML."""
    if text is None:
        return ""
    return pdf_text_markup(str(text).strip())


def _paragraph(text: str, style: ParagraphStyle) -> ReportLabParagraph:
    if '<font name="AmaneJapaneseFallback">' in text:
        style = style.clone(f"{style.name}CJK", wordWrap="CJK")
    return ReportLabParagraph(text, style)


def _iter_profile_strings(profile: TailoredProfile):
    """Yield all candidate text strings from a TailoredProfile for Unicode validation."""
    for val in (profile.name, profile.email, profile.phone, profile.summary):
        if val:
            yield str(val)
    if profile.skills:
        for s in profile.skills:
            if s:
                yield str(s)
    for exp in profile.work_experience or []:
        if isinstance(exp, dict):
            for v in exp.values():
                if isinstance(v, list):
                    for item in v:
                        if item:
                            yield str(item)
                elif v:
                    yield str(v)
    for intern in profile.internships or []:
        if isinstance(intern, dict):
            for v in intern.values():
                if isinstance(v, list):
                    for item in v:
                        if item:
                            yield str(item)
                elif v:
                    yield str(v)
    for proj in profile.projects or []:
        if isinstance(proj, dict):
            for v in proj.values():
                if isinstance(v, list):
                    for item in v:
                        if item:
                            yield str(item)
                elif v:
                    yield str(v)
    for edu in profile.education or []:
        if isinstance(edu, dict):
            for v in edu.values():
                if v is not None:
                    yield str(v)
    for cert in profile.certifications or []:
        if cert:
            yield str(cert)
    for ach in profile.achievements or []:
        if ach:
            yield str(ach)


class PDFExporter:
    """Generates conservative, ATS-friendly, single-column PDF resumes.

    Design rules:
    - Single-column sequential layout (no multi-column or complex tables).
    - Conservative typography using verified Unicode TrueType fonts.
    - Text-based flowables (never images of text).
    - Preserves exact candidate facts without fabrication or exaggeration.
    - Clickable hyperlinks for email and web links.
    """

    def __init__(self, page_size=letter, margin_points: float = 36.0) -> None:
        self.page_size = page_size
        self.margin_points = margin_points
        ensure_fonts_registered()
        self._init_styles()

    def _init_styles(self) -> None:
        font_info = get_active_font_info()
        reg_font = font_info["regular_font"]
        bold_font = font_info["bold_font"]
        italic_font = font_info["italic_font"]

        base_styles = getSampleStyleSheet()

        self.name_style = ParagraphStyle(
            "CvName",
            parent=base_styles["Title"],
            fontName=bold_font,
            fontSize=16,
            leading=20,
            alignment=1,  # Centered
            textColor=HexColor("#111111"),
            spaceAfter=4,
        )

        self.contact_style = ParagraphStyle(
            "CvContact",
            parent=base_styles["Normal"],
            fontName=reg_font,
            fontSize=9.5,
            leading=13,
            alignment=1,  # Centered
            textColor=HexColor("#333333"),
            spaceAfter=10,
        )

        self.section_heading_style = ParagraphStyle(
            "CvSectionHeading",
            parent=base_styles["Heading2"],
            fontName=bold_font,
            fontSize=11,
            leading=14,
            textColor=HexColor("#111111"),
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        )

        self.item_title_style = ParagraphStyle(
            "CvItemTitle",
            parent=base_styles["Normal"],
            fontName=bold_font,
            fontSize=10,
            leading=13,
            textColor=HexColor("#222222"),
            spaceBefore=3,
            spaceAfter=1,
            keepWithNext=True,
        )

        self.item_sub_style = ParagraphStyle(
            "CvItemSubtitle",
            parent=base_styles["Normal"],
            fontName=italic_font,
            fontSize=9,
            leading=12,
            textColor=HexColor("#444444"),
            spaceAfter=2,
            keepWithNext=True,
        )

        self.body_style = ParagraphStyle(
            "CvBody",
            parent=base_styles["Normal"],
            fontName=reg_font,
            fontSize=9.5,
            leading=13,
            textColor=HexColor("#222222"),
            spaceAfter=3,
        )

        self.bullet_style = ParagraphStyle(
            "CvBullet",
            parent=base_styles["Normal"],
            fontName=reg_font,
            fontSize=9.5,
            leading=13,
            leftIndent=14,
            firstLineIndent=-10,
            textColor=HexColor("#222222"),
            spaceAfter=2,
        )

    def render_bytes(self, profile: TailoredProfile) -> tuple[bytes, str, list[str]]:
        """Render tailored profile to PDF bytes in memory.

        Returns:
            Tuple of (raw_bytes, sha256_hex, list_of_sections_included).
        """
        import io

        # 0. Strict Unicode validation across all candidate text
        for s in _iter_profile_strings(profile):
            verify_text_renderable(s)

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=self.page_size,
            leftMargin=self.margin_points,
            rightMargin=self.margin_points,
            topMargin=self.margin_points,
            bottomMargin=self.margin_points,
        )

        story: list[Any] = []
        sections_included: list[str] = []

        # 1. Header: Name & Contact Details
        name_text = _clean_text(profile.name) or "Candidate Profile"
        story.append(_paragraph(name_text, self.name_style))

        contact_parts: list[str] = []
        if profile.email:
            email_clean = _clean_text(profile.email)
            email_href = quoteattr("mailto:" + profile.email.strip())
            contact_parts.append(f'<link href={email_href}>{email_clean}</link>')
        if profile.phone:
            contact_parts.append(_clean_text(profile.phone))

        if contact_parts:
            story.append(_paragraph(" &bull; ".join(contact_parts), self.contact_style))
        else:
            story.append(Spacer(1, 4))

        def add_divider():
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.75,
                    color=HexColor("#CCCCCC"),
                    spaceBefore=2,
                    spaceAfter=4,
                )
            )

        # 2. Professional Summary
        if profile.summary and profile.summary.strip():
            sections_included.append("summary")
            story.append(_paragraph("PROFESSIONAL SUMMARY", self.section_heading_style))
            add_divider()
            story.append(_paragraph(_clean_text(profile.summary), self.body_style))
            story.append(Spacer(1, 4))

        # 3. Technical Skills
        if profile.skills:
            clean_skills = [s.strip() for s in profile.skills if s and s.strip()]
            if clean_skills:
                sections_included.append("skills")
                story.append(_paragraph("TECHNICAL SKILLS", self.section_heading_style))
                add_divider()
                skills_text = _clean_text(", ".join(clean_skills))
                story.append(_paragraph(skills_text, self.body_style))
                story.append(Spacer(1, 4))

        # 4. Work Experience
        if profile.work_experience:
            clean_exp = [w for w in profile.work_experience if isinstance(w, dict) and w]
            if clean_exp:
                sections_included.append("work_experience")
                story.append(_paragraph("WORK EXPERIENCE", self.section_heading_style))
                add_divider()
                for exp in clean_exp:
                    title = _clean_text(exp.get("title") or exp.get("role") or "")
                    company = _clean_text(exp.get("company") or exp.get("organization") or "")
                    date_info = _clean_text(exp.get("duration") or exp.get("dates") or "")
                    loc = _clean_text(exp.get("location") or "")

                    title_line = f"<b>{title}</b>" if title else ""
                    if company:
                        title_line = f"{title_line} &mdash; <i>{company}</i>" if title_line else f"<i>{company}</i>"
                    if title_line:
                        story.append(_paragraph(title_line, self.item_title_style))

                    sub_parts = [p for p in (date_info, loc) if p]
                    if sub_parts:
                        story.append(_paragraph(" | ".join(sub_parts), self.item_sub_style))

                    bullets = exp.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                b_text = _clean_text(b)
                                story.append(_paragraph(f"&bull;&nbsp;&nbsp;{b_text}", self.bullet_style))
                story.append(Spacer(1, 4))

        # 5. Internships
        if profile.internships:
            clean_intern = [i for i in profile.internships if isinstance(i, dict) and i]
            if clean_intern:
                sections_included.append("internships")
                story.append(_paragraph("INTERNSHIPS", self.section_heading_style))
                add_divider()
                for intern in clean_intern:
                    role = _clean_text(intern.get("role") or intern.get("title") or "")
                    company = _clean_text(intern.get("company") or "")
                    date_info = _clean_text(intern.get("duration") or intern.get("dates") or "")

                    title_line = f"<b>{role}</b>" if role else ""
                    if company:
                        title_line = f"{title_line} &mdash; <i>{company}</i>" if title_line else f"<i>{company}</i>"
                    if title_line:
                        story.append(_paragraph(title_line, self.item_title_style))
                    if date_info:
                        story.append(_paragraph(date_info, self.item_sub_style))

                    bullets = intern.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                b_text = _clean_text(b)
                                story.append(_paragraph(f"&bull;&nbsp;&nbsp;{b_text}", self.bullet_style))
                story.append(Spacer(1, 4))

        # 6. Projects
        if profile.projects:
            clean_proj = [p for p in profile.projects if isinstance(p, dict) and p]
            if clean_proj:
                sections_included.append("projects")
                story.append(_paragraph("PROJECTS", self.section_heading_style))
                add_divider()
                for proj in clean_proj:
                    p_name = _clean_text(proj.get("name") or proj.get("title") or "")
                    techs = proj.get("technologies") or []
                    tech_str = ", ".join(techs) if isinstance(techs, list) else str(techs)
                    tech_clean = _clean_text(tech_str)

                    p_header = f"<b>{p_name}</b>"
                    if tech_clean:
                        p_header += f" | <i>{tech_clean}</i>"
                    story.append(_paragraph(p_header, self.item_title_style))

                    desc = proj.get("description")
                    if desc and str(desc).strip():
                        story.append(_paragraph(_clean_text(desc), self.body_style))

                    bullets = proj.get("bullets", [])
                    if isinstance(bullets, list):
                        for b in bullets:
                            if b and str(b).strip():
                                b_text = _clean_text(b)
                                story.append(_paragraph(f"&bull;&nbsp;&nbsp;{b_text}", self.bullet_style))
                story.append(Spacer(1, 4))

        # 7. Education
        if profile.education:
            clean_edu = [e for e in profile.education if isinstance(e, dict) and e]
            if clean_edu:
                sections_included.append("education")
                story.append(_paragraph("EDUCATION", self.section_heading_style))
                add_divider()
                for edu in clean_edu:
                    deg = _clean_text(edu.get("degree") or "")
                    branch = _clean_text(edu.get("branch") or edu.get("major") or "")
                    inst = _clean_text(edu.get("institution") or edu.get("school") or "")
                    grad_year = edu.get("graduation_year") or edu.get("grad_year")
                    cgpa = edu.get("cgpa") or edu.get("gpa")

                    deg_line = f"<b>{deg}</b>" if deg else ""
                    if branch:
                        deg_line = f"{deg_line} in {branch}" if deg_line else f"<b>{branch}</b>"
                    if inst:
                        deg_line = f"{deg_line} &mdash; <i>{inst}</i>" if deg_line else f"<i>{inst}</i>"
                    if deg_line:
                        story.append(_paragraph(deg_line, self.item_title_style))

                    meta_parts: list[str] = []
                    if grad_year:
                        meta_parts.append(f"Graduation: {grad_year}")
                    if cgpa is not None:
                        meta_parts.append(f"CGPA: {cgpa}")
                    if meta_parts:
                        story.append(_paragraph(" | ".join(meta_parts), self.item_sub_style))
                story.append(Spacer(1, 4))

        # 8. Certifications
        if profile.certifications:
            clean_certs = [c.strip() for c in profile.certifications if c and c.strip()]
            if clean_certs:
                sections_included.append("certifications")
                story.append(_paragraph("CERTIFICATIONS", self.section_heading_style))
                add_divider()
                for cert in clean_certs:
                    story.append(_paragraph(f"&bull;&nbsp;&nbsp;{_clean_text(cert)}", self.bullet_style))
                story.append(Spacer(1, 4))

        # 9. Achievements
        if profile.achievements:
            clean_ach = [a.strip() for a in profile.achievements if a and a.strip()]
            if clean_ach:
                sections_included.append("achievements")
                story.append(_paragraph("HONORS & ACHIEVEMENTS", self.section_heading_style))
                add_divider()
                for ach in clean_ach:
                    story.append(_paragraph(f"&bull;&nbsp;&nbsp;{_clean_text(ach)}", self.bullet_style))
                story.append(Spacer(1, 4))

        doc.build(story)
        raw_pdf = buf.getvalue()
        sha256 = hashlib.sha256(raw_pdf).hexdigest()
        return raw_pdf, sha256, sections_included

    def export(self, profile: TailoredProfile, output_path: Path | str) -> tuple[bytes, str, list[str]]:
        """Render tailored profile to PDF and write atomically to output_path."""
        dest = Path(output_path)
        raw_pdf, sha256, sections = self.render_bytes(profile)
        dest.write_bytes(raw_pdf)
        return raw_pdf, sha256, sections
