"""Font registration, Unicode discovery, and glyph verification for ATS PDF export."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any
import unicodedata

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

_FONTS_REGISTERED = False
_ACTIVE_FONT_NAME = "Helvetica"
_ACTIVE_BOLD_FONT_NAME = "Helvetica-Bold"
_ACTIVE_ITALIC_FONT_NAME = "Helvetica-Oblique"
_SUPPORTS_UNICODE = False
_SUPPORTS_INDIC = False
_FONT_METADATA: dict[str, Any] = {}

from amane.export.models import PDFUnicodeError

# Complex script Unicode blocks that require OpenType GSUB/GPOS complex text shaping
# (consonant conjuncts, halant ligatures, matra reordering, and mark-to-base positioning).
# Standard open-source ReportLab does not implement an OpenType shaping engine.
_COMPLEX_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "Devanagari"),
    (0xA8E0, 0xA8FF, "Devanagari Extended"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0D80, 0x0DFF, "Sinhala"),
    (0x1CD0, 0x1CFF, "Vedic Extensions"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0750, 0x077F, "Arabic Supplement"),
    (0x08A0, 0x08FF, "Arabic Extended-A"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"),
    (0x0F00, 0x0FFF, "Tibetan"),
    (0x1000, 0x109F, "Burmese"),
    (0x1780, 0x17FF, "Khmer"),
]


def detect_complex_script(ch: str) -> str | None:
    """Detect if a character belongs to a complex script requiring OpenType GSUB/GPOS shaping."""
    code = ord(ch)
    for start, end, name in _COMPLEX_SCRIPT_RANGES:
        if start <= code <= end:
            return name
    return None


def get_active_font_info() -> dict[str, Any]:
    """Return detailed metadata about the currently active PDF typography and script support."""
    ensure_fonts_registered()
    return {
        "regular_font": _ACTIVE_FONT_NAME,
        "bold_font": _ACTIVE_BOLD_FONT_NAME,
        "italic_font": _ACTIVE_ITALIC_FONT_NAME,
        "supports_unicode": _SUPPORTS_UNICODE,
        "supports_indic": _SUPPORTS_INDIC,
        "supports_indic_shaping": False,  # ReportLab lacks OpenType GSUB/GPOS complex text shaping
        "details": dict(_FONT_METADATA),
    }


def ensure_fonts_registered() -> None:
    """Discover and register TrueType Unicode fonts in ReportLab, falling back cleanly."""
    global _FONTS_REGISTERED, _ACTIVE_FONT_NAME, _ACTIVE_BOLD_FONT_NAME, _ACTIVE_ITALIC_FONT_NAME
    global _SUPPORTS_UNICODE, _SUPPORTS_INDIC, _FONT_METADATA

    if _FONTS_REGISTERED:
        return

    win_fonts = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"

    # 1. First choice: Nirmala UI on Windows (supports Latin, Latin-Extended, and Indian currency symbol ₹)
    nirmala_ttc = win_fonts / "Nirmala.ttc"
    if nirmala_ttc.exists():
        try:
            pdfmetrics.registerFont(TTFont("AmaneNirmala", str(nirmala_ttc), subfontIndex=0))
            pdfmetrics.registerFont(TTFont("AmaneNirmala-Bold", str(nirmala_ttc), subfontIndex=1))
            pdfmetrics.registerFontFamily(
                "AmaneNirmala",
                normal="AmaneNirmala",
                bold="AmaneNirmala-Bold",
                italic="AmaneNirmala",
                boldItalic="AmaneNirmala-Bold",
            )
            _ACTIVE_FONT_NAME = "AmaneNirmala"
            _ACTIVE_BOLD_FONT_NAME = "AmaneNirmala-Bold"
            _ACTIVE_ITALIC_FONT_NAME = "AmaneNirmala"
            _SUPPORTS_UNICODE = True
            _SUPPORTS_INDIC = False  # Complex script shaping is not supported by ReportLab
            _FONT_METADATA = {
                "source": "Windows Nirmala.ttc",
                "path": str(nirmala_ttc),
                "supported_scripts": ["Latin", "Latin-Extended"],
                "supported_symbols": ["₹ (U+20B9)", "€", "$", "£", "•", "—"],
                "unsupported_complex_scripts": [
                    "Devanagari",
                    "Bengali",
                    "Gurmukhi",
                    "Gujarati",
                    "Oriya",
                    "Tamil",
                    "Telugu",
                    "Kannada",
                    "Malayalam",
                    "Sinhala",
                ],
                "shaping_limitation": (
                    "ReportLab lacks an OpenType GSUB/GPOS shaping engine. "
                    "Complex Indic scripts with conjuncts and vowel sign reordering are explicitly rejected "
                    "to prevent broken visual layout."
                ),
            }
            _FONTS_REGISTERED = True
            return
        except Exception:
            pass

    # 2. Second choice: Arial TrueType font family on Windows (supports Latin, Latin-Extended, Cyrillic, Greek)
    arial_regular = win_fonts / "arial.ttf"
    arial_bold = win_fonts / "arialbd.ttf"
    arial_italic = win_fonts / "ariali.ttf"
    if arial_regular.exists():
        try:
            pdfmetrics.registerFont(TTFont("AmaneArial", str(arial_regular)))
            b_name = "AmaneArial-Bold" if arial_bold.exists() else "AmaneArial"
            if arial_bold.exists():
                pdfmetrics.registerFont(TTFont(b_name, str(arial_bold)))

            i_name = "AmaneArial-Italic" if arial_italic.exists() else "AmaneArial"
            if arial_italic.exists():
                pdfmetrics.registerFont(TTFont(i_name, str(arial_italic)))

            pdfmetrics.registerFontFamily("AmaneArial", normal="AmaneArial", bold=b_name, italic=i_name)
            _ACTIVE_FONT_NAME = "AmaneArial"
            _ACTIVE_BOLD_FONT_NAME = b_name
            _ACTIVE_ITALIC_FONT_NAME = i_name
            _SUPPORTS_UNICODE = True
            _SUPPORTS_INDIC = False
            _FONT_METADATA = {
                "source": "Windows Arial.ttf",
                "path": str(arial_regular),
                "supported_scripts": ["Latin", "Latin-Extended", "Cyrillic", "Greek"],
            }
            _FONTS_REGISTERED = True
            return
        except Exception:
            pass

    # DejaVu Sans includes the currency and punctuation glyphs used in Linux exports.
    try:
        import reportlab
        rl_dir = Path(reportlab.__file__).parent / "fonts"
        system_fonts = Path("/usr/share/fonts/truetype/dejavu")
        if sys.platform == "linux" and (system_fonts / "DejaVuSans.ttf").is_file():
            vera_regular = system_fonts / "DejaVuSans.ttf"
            vera_bold = system_fonts / "DejaVuSans-Bold.ttf"
            vera_italic = system_fonts / "DejaVuSans-Oblique.ttf"
            source = "DejaVu Sans"
        else:
            vera_regular = rl_dir / "Vera.ttf"
            vera_bold = rl_dir / "VeraBd.ttf"
            vera_italic = rl_dir / "VeraIt.ttf"
            source = "ReportLab Bitstream Vera"
        if vera_regular.exists():
            pdfmetrics.registerFont(TTFont("AmaneVera", str(vera_regular)))
            b_name = "AmaneVera-Bold" if vera_bold.exists() else "AmaneVera"
            if vera_bold.exists():
                pdfmetrics.registerFont(TTFont(b_name, str(vera_bold)))
            i_name = "AmaneVera-Italic" if vera_italic.exists() else "AmaneVera"
            if vera_italic.exists():
                pdfmetrics.registerFont(TTFont(i_name, str(vera_italic)))

            pdfmetrics.registerFontFamily("AmaneVera", normal="AmaneVera", bold=b_name, italic=i_name)
            _ACTIVE_FONT_NAME = "AmaneVera"
            _ACTIVE_BOLD_FONT_NAME = b_name
            _ACTIVE_ITALIC_FONT_NAME = i_name
            _SUPPORTS_UNICODE = True
            _SUPPORTS_INDIC = False
            _FONT_METADATA = {
                "source": source,
                "path": str(vera_regular),
                "supported_scripts": ["Latin", "Basic Latin-Extended"],
            }
            _FONTS_REGISTERED = True
            return
    except Exception:
        pass

    # Fallback: Type 1 Helvetica (Standard core-14 font, WinAnsi / Latin-1 only)
    _ACTIVE_FONT_NAME = "Helvetica"
    _ACTIVE_BOLD_FONT_NAME = "Helvetica-Bold"
    _ACTIVE_ITALIC_FONT_NAME = "Helvetica-Oblique"
    _SUPPORTS_UNICODE = False
    _SUPPORTS_INDIC = False
    _FONT_METADATA = {
        "source": "Standard PostScript Core-14 Helvetica",
        "supported_scripts": ["ASCII", "Latin-1"],
    }
    _FONTS_REGISTERED = True


def verify_text_renderable(text: str) -> None:
    """Verify that every character in the string can be rendered accurately without layout or glyph distortion.

    Complex scripts (Indic, Arabic, etc.) that require OpenType GSUB/GPOS shaping
    (ligatures, vowel mark reordering, conjuncts) are rejected because the standard PDF engine
    cannot shape them. Standalone symbols (e.g. Rupee '₹') and precomposed Latin characters
    are supported.

    Raises:
        PDFUnicodeError: If any character cannot be represented or shaped in the PDF engine.
    """
    if not text:
        return

    ensure_fonts_registered()

    # 1. Complex script shaping check: ReportLab cannot shape complex scripts
    for ch in text:
        complex_script = detect_complex_script(ch)
        if complex_script:
            char_desc = _format_char_desc(ch)
            raise PDFUnicodeError(
                f"Complex script '{complex_script}' character {char_desc} detected. "
                f"OpenType complex text shaping (GSUB/GPOS conjuncts and vowel sign reordering) "
                f"is not supported by the ATS single-column PDF engine. "
                f"Please use DOCX export ('--format docx') or Latin transliteration."
            )

    # 2. Font glyph availability check
    try:
        font_obj = pdfmetrics.getFont(_ACTIVE_FONT_NAME)
    except KeyError:
        return

    # If font is a TTFont, check charToGlyph mapping
    if isinstance(font_obj, TTFont):
        char_map = font_obj.face.charToGlyph
        bold_char_map = None
        if _ACTIVE_BOLD_FONT_NAME != _ACTIVE_FONT_NAME:
            try:
                b_obj = pdfmetrics.getFont(_ACTIVE_BOLD_FONT_NAME)
                if isinstance(b_obj, TTFont):
                    bold_char_map = b_obj.face.charToGlyph
            except KeyError:
                pass

        for ch in text:
            # Skip standard control characters like newlines, tabs, and spaces
            if ch in ("\n", "\r", "\t", " "):
                continue
            code = ord(ch)
            if code not in char_map or (bold_char_map is not None and code not in bold_char_map):
                char_desc = _format_char_desc(ch)
                raise PDFUnicodeError(
                    f"Character {char_desc} cannot be rendered by the active PDF font '{_ACTIVE_FONT_NAME}'. "
                    f"Document generation rejected to prevent silent corruption."
                )
    else:
        # For Type 1 font (Helvetica), verify it fits in Latin-1 / WinAnsi
        for ch in text:
            if ch in ("\n", "\r", "\t", " "):
                continue
            try:
                ch.encode("latin-1")
            except UnicodeEncodeError as exc:
                char_desc = _format_char_desc(ch)
                raise PDFUnicodeError(
                    f"Character {char_desc} is outside the Latin-1 character set supported by core font '{_ACTIVE_FONT_NAME}'. "
                    f"TrueType font embedding is required."
                ) from exc


def _format_char_desc(ch: str) -> str:
    """Return a descriptive character identifier for diagnostics."""
    code = ord(ch)
    try:
        u_name = unicodedata.name(ch)
    except ValueError:
        u_name = "UNKNOWN"
    return f"'{ch}' (U+{code:04X}, name: {u_name})"
