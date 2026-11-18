"""Adaptive Light/Dark Theme Engine for Amane Desktop Companion.

Provides system theme detection, palette definitions, and Qt stylesheets.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

ThemeName = Literal["dark", "light"]


@dataclass(frozen=True)
class ThemePalette:
    """Color palette definition for desktop companion UI."""

    name: str
    is_dark: bool

    # Backgrounds
    bg_primary: str
    bg_secondary: str
    bg_card: str
    bg_glass: str

    # Accents & Glows
    accent_primary: str  # Cyan / Electric Blue
    accent_secondary: str  # Deep blue / highlight
    accent_glow: str
    accent_subtle: str

    # Typography
    text_primary: str
    text_secondary: str
    text_muted: str

    # Borders & Dividers
    border_color: str
    border_active: str

    # Status Indicators
    status_idle: str
    status_listening: str
    status_thinking: str
    status_speaking: str
    status_happy: str
    status_error: str


DARK_PALETTE = ThemePalette(
    name="dark",
    is_dark=True,
    bg_primary="#0B132B",
    bg_secondary="#1C2541",
    bg_card="rgba(28, 37, 65, 0.90)",
    bg_glass="rgba(11, 19, 43, 0.85)",
    accent_primary="#00B4D8",
    accent_secondary="#48CAE4",
    accent_glow="rgba(0, 180, 216, 0.45)",
    accent_subtle="rgba(72, 202, 228, 0.15)",
    text_primary="#FFFFFF",
    text_secondary="#E0E1DD",
    text_muted="#778DA9",
    border_color="rgba(72, 202, 228, 0.25)",
    border_active="#00B4D8",
    status_idle="#48CAE4",
    status_listening="#00F5D4",
    status_thinking="#9D4EDD",
    status_speaking="#00B4D8",
    status_happy="#FFD166",
    status_error="#EF476F",
)

LIGHT_PALETTE = ThemePalette(
    name="light",
    is_dark=False,
    bg_primary="#F8FAFC",
    bg_secondary="#EDF2F7",
    bg_card="rgba(255, 255, 255, 0.95)",
    bg_glass="rgba(240, 244, 248, 0.88)",
    accent_primary="#0077B6",
    accent_secondary="#0096C7",
    accent_glow="rgba(0, 119, 182, 0.35)",
    accent_subtle="rgba(0, 150, 199, 0.12)",
    text_primary="#0B132B",
    text_secondary="#1C2541",
    text_muted="#5B708B",
    border_color="rgba(0, 119, 182, 0.22)",
    border_active="#0077B6",
    status_idle="#0096C7",
    status_listening="#00BA88",
    status_thinking="#7209B7",
    status_speaking="#0077B6",
    status_happy="#E09F3E",
    status_error="#D90429",
)


def detect_system_theme() -> ThemeName:
    """Detect if Windows is using dark or light mode via registry. Default to dark."""
    if sys.platform != "win32":
        return "dark"

    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if value == 1 else "dark"
    except Exception as exc:
        logger.debug("System theme detection failed (%s); defaulting to dark.", exc)
        return "dark"


def resolve_theme(preferred: str) -> ThemePalette:
    """Resolve theme preference ('system', 'dark', 'light') to a concrete ThemePalette."""
    p_lower = (preferred or "dark").strip().lower()
    if p_lower == "system":
        effective = detect_system_theme()
    elif p_lower in ("light", "dark"):
        effective = p_lower
    else:
        effective = "dark"

    return LIGHT_PALETTE if effective == "light" else DARK_PALETTE


def get_overlay_stylesheet(palette: ThemePalette) -> str:
    """Generate Qt stylesheet for the assistant interaction overlay."""
    return f"""
    QFrame#overlayCard {{
        background-color: {palette.bg_card};
        border: 1px solid {palette.border_color};
        border-radius: 16px;
    }}

    QLabel#titleLabel {{
        color: {palette.text_primary};
        font-family: 'Segoe UI', sans-serif;
        font-size: 15px;
        font-weight: 600;
    }}

    QLabel#statusPill {{
        background-color: {palette.accent_subtle};
        color: {palette.accent_secondary};
        border: 1px solid {palette.border_color};
        border-radius: 10px;
        padding: 2px 10px;
        font-family: 'Segoe UI', sans-serif;
        font-size: 11px;
        font-weight: 500;
    }}

    QLabel#subStatusLabel {{
        color: {palette.text_muted};
        font-family: 'Segoe UI', sans-serif;
        font-size: 11px;
    }}

    QTextEdit#responseDisplay {{
        background-color: {palette.bg_secondary};
        color: {palette.text_primary};
        border: 1px solid {palette.border_color};
        border-radius: 10px;
        padding: 8px 12px;
        font-family: 'Segoe UI', sans-serif;
        font-size: 12px;
        line-height: 1.4;
    }}

    QLineEdit#promptInput {{
        background-color: {palette.bg_secondary};
        color: {palette.text_primary};
        border: 1px solid {palette.border_color};
        border-radius: 12px;
        padding: 8px 14px;
        font-family: 'Segoe UI', sans-serif;
        font-size: 12px;
    }}

    QLineEdit#promptInput:focus {{
        border: 1.5px solid {palette.border_active};
    }}

    QPushButton#actionButton {{
        background-color: {palette.accent_subtle};
        color: {palette.text_primary};
        border: 1px solid {palette.border_color};
        border-radius: 12px;
        padding: 6px 12px;
        font-family: 'Segoe UI', sans-serif;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton#actionButton:hover {{
        background-color: {palette.accent_primary};
        color: #FFFFFF;
        border: 1px solid {palette.accent_primary};
    }}

    QPushButton#stateButton {{
        background-color: {palette.accent_subtle};
        color: {palette.text_primary};
        border: 1px solid {palette.border_color};
        border-radius: 6px;
        padding: 2px 4px;
        font-family: 'Segoe UI', sans-serif;
        font-size: 10px;
        font-weight: 500;
    }}

    QPushButton#stateButton:hover {{
        background-color: {palette.accent_primary};
        color: #FFFFFF;
        border: 1px solid {palette.accent_primary};
    }}

    QPushButton#iconButton {{
        background-color: transparent;
        color: {palette.text_secondary};
        border: none;
        border-radius: 8px;
        font-size: 14px;
        padding: 4px;
    }}

    QPushButton#iconButton:hover {{
        background-color: {palette.accent_subtle};
        color: {palette.accent_secondary};
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {palette.border_color};
        border-radius: 3px;
        min-height: 20px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {palette.accent_primary};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
