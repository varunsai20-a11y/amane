"""Speaker and voice character management for VOICEVOX Core TTS.

Handles speaker enumeration, style ID validation, primary/fallback speaker selection,
and mandatory Japanese attribution formatting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SpeakerStyle:
    """Represents a specific voice style for a speaker."""

    id: int
    name: str
    style_type: str = "talk"


@dataclass(frozen=True)
class SpeakerCharacter:
    """Represents a voice character and their associated styles and terms."""

    name: str
    speaker_uuid: str
    styles: list[SpeakerStyle]
    attribution: str
    terms_summary: str
    terms_url: str


PRIMARY_SPEAKER_ID = 14  # 冥鳴ひまり (ノーマル)
FALLBACK_SPEAKER_ID = 2  # 四国めたん (ノーマル)

# Predefined metadata for bundled models (0.vvm, 1.vvm)
KNOWN_CHARACTERS: list[SpeakerCharacter] = [
    SpeakerCharacter(
        name="冥鳴ひまり",
        speaker_uuid="a8607147-3806-44eb-aa1d-ea5e28a5cf5f",
        styles=[
            SpeakerStyle(id=14, name="ノーマル", style_type="talk"),
        ],
        attribution="VOICEVOX:冥鳴ひまり",
        terms_summary="商用・非商用利用可能 (クレジット表記必須)",
        terms_url="https://meimeihimari.wixsite.com/himari/terms-of-use",
    ),
    SpeakerCharacter(
        name="四国めたん",
        speaker_uuid="7ffcb7ce-00ec-41f8-ae71-be98399e52ae",
        styles=[
            SpeakerStyle(id=2, name="ノーマル", style_type="talk"),
            SpeakerStyle(id=0, name="あまあま", style_type="talk"),
            SpeakerStyle(id=6, name="ツンツン", style_type="talk"),
            SpeakerStyle(id=4, name="セクシー", style_type="talk"),
        ],
        attribution="VOICEVOX:四国めたん",
        terms_summary="商用・非商用利用可能 (クレジット表記必須)",
        terms_url="https://zunko.jp/con_ongen_kiyaku.html",
    ),
    SpeakerCharacter(
        name="ずんだもん",
        speaker_uuid="388f000b-12e5-47b6-b424-9ec455b5b0f9",
        styles=[
            SpeakerStyle(id=3, name="ノーマル", style_type="talk"),
            SpeakerStyle(id=1, name="あまあま", style_type="talk"),
            SpeakerStyle(id=7, name="ツンツン", style_type="talk"),
            SpeakerStyle(id=5, name="セクシー", style_type="talk"),
        ],
        attribution="VOICEVOX:ずんだもん",
        terms_summary="商用・非商用利用可能 (クレジット表記必須)",
        terms_url="https://zunko.jp/con_ongen_kiyaku.html",
    ),
    SpeakerCharacter(
        name="春日部つむぎ",
        speaker_uuid="3538c511-3444-4427-ace6-83baa34452f8",
        styles=[
            SpeakerStyle(id=8, name="ノーマル", style_type="talk"),
        ],
        attribution="VOICEVOX:春日部つむぎ",
        terms_summary="商用・非商用利用可能 (クレジット表記必須)",
        terms_url="https://tsumugi-official.studio.site/rule",
    ),
    SpeakerCharacter(
        name="雨晴はう",
        speaker_uuid="3474ee95-c274-47f9-aa1a-8322163d73f1",
        styles=[
            SpeakerStyle(id=10, name="ノーマル", style_type="talk"),
        ],
        attribution="VOICEVOX:雨晴はう",
        terms_summary="商用・非商用利用可能 (クレジット表記必須)",
        terms_url="https://ameharehau.wixsite.com/hau-official/terms-of-use",
    ),
]


class VoicevoxSpeakerManager:
    """Manages speaker characters, style IDs, and attribution terms."""

    def __init__(self, characters: list[SpeakerCharacter] | None = None) -> None:
        self._characters: list[SpeakerCharacter] = list(characters or KNOWN_CHARACTERS)
        self._style_index: dict[int, tuple[SpeakerCharacter, SpeakerStyle]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._style_index.clear()
        for char in self._characters:
            for style in char.styles:
                self._style_index[style.id] = (char, style)

    def register_from_runtime_metas(self, runtime_metas: list[Any]) -> None:
        """Dynamically register or update character metadata from VOICEVOX Core synthesizer.metas()."""
        # Map existing terms by name
        terms_by_name = {c.name: (c.attribution, c.terms_summary, c.terms_url) for c in self._characters}

        new_chars: list[SpeakerCharacter] = []
        for meta in runtime_metas:
            name = getattr(meta, "name", "Unknown")
            speaker_uuid = str(getattr(meta, "speaker_uuid", ""))
            styles: list[SpeakerStyle] = []
            for s in getattr(meta, "styles", []):
                s_id = int(getattr(s, "id", -1))
                s_name = str(getattr(s, "name", "ノーマル"))
                s_type = str(getattr(s, "type", "talk"))
                styles.append(SpeakerStyle(id=s_id, name=s_name, style_type=s_type))

            attr, terms, url = terms_by_name.get(
                name,
                (f"VOICEVOX:{name}", "規約に従ってご利用ください", "https://voicevox.hiroshiba.jp/"),
            )
            new_chars.append(
                SpeakerCharacter(
                    name=name,
                    speaker_uuid=speaker_uuid,
                    styles=styles,
                    attribution=attr,
                    terms_summary=terms,
                    terms_url=url,
                )
            )

        if new_chars:
            self._characters = new_chars
            self._rebuild_index()

    def list_characters(self) -> list[SpeakerCharacter]:
        """Return list of all registered speaker characters."""
        return list(self._characters)

    def validate_style_id(self, style_id: int) -> bool:
        """Check if a style ID exists in registered speakers."""
        return style_id in self._style_index

    def get_speaker(self, style_id: int) -> tuple[SpeakerCharacter, SpeakerStyle] | None:
        """Resolve a character and style by style ID. Returns None if invalid."""
        return self._style_index.get(style_id)

    def get_attribution(self, style_id: int) -> str:
        """Get mandatory attribution credit for a style ID (e.g. 'VOICEVOX:冥鳴ひまり')."""
        match = self.get_speaker(style_id)
        if match is not None:
            return match[0].attribution
        return "VOICEVOX"

    def get_primary_speaker(self) -> tuple[SpeakerCharacter, SpeakerStyle]:
        """Return primary speaker (冥鳴ひまり Style ID 14)."""
        match = self.get_speaker(PRIMARY_SPEAKER_ID)
        if match is None:
            raise ValueError(f"Primary speaker ID {PRIMARY_SPEAKER_ID} not found in metadata.")
        return match

    def get_fallback_speaker(self) -> tuple[SpeakerCharacter, SpeakerStyle]:
        """Return fallback speaker (四国めたん Style ID 2)."""
        match = self.get_speaker(FALLBACK_SPEAKER_ID)
        if match is None:
            raise ValueError(f"Fallback speaker ID {FALLBACK_SPEAKER_ID} not found in metadata.")
        return match

    def format_speakers_table(self) -> str:
        """Format an informative, human-readable table of available voices and terms."""
        lines = [
            "Available VOICEVOX Voices & Attribution:",
            "-" * 72,
            f"{'Character':<14} | {'Style':<10} | {'ID':<4} | {'Attribution':<18} | {'Terms'}",
            "-" * 72,
        ]
        for char in self._characters:
            for idx, style in enumerate(char.styles):
                char_label = char.name if idx == 0 else ""
                lines.append(
                    f"{char_label:<14} | {style.name:<10} | {style.id:<4} | {char.attribution:<18} | {char.terms_summary}"
                )
        lines.append("-" * 72)
        lines.append("Note: Credit is mandatory when using generated audio (e.g., 'VOICEVOX:冥鳴ひまり').")
        return "\n".join(lines)
