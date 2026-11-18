"""Structured representation of a single conversational voice turn in Amane."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VoiceTurn:
    """Records timings, intermediate text, synthesis details, and status for one voice turn."""

    user_text: str = ""
    detected_language: str = "auto"
    response_text: str = ""
    audio_duration_seconds: float = 0.0
    stt_latency_seconds: float = 0.0
    llm_latency_seconds: float = 0.0
    tts_latency_seconds: float = 0.0
    playback_duration_seconds: float = 0.0
    spoken: bool = False
    interrupted: bool = False
    success: bool = True
    error_message: str | None = None
    attribution: str | None = None

    @property
    def total_turn_latency_seconds(self) -> float:
        """Total latency elapsed before speech playback begins (STT + LLM + TTS)."""
        return round(self.stt_latency_seconds + self.llm_latency_seconds + self.tts_latency_seconds, 4)
