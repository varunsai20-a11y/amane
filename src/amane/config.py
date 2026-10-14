"""Configuration settings for Amane."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for model provider and storage."""

    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "qwen2.5:3b"
    request_timeout_seconds: float = 30.0
