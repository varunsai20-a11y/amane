"""Configuration settings and validation for Amane."""

from dataclasses import dataclass, field
import math
import os
import sys
from urllib.parse import urlsplit

from amane.persona import DEFAULT_SYSTEM_PROMPT


class ConfigurationError(ValueError):
    """Raised when configuration values are invalid."""


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "qwen2.5:3b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_CONTEXT_MESSAGES = 10
DEFAULT_MAX_MEMORY_RETRIEVAL = 5
DEFAULT_MAX_CONTEXT_CHARACTERS = 16000
DEFAULT_UNLOAD_ON_EXIT = False
DEFAULT_TAVILY_API_KEY: str | None = None
DEFAULT_ENDLESS_SEARCH_KEY: str | None = None
DEFAULT_SEARCH_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_SEARCH_RESULTS = 5

# Voice audio defaults (M1 Foundation)
DEFAULT_VOICE_ENABLED = True
DEFAULT_VOICE_SAMPLE_RATE = 16000
DEFAULT_VOICE_CHANNELS = 1
DEFAULT_VOICE_MAX_RECORDING_SECONDS = 30.0
DEFAULT_VOICE_MIN_RECORDING_SECONDS = 0.3
DEFAULT_VOICE_INPUT_DEVICE: str | int | None = None
DEFAULT_VOICE_OUTPUT_DEVICE: str | int | None = None

# Voice STT defaults (M2 whisper.cpp)
DEFAULT_VOICE_STT_ENABLED = True
DEFAULT_VOICE_STT_MODEL = "ggml-base"
DEFAULT_VOICE_STT_MODEL_DIR: str | None = None
DEFAULT_VOICE_STT_LANGUAGE = "auto"
DEFAULT_VOICE_STT_CPU_THREADS = (
    min(8, len(os.sched_getaffinity(0))) if sys.platform == "linux" else 6
)
DEFAULT_VOICE_STT_TIMEOUT_SECONDS = 45.0

# Voice TTS defaults (M3 VOICEVOX Core)
DEFAULT_VOICE_TTS_ENABLED = True
DEFAULT_VOICE_TTS_ENGINE = "voicevox"
DEFAULT_VOICE_TTS_SPEAKER_ID = 14
DEFAULT_VOICE_TTS_DIR: str | None = None
DEFAULT_VOICE_TTS_SPEED = 1.0
DEFAULT_VOICE_TTS_VOLUME = 1.0

# Voice conversation defaults (M4 Conversational Loop)
DEFAULT_VOICE_CONVERSATION_ENABLED = True
DEFAULT_VOICE_AUTO_SPEAK = True
DEFAULT_VOICE_RESPONSE_LANGUAGE = "auto"
DEFAULT_VOICE_BARGE_IN_ENABLED = True

# Voice monitoring defaults (M5.3 Continuous Monitoring)
DEFAULT_VOICE_MONITORING_ENABLED = False
DEFAULT_VOICE_MONITORING_CHUNK_SIZE = 512

# Japanese wake-word defaults (M5.5 Wake-Word Integration)
DEFAULT_VOICE_JAPANESE_WAKE_WORD_ENABLED = False
DEFAULT_VOICE_WAKE_WORD_ENGINE = "sherpa" 


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for model provider, storage, and web research."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    model_name: str = DEFAULT_MODEL_NAME
    request_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_context_messages: int = DEFAULT_MAX_CONTEXT_MESSAGES
    max_memory_retrieval: int = DEFAULT_MAX_MEMORY_RETRIEVAL
    max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS
    unload_on_exit: bool = DEFAULT_UNLOAD_ON_EXIT
    tavily_api_key: str | None = field(default=DEFAULT_TAVILY_API_KEY, repr=False)
    endless_search_key: str | None = field(default=DEFAULT_ENDLESS_SEARCH_KEY, repr=False)
    agent_file_roots: tuple[str, ...] = ()
    search_timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS
    max_search_results: int = DEFAULT_MAX_SEARCH_RESULTS

    # Voice audio settings (M1)
    voice_enabled: bool = DEFAULT_VOICE_ENABLED
    voice_sample_rate: int = DEFAULT_VOICE_SAMPLE_RATE
    voice_channels: int = DEFAULT_VOICE_CHANNELS
    voice_max_recording_seconds: float = DEFAULT_VOICE_MAX_RECORDING_SECONDS
    voice_min_recording_seconds: float = DEFAULT_VOICE_MIN_RECORDING_SECONDS
    voice_input_device: str | int | None = DEFAULT_VOICE_INPUT_DEVICE
    voice_output_device: str | int | None = DEFAULT_VOICE_OUTPUT_DEVICE

    # Voice STT settings (M2)
    voice_stt_enabled: bool = DEFAULT_VOICE_STT_ENABLED
    voice_stt_model: str = DEFAULT_VOICE_STT_MODEL
    voice_stt_model_dir: str | None = DEFAULT_VOICE_STT_MODEL_DIR
    voice_stt_language: str = DEFAULT_VOICE_STT_LANGUAGE
    voice_stt_cpu_threads: int = DEFAULT_VOICE_STT_CPU_THREADS
    voice_stt_timeout_seconds: float = DEFAULT_VOICE_STT_TIMEOUT_SECONDS

    # Voice TTS settings (M3)
    voice_tts_enabled: bool = DEFAULT_VOICE_TTS_ENABLED
    voice_tts_engine: str = DEFAULT_VOICE_TTS_ENGINE
    voice_tts_speaker_id: int = DEFAULT_VOICE_TTS_SPEAKER_ID
    voice_tts_dir: str | None = DEFAULT_VOICE_TTS_DIR
    voice_tts_speed: float = DEFAULT_VOICE_TTS_SPEED
    voice_tts_volume: float = DEFAULT_VOICE_TTS_VOLUME

    # Voice conversation settings (M4)
    voice_conversation_enabled: bool = DEFAULT_VOICE_CONVERSATION_ENABLED
    voice_auto_speak: bool = DEFAULT_VOICE_AUTO_SPEAK
    voice_response_language: str = DEFAULT_VOICE_RESPONSE_LANGUAGE
    voice_barge_in_enabled: bool = DEFAULT_VOICE_BARGE_IN_ENABLED

    # Voice monitoring settings (M5.3)
    voice_monitoring_enabled: bool = DEFAULT_VOICE_MONITORING_ENABLED
    voice_monitoring_chunk_size: int = DEFAULT_VOICE_MONITORING_CHUNK_SIZE

    # Voice wake-word settings (M5.5)
    voice_japanese_wake_word_enabled: bool = DEFAULT_VOICE_JAPANESE_WAKE_WORD_ENABLED
    voice_wake_word_engine: str = DEFAULT_VOICE_WAKE_WORD_ENGINE

    @classmethod
    def from_env(
        cls,
        ollama_base_url: str | None = None,
        model_name: str | None = None,
        request_timeout_seconds: float | None = None,
        system_prompt: str | None = None,
        max_context_messages: int | None = None,
        max_memory_retrieval: int | None = None,
        max_context_characters: int | None = None,
        unload_on_exit: bool | None = None,
        tavily_api_key: str | None = None,
        endless_search_key: str | None = None,
        search_timeout_seconds: float | None = None,
        max_search_results: int | None = None,
        voice_enabled: bool | None = None,
        voice_sample_rate: int | None = None,
        voice_channels: int | None = None,
        voice_max_recording_seconds: float | None = None,
        voice_min_recording_seconds: float | None = None,
        voice_input_device: str | int | None = None,
        voice_output_device: str | int | None = None,
        voice_stt_enabled: bool | None = None,
        voice_stt_model: str | None = None,
        voice_stt_model_dir: str | None = None,
        voice_stt_language: str | None = None,
        voice_stt_cpu_threads: int | None = None,
        voice_stt_timeout_seconds: float | None = None,
        voice_tts_enabled: bool | None = None,
        voice_tts_engine: str | None = None,
        voice_tts_speaker_id: int | None = None,
        voice_tts_dir: str | None = None,
        voice_tts_speed: float | None = None,
        voice_tts_volume: float | None = None,
        voice_conversation_enabled: bool | None = None,
        voice_auto_speak: bool | None = None,
        voice_response_language: str | None = None,
        voice_barge_in_enabled: bool | None = None,
        voice_monitoring_enabled: bool | None = None,
        voice_monitoring_chunk_size: int | None = None,
        voice_japanese_wake_word_enabled: bool | None = None,
        voice_wake_word_engine: str | None = None,
    ) -> "Settings":
        """Resolve settings with precedence: Explicit args > Environment variables > Defaults.

        Supported environment variables:
            - AMANE_OLLAMA_URL / AMANE_OLLAMA_BASE_URL: Base URL for Ollama service.
            - AMANE_MODEL: Model name to use.
            - AMANE_TIMEOUT / AMANE_REQUEST_TIMEOUT: Request timeout in seconds.
            - AMANE_SYSTEM_PROMPT: Centralized system prompt instructions.
            - AMANE_MAX_CONTEXT_MESSAGES: Maximum conversation messages to retain in context (counts messages, not tokens).
            - AMANE_MAX_MEMORY_RETRIEVAL: Maximum memories to retrieve into context per request (must be positive integer).
            - AMANE_MAX_CONTEXT_CHARACTERS: Maximum character length of assembled context (must be positive integer).
            - AMANE_UNLOAD_ON_EXIT: Request Ollama model unload when CLI session terminates (default: false).
            - AMANE_TAVILY_API_KEY: Optional API key for Tavily Search (primary search provider).
            - AMANE_ENDLESS_SEARCH_KEY: Optional API key for Endless Search (fallback search provider).
            - AMANE_SEARCH_TIMEOUT: Search request timeout in seconds (default: 10.0).
            - AMANE_MAX_SEARCH_RESULTS: Maximum search results to retrieve (default: 5).
            - AMANE_VOICE_ENABLED: Enable or disable voice audio features (default: true).
            - AMANE_VOICE_SAMPLE_RATE: Audio sampling rate in Hz (default: 16000).
            - AMANE_VOICE_CHANNELS: Audio channel count (default: 1).
            - AMANE_VOICE_MAX_RECORDING_SECONDS: Maximum audio recording duration (default: 30.0).
            - AMANE_VOICE_MIN_RECORDING_SECONDS: Minimum recording duration before rejection (default: 0.3).
            - AMANE_VOICE_INPUT_DEVICE: Audio input device ID or name prefix.
            - AMANE_VOICE_OUTPUT_DEVICE: Audio output device ID or name prefix.
            - AMANE_VOICE_STT_ENABLED: Enable or disable STT transcription (default: true).
            - AMANE_VOICE_STT_MODEL: whisper.cpp model identifier (default: ggml-base).
            - AMANE_VOICE_STT_MODEL_DIR: Custom directory storing whisper.cpp models.
            - AMANE_VOICE_STT_LANGUAGE: Spoken language code (default: auto).
            - AMANE_VOICE_STT_CPU_THREADS: CPU thread count for STT inference (Linux: up to 8 available CPUs, Windows: 6).
            - AMANE_VOICE_STT_TIMEOUT_SECONDS: STT inference timeout in seconds (default: 30.0).
            - AMANE_VOICE_TTS_ENABLED: Enable or disable TTS speech synthesis (default: true).
            - AMANE_VOICE_TTS_ENGINE: TTS synthesis engine (default: voicevox).
            - AMANE_VOICE_TTS_SPEAKER_ID: Default VOICEVOX style ID (default: 14 - 冥鳴ひまり).
            - AMANE_VOICE_TTS_DIR: Custom directory storing VOICEVOX runtime and model assets.
            - AMANE_VOICE_TTS_SPEED: Speech synthesis speed scale (default: 1.0).
            - AMANE_VOICE_TTS_VOLUME: Speech synthesis volume scale (default: 1.0).
            - AMANE_VOICE_CONVERSATION_ENABLED: Enable or disable conversational voice loop (default: true).
            - AMANE_VOICE_AUTO_SPEAK: Automatically speak assistant responses in voice mode (default: true).
            - AMANE_VOICE_RESPONSE_LANGUAGE: Desired spoken response language code or 'auto' (default: auto).
            - AMANE_VOICE_BARGE_IN_ENABLED: Enable supervised audio interruption / barge-in (default: true).
            - AMANE_VOICE_MONITORING_ENABLED: Enable continuous microphone monitoring (default: false).
            - AMANE_VOICE_MONITORING_CHUNK_SIZE: Audio chunk size in samples (default: 512).
        """
        # 1. Base URL
        if ollama_base_url is None:
            env_url = os.environ.get("AMANE_OLLAMA_URL") or os.environ.get("AMANE_OLLAMA_BASE_URL")
            if env_url is not None and env_url.strip():
                ollama_base_url = env_url.strip()
            else:
                ollama_base_url = DEFAULT_OLLAMA_BASE_URL

        # 2. Model name
        if model_name is None:
            env_model = os.environ.get("AMANE_MODEL")
            if env_model is not None and env_model.strip():
                model_name = env_model.strip()
            else:
                model_name = DEFAULT_MODEL_NAME

        # 3. Timeout
        if request_timeout_seconds is None:
            env_timeout = os.environ.get("AMANE_TIMEOUT") or os.environ.get("AMANE_REQUEST_TIMEOUT")
            if env_timeout is not None and env_timeout.strip():
                try:
                    request_timeout_seconds = float(env_timeout.strip())
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_TIMEOUT environment variable: '{env_timeout}'. Must be a positive number."
                    )
            else:
                request_timeout_seconds = DEFAULT_TIMEOUT_SECONDS

        # 4. System prompt
        if system_prompt is None:
            env_prompt = os.environ.get("AMANE_SYSTEM_PROMPT")
            if env_prompt is not None and env_prompt.strip():
                system_prompt = env_prompt
            else:
                system_prompt = DEFAULT_SYSTEM_PROMPT

        # 5. Max context messages
        if max_context_messages is None:
            env_max_messages = os.environ.get("AMANE_MAX_CONTEXT_MESSAGES")
            if env_max_messages is not None and env_max_messages.strip():
                try:
                    val = int(env_max_messages.strip())
                    if val <= 0:
                        raise ValueError()
                    max_context_messages = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_CONTEXT_MESSAGES environment variable: '{env_max_messages}'. "
                        "Must be a positive integer."
                    )
            else:
                max_context_messages = DEFAULT_MAX_CONTEXT_MESSAGES

        # 6. Max memory retrieval
        if max_memory_retrieval is None:
            env_max_mem = os.environ.get("AMANE_MAX_MEMORY_RETRIEVAL")
            if env_max_mem is not None and env_max_mem.strip():
                try:
                    val = int(env_max_mem.strip())
                    if val <= 0:
                        raise ValueError()
                    max_memory_retrieval = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_MEMORY_RETRIEVAL environment variable: '{env_max_mem}'. "
                        "Must be a positive integer."
                    )
            else:
                max_memory_retrieval = DEFAULT_MAX_MEMORY_RETRIEVAL

        # 7. Max context characters
        if max_context_characters is None:
            env_max_chars = os.environ.get("AMANE_MAX_CONTEXT_CHARACTERS")
            if env_max_chars is not None and env_max_chars.strip():
                try:
                    val = int(env_max_chars.strip())
                    if val <= 0:
                        raise ValueError()
                    max_context_characters = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_CONTEXT_CHARACTERS environment variable: '{env_max_chars}'. "
                        "Must be a positive integer."
                    )
            else:
                max_context_characters = DEFAULT_MAX_CONTEXT_CHARACTERS

        # 8. Unload on exit
        if unload_on_exit is None:
            env_unload = os.environ.get("AMANE_UNLOAD_ON_EXIT")
            if env_unload is not None and env_unload.strip():
                val_clean = env_unload.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    unload_on_exit = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    unload_on_exit = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_UNLOAD_ON_EXIT environment variable: '{env_unload}'. "
                        "Must be a boolean value (e.g. 'true' or 'false')."
                    )
            else:
                unload_on_exit = DEFAULT_UNLOAD_ON_EXIT

        # 9. Tavily Search API key
        if tavily_api_key is None:
            env_tavily_key = os.environ.get("AMANE_TAVILY_API_KEY")
            if env_tavily_key is not None and env_tavily_key.strip():
                tavily_api_key = env_tavily_key.strip()
            else:
                tavily_api_key = None
        else:
            if isinstance(tavily_api_key, str):
                tavily_api_key = tavily_api_key.strip() or None

        # 10. Endless Search API key
        if endless_search_key is None:
            env_endless_key = os.environ.get("AMANE_ENDLESS_SEARCH_KEY")
            if env_endless_key is not None and env_endless_key.strip():
                endless_search_key = env_endless_key.strip()
            else:
                endless_search_key = None
        else:
            if isinstance(endless_search_key, str):
                endless_search_key = endless_search_key.strip() or None

        # 11. Search timeout
        if search_timeout_seconds is None:
            env_search_timeout = os.environ.get("AMANE_SEARCH_TIMEOUT")
            if env_search_timeout is not None and env_search_timeout.strip():
                try:
                    val = float(env_search_timeout.strip())
                    if val <= 0 or math.isnan(val) or math.isinf(val):
                        raise ValueError()
                    search_timeout_seconds = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_SEARCH_TIMEOUT environment variable: '{env_search_timeout}'. Must be a positive number."
                    )
            else:
                search_timeout_seconds = DEFAULT_SEARCH_TIMEOUT_SECONDS

        # 12. Max search results
        if max_search_results is None:
            env_max_results = os.environ.get("AMANE_MAX_SEARCH_RESULTS")
            if env_max_results is not None and env_max_results.strip():
                try:
                    val = int(env_max_results.strip())
                    if val <= 0:
                        raise ValueError()
                    max_search_results = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_MAX_SEARCH_RESULTS environment variable: '{env_max_results}'. Must be a positive integer."
                    )
            else:
                max_search_results = DEFAULT_MAX_SEARCH_RESULTS

        # 13. Voice enabled
        if voice_enabled is None:
            env_voice = os.environ.get("AMANE_VOICE_ENABLED")
            if env_voice is not None and env_voice.strip():
                val_clean = env_voice.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_ENABLED environment variable: '{env_voice}'. Must be a boolean value."
                    )
            else:
                voice_enabled = DEFAULT_VOICE_ENABLED

        # 14. Voice sample rate
        if voice_sample_rate is None:
            env_sr = os.environ.get("AMANE_VOICE_SAMPLE_RATE")
            if env_sr is not None and env_sr.strip():
                try:
                    val = int(env_sr.strip())
                    voice_sample_rate = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_SAMPLE_RATE environment variable: '{env_sr}'. Must be an integer."
                    )
            else:
                voice_sample_rate = DEFAULT_VOICE_SAMPLE_RATE

        # 15. Voice channels
        if voice_channels is None:
            env_ch = os.environ.get("AMANE_VOICE_CHANNELS")
            if env_ch is not None and env_ch.strip():
                try:
                    val = int(env_ch.strip())
                    voice_channels = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_CHANNELS environment variable: '{env_ch}'. Must be 1 or 2."
                    )
            else:
                voice_channels = DEFAULT_VOICE_CHANNELS

        # 16. Voice max recording seconds
        if voice_max_recording_seconds is None:
            env_max_rec = os.environ.get("AMANE_VOICE_MAX_RECORDING_SECONDS")
            if env_max_rec is not None and env_max_rec.strip():
                try:
                    val = float(env_max_rec.strip())
                    voice_max_recording_seconds = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_MAX_RECORDING_SECONDS environment variable: '{env_max_rec}'. Must be a positive number."
                    )
            else:
                voice_max_recording_seconds = DEFAULT_VOICE_MAX_RECORDING_SECONDS

        # 17. Voice min recording seconds
        if voice_min_recording_seconds is None:
            env_min_rec = os.environ.get("AMANE_VOICE_MIN_RECORDING_SECONDS")
            if env_min_rec is not None and env_min_rec.strip():
                try:
                    val = float(env_min_rec.strip())
                    voice_min_recording_seconds = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_MIN_RECORDING_SECONDS environment variable: '{env_min_rec}'. Must be a positive number."
                    )
            else:
                voice_min_recording_seconds = DEFAULT_VOICE_MIN_RECORDING_SECONDS

        # 18. Voice input device
        if voice_input_device is None:
            env_in_dev = os.environ.get("AMANE_VOICE_INPUT_DEVICE")
            if env_in_dev is not None and env_in_dev.strip():
                val_str = env_in_dev.strip()
                voice_input_device = int(val_str) if val_str.isdigit() else val_str
            else:
                voice_input_device = DEFAULT_VOICE_INPUT_DEVICE

        # 19. Voice output device
        if voice_output_device is None:
            env_out_dev = os.environ.get("AMANE_VOICE_OUTPUT_DEVICE")
            if env_out_dev is not None and env_out_dev.strip():
                val_str = env_out_dev.strip()
                voice_output_device = int(val_str) if val_str.isdigit() else val_str
            else:
                voice_output_device = DEFAULT_VOICE_OUTPUT_DEVICE

        # 20. Voice STT enabled
        if voice_stt_enabled is None:
            env_stt_en = os.environ.get("AMANE_VOICE_STT_ENABLED")
            if env_stt_en is not None and env_stt_en.strip():
                val_clean = env_stt_en.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_stt_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_stt_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_STT_ENABLED environment variable: '{env_stt_en}'. Must be a boolean value."
                    )
            else:
                voice_stt_enabled = DEFAULT_VOICE_STT_ENABLED

        # 21. Voice STT model
        if voice_stt_model is None:
            env_stt_model = os.environ.get("AMANE_VOICE_STT_MODEL")
            if env_stt_model is not None and env_stt_model.strip():
                voice_stt_model = env_stt_model.strip()
            else:
                voice_stt_model = DEFAULT_VOICE_STT_MODEL

        # 22. Voice STT model dir
        if voice_stt_model_dir is None:
            env_stt_dir = os.environ.get("AMANE_VOICE_STT_MODEL_DIR")
            if env_stt_dir is not None and env_stt_dir.strip():
                voice_stt_model_dir = env_stt_dir.strip()
            else:
                voice_stt_model_dir = DEFAULT_VOICE_STT_MODEL_DIR

        # 23. Voice STT language
        if voice_stt_language is None:
            env_stt_lang = os.environ.get("AMANE_VOICE_STT_LANGUAGE")
            if env_stt_lang is not None and env_stt_lang.strip():
                voice_stt_language = env_stt_lang.strip()
            else:
                voice_stt_language = DEFAULT_VOICE_STT_LANGUAGE

        # 24. Voice STT CPU threads
        if voice_stt_cpu_threads is None:
            env_stt_threads = os.environ.get("AMANE_VOICE_STT_CPU_THREADS")
            if env_stt_threads is not None and env_stt_threads.strip():
                try:
                    val = int(env_stt_threads.strip())
                    if val <= 0:
                        raise ValueError()
                    voice_stt_cpu_threads = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_STT_CPU_THREADS environment variable: '{env_stt_threads}'. Must be a positive integer."
                    )
            else:
                voice_stt_cpu_threads = DEFAULT_VOICE_STT_CPU_THREADS

        # 25. Voice STT timeout seconds
        if voice_stt_timeout_seconds is None:
            env_stt_timeout = os.environ.get("AMANE_VOICE_STT_TIMEOUT_SECONDS")
            if env_stt_timeout is not None and env_stt_timeout.strip():
                try:
                    val = float(env_stt_timeout.strip())
                    if val <= 0 or math.isnan(val) or math.isinf(val):
                        raise ValueError()
                    voice_stt_timeout_seconds = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_STT_TIMEOUT_SECONDS environment variable: '{env_stt_timeout}'. Must be a positive number."
                    )
            else:
                voice_stt_timeout_seconds = DEFAULT_VOICE_STT_TIMEOUT_SECONDS

        # 26. Voice TTS enabled
        if voice_tts_enabled is None:
            env_tts_en = os.environ.get("AMANE_VOICE_TTS_ENABLED")
            if env_tts_en is not None and env_tts_en.strip():
                val_clean = env_tts_en.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_tts_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_tts_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_TTS_ENABLED environment variable: '{env_tts_en}'. Must be a boolean value."
                    )
            else:
                voice_tts_enabled = DEFAULT_VOICE_TTS_ENABLED

        # 27. Voice TTS engine
        if voice_tts_engine is None:
            env_tts_engine = os.environ.get("AMANE_VOICE_TTS_ENGINE")
            if env_tts_engine is not None and env_tts_engine.strip():
                voice_tts_engine = env_tts_engine.strip().lower()
            else:
                voice_tts_engine = DEFAULT_VOICE_TTS_ENGINE

        # 28. Voice TTS speaker ID
        if voice_tts_speaker_id is None:
            env_tts_spk = os.environ.get("AMANE_VOICE_TTS_SPEAKER_ID")
            if env_tts_spk is not None and env_tts_spk.strip():
                try:
                    val = int(env_tts_spk.strip())
                    if val < 0:
                        raise ValueError()
                    voice_tts_speaker_id = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_TTS_SPEAKER_ID environment variable: '{env_tts_spk}'. Must be a non-negative integer."
                    )
            else:
                voice_tts_speaker_id = DEFAULT_VOICE_TTS_SPEAKER_ID

        # 29. Voice TTS dir
        if voice_tts_dir is None:
            env_tts_dir = os.environ.get("AMANE_VOICE_TTS_DIR")
            if env_tts_dir is not None and env_tts_dir.strip():
                voice_tts_dir = env_tts_dir.strip()
            else:
                voice_tts_dir = DEFAULT_VOICE_TTS_DIR

        # 30. Voice TTS speed
        if voice_tts_speed is None:
            env_tts_speed = os.environ.get("AMANE_VOICE_TTS_SPEED")
            if env_tts_speed is not None and env_tts_speed.strip():
                try:
                    val = float(env_tts_speed.strip())
                    if val <= 0 or math.isnan(val) or math.isinf(val):
                        raise ValueError()
                    voice_tts_speed = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_TTS_SPEED environment variable: '{env_tts_speed}'. Must be a positive number."
                    )
            else:
                voice_tts_speed = DEFAULT_VOICE_TTS_SPEED

        # 31. Voice TTS volume
        if voice_tts_volume is None:
            env_tts_vol = os.environ.get("AMANE_VOICE_TTS_VOLUME")
            if env_tts_vol is not None and env_tts_vol.strip():
                try:
                    val = float(env_tts_vol.strip())
                    if val <= 0 or math.isnan(val) or math.isinf(val):
                        raise ValueError()
                    voice_tts_volume = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_TTS_VOLUME environment variable: '{env_tts_vol}'. Must be a positive number."
                    )
            else:
                voice_tts_volume = DEFAULT_VOICE_TTS_VOLUME

        # 32. Voice conversation enabled
        if voice_conversation_enabled is None:
            env_conv_en = os.environ.get("AMANE_VOICE_CONVERSATION_ENABLED")
            if env_conv_en is not None and env_conv_en.strip():
                val_clean = env_conv_en.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_conversation_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_conversation_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_CONVERSATION_ENABLED environment variable: '{env_conv_en}'. Must be a boolean value."
                    )
            else:
                voice_conversation_enabled = DEFAULT_VOICE_CONVERSATION_ENABLED

        # 33. Voice auto speak
        if voice_auto_speak is None:
            env_auto_spk = os.environ.get("AMANE_VOICE_AUTO_SPEAK")
            if env_auto_spk is not None and env_auto_spk.strip():
                val_clean = env_auto_spk.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_auto_speak = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_auto_speak = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_AUTO_SPEAK environment variable: '{env_auto_spk}'. Must be a boolean value."
                    )
            else:
                voice_auto_speak = DEFAULT_VOICE_AUTO_SPEAK

        # 34. Voice response language
        if voice_response_language is None:
            env_resp_lang = os.environ.get("AMANE_VOICE_RESPONSE_LANGUAGE")
            if env_resp_lang is not None and env_resp_lang.strip():
                voice_response_language = env_resp_lang.strip()
            else:
                voice_response_language = DEFAULT_VOICE_RESPONSE_LANGUAGE

        # 35. Voice barge-in enabled
        if voice_barge_in_enabled is None:
            env_barge = os.environ.get("AMANE_VOICE_BARGE_IN_ENABLED")
            if env_barge is not None and env_barge.strip():
                val_clean = env_barge.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_barge_in_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_barge_in_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_BARGE_IN_ENABLED environment variable: '{env_barge}'. Must be a boolean value."
                    )
            else:
                voice_barge_in_enabled = DEFAULT_VOICE_BARGE_IN_ENABLED

        # 36. Voice monitoring enabled
        if voice_monitoring_enabled is None:
            env_mon_en = os.environ.get("AMANE_VOICE_MONITORING_ENABLED")
            if env_mon_en is not None and env_mon_en.strip():
                val_clean = env_mon_en.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_monitoring_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_monitoring_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_MONITORING_ENABLED environment variable: '{env_mon_en}'. Must be a boolean value."
                    )
            else:
                voice_monitoring_enabled = DEFAULT_VOICE_MONITORING_ENABLED

        # 37. Voice monitoring chunk size
        if voice_monitoring_chunk_size is None:
            env_chunk = os.environ.get("AMANE_VOICE_MONITORING_CHUNK_SIZE")
            if env_chunk is not None and env_chunk.strip():
                try:
                    val = int(env_chunk.strip())
                    if val <= 0:
                        raise ValueError()
                    voice_monitoring_chunk_size = val
                except ValueError:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_MONITORING_CHUNK_SIZE environment variable: '{env_chunk}'. Must be a positive integer."
                    )
            else:
                voice_monitoring_chunk_size = DEFAULT_VOICE_MONITORING_CHUNK_SIZE

        # 38. Voice Japanese wake word enabled
        if voice_japanese_wake_word_enabled is None:
            env_jp_ww = os.environ.get("AMANE_VOICE_JAPANESE_WAKE_WORD_ENABLED")
            if env_jp_ww is not None and env_jp_ww.strip():
                val_clean = env_jp_ww.strip().lower()
                if val_clean in ("true", "1", "yes", "t", "y"):
                    voice_japanese_wake_word_enabled = True
                elif val_clean in ("false", "0", "no", "f", "n"):
                    voice_japanese_wake_word_enabled = False
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_JAPANESE_WAKE_WORD_ENABLED environment variable: '{env_jp_ww}'. Must be a boolean value."
                    )
            else:
                voice_japanese_wake_word_enabled = DEFAULT_VOICE_JAPANESE_WAKE_WORD_ENABLED

        # 39. Voice wake word engine
        if voice_wake_word_engine is None:
            env_engine = os.environ.get("AMANE_VOICE_WAKE_WORD_ENGINE")
            if env_engine is not None and env_engine.strip():
                val_clean = env_engine.strip().lower()
                if val_clean in ("sherpa", "reazonspeech"):
                    voice_wake_word_engine = val_clean
                else:
                    raise ConfigurationError(
                        f"Invalid AMANE_VOICE_WAKE_WORD_ENGINE environment variable: '{env_engine}'. Must be 'sherpa' or 'reazonspeech'."
                    )
            else:
                voice_wake_word_engine = DEFAULT_VOICE_WAKE_WORD_ENGINE

        return cls(
            ollama_base_url=ollama_base_url,
            model_name=model_name,
            request_timeout_seconds=request_timeout_seconds,
            system_prompt=system_prompt,
            max_context_messages=max_context_messages,
            max_memory_retrieval=max_memory_retrieval,
            max_context_characters=max_context_characters,
            unload_on_exit=unload_on_exit,
            tavily_api_key=tavily_api_key,
            endless_search_key=endless_search_key,
            agent_file_roots=tuple(root.strip() for root in os.environ.get("AMANE_AGENT_FILE_ROOTS", "").split(";") if root.strip()),
            search_timeout_seconds=search_timeout_seconds,
            max_search_results=max_search_results,
            voice_enabled=voice_enabled,
            voice_sample_rate=voice_sample_rate,
            voice_channels=voice_channels,
            voice_max_recording_seconds=voice_max_recording_seconds,
            voice_min_recording_seconds=voice_min_recording_seconds,
            voice_input_device=voice_input_device,
            voice_output_device=voice_output_device,
            voice_stt_enabled=voice_stt_enabled,
            voice_stt_model=voice_stt_model,
            voice_stt_model_dir=voice_stt_model_dir,
            voice_stt_language=voice_stt_language,
            voice_stt_cpu_threads=voice_stt_cpu_threads,
            voice_stt_timeout_seconds=voice_stt_timeout_seconds,
            voice_tts_enabled=voice_tts_enabled,
            voice_tts_engine=voice_tts_engine,
            voice_tts_speaker_id=voice_tts_speaker_id,
            voice_tts_dir=voice_tts_dir,
            voice_tts_speed=voice_tts_speed,
            voice_tts_volume=voice_tts_volume,
            voice_conversation_enabled=voice_conversation_enabled,
            voice_auto_speak=voice_auto_speak,
            voice_response_language=voice_response_language,
            voice_barge_in_enabled=voice_barge_in_enabled,
            voice_monitoring_enabled=voice_monitoring_enabled,
            voice_monitoring_chunk_size=voice_monitoring_chunk_size,
            voice_japanese_wake_word_enabled=voice_japanese_wake_word_enabled,
            voice_wake_word_engine=voice_wake_word_engine,
        )

    def __post_init__(self) -> None:
        """Validate configuration settings."""
        # Validate model_name
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ConfigurationError("Model name must be a non-empty string.")

        # Validate ollama_base_url
        if not isinstance(self.ollama_base_url, str) or not self.ollama_base_url.strip():
            raise ConfigurationError("Invalid Ollama base URL: must be a non-empty string.")

        parsed = urlsplit(self.ollama_base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ConfigurationError(
                f"Invalid Ollama base URL '{self.ollama_base_url}': URL must include http:// or https:// and a valid host."
            )

        # Validate request_timeout_seconds
        try:
            timeout_val = float(self.request_timeout_seconds)
            if timeout_val <= 0 or math.isnan(timeout_val) or math.isinf(timeout_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Request timeout must be a positive number, got '{self.request_timeout_seconds}'."
            )

        # Validate system_prompt
        if not isinstance(self.system_prompt, str):
            raise ConfigurationError("System prompt must be a string.")

        # Validate max_context_messages (counts individual messages, not tokens)
        if (
            not isinstance(self.max_context_messages, int)
            or isinstance(self.max_context_messages, bool)
            or self.max_context_messages <= 0
        ):
            raise ConfigurationError(
                f"Max context messages must be a positive integer, got '{self.max_context_messages}'."
            )

        # Validate max_memory_retrieval
        if (
            not isinstance(self.max_memory_retrieval, int)
            or isinstance(self.max_memory_retrieval, bool)
            or self.max_memory_retrieval <= 0
        ):
            raise ConfigurationError(
                f"Max memory retrieval must be a positive integer, got '{self.max_memory_retrieval}'."
            )

        # Validate max_context_characters
        if (
            not isinstance(self.max_context_characters, int)
            or isinstance(self.max_context_characters, bool)
            or self.max_context_characters <= 0
        ):
            raise ConfigurationError(
                f"Max context characters must be a positive integer, got '{self.max_context_characters}'."
            )

        # Validate unload_on_exit
        if not isinstance(self.unload_on_exit, bool):
            raise ConfigurationError(
                f"Unload on exit must be a boolean, got '{self.unload_on_exit}'."
            )

        # Validate tavily_api_key
        if self.tavily_api_key is not None:
            if not isinstance(self.tavily_api_key, str):
                raise ConfigurationError("Tavily API key must be a string or None.")
            cleaned_tavily_key = self.tavily_api_key.strip()
            object.__setattr__(self, "tavily_api_key", cleaned_tavily_key if cleaned_tavily_key else None)

        # Validate endless_search_key
        if self.endless_search_key is not None:
            if not isinstance(self.endless_search_key, str):
                raise ConfigurationError("Endless Search API key must be a string or None.")
            cleaned_endless_key = self.endless_search_key.strip()
            object.__setattr__(self, "endless_search_key", cleaned_endless_key if cleaned_endless_key else None)

        # Validate search_timeout_seconds
        try:
            search_timeout_val = float(self.search_timeout_seconds)
            if search_timeout_val <= 0 or math.isnan(search_timeout_val) or math.isinf(search_timeout_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Search request timeout must be a positive number, got '{self.search_timeout_seconds}'."
            )

        # Validate max_search_results
        if (
            not isinstance(self.max_search_results, int)
            or isinstance(self.max_search_results, bool)
            or self.max_search_results <= 0
        ):
            raise ConfigurationError(
                f"Max search results must be a positive integer, got '{self.max_search_results}'."
            )

        # Validate voice_enabled
        if not isinstance(self.voice_enabled, bool):
            raise ConfigurationError(
                f"Voice enabled must be a boolean, got '{self.voice_enabled}'."
            )

        # Validate voice_sample_rate
        if (
            not isinstance(self.voice_sample_rate, int)
            or isinstance(self.voice_sample_rate, bool)
            or self.voice_sample_rate < 8000
            or self.voice_sample_rate > 48000
        ):
            raise ConfigurationError(
                f"Voice sample rate must be an integer between 8000 and 48000 Hz, got '{self.voice_sample_rate}'."
            )

        # Validate voice_channels
        if (
            not isinstance(self.voice_channels, int)
            or isinstance(self.voice_channels, bool)
            or self.voice_channels not in (1, 2)
        ):
            raise ConfigurationError(
                f"Voice channels must be 1 or 2, got '{self.voice_channels}'."
            )

        # Validate voice_max_recording_seconds
        try:
            max_rec_val = float(self.voice_max_recording_seconds)
            if max_rec_val <= 0 or math.isnan(max_rec_val) or math.isinf(max_rec_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Voice max recording seconds must be a positive number, got '{self.voice_max_recording_seconds}'."
            )

        # Validate voice_min_recording_seconds
        try:
            min_rec_val = float(self.voice_min_recording_seconds)
            if min_rec_val <= 0 or math.isnan(min_rec_val) or math.isinf(min_rec_val):
                raise ValueError()
            if min_rec_val >= max_rec_val:
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Voice min recording seconds must be a positive number less than max recording seconds ({max_rec_val}), got '{self.voice_min_recording_seconds}'."
            )

        # Validate voice_stt_enabled
        if not isinstance(self.voice_stt_enabled, bool):
            raise ConfigurationError(
                f"Voice STT enabled must be a boolean, got '{self.voice_stt_enabled}'."
            )

        # Validate voice_stt_model
        if not isinstance(self.voice_stt_model, str) or not self.voice_stt_model.strip():
            raise ConfigurationError("Voice STT model must be a non-empty string.")

        # Validate voice_stt_language
        if not isinstance(self.voice_stt_language, str) or not self.voice_stt_language.strip():
            raise ConfigurationError("Voice STT language must be a non-empty string.")

        # Validate voice_stt_cpu_threads
        if (
            not isinstance(self.voice_stt_cpu_threads, int)
            or isinstance(self.voice_stt_cpu_threads, bool)
            or self.voice_stt_cpu_threads <= 0
        ):
            raise ConfigurationError(
                f"Voice STT CPU threads must be a positive integer, got '{self.voice_stt_cpu_threads}'."
            )

        # Validate voice_stt_timeout_seconds
        try:
            stt_timeout_val = float(self.voice_stt_timeout_seconds)
            if stt_timeout_val <= 0 or math.isnan(stt_timeout_val) or math.isinf(stt_timeout_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Voice STT timeout seconds must be a positive number, got '{self.voice_stt_timeout_seconds}'."
            )

        # Validate voice_tts_enabled
        if not isinstance(self.voice_tts_enabled, bool):
            raise ConfigurationError(
                f"Voice TTS enabled must be a boolean, got '{self.voice_tts_enabled}'."
            )

        # Validate voice_tts_engine
        if not isinstance(self.voice_tts_engine, str) or not self.voice_tts_engine.strip():
            raise ConfigurationError("Voice TTS engine must be a non-empty string.")

        # Validate voice_tts_speaker_id
        if (
            not isinstance(self.voice_tts_speaker_id, int)
            or isinstance(self.voice_tts_speaker_id, bool)
            or self.voice_tts_speaker_id < 0
        ):
            raise ConfigurationError(
                f"Voice TTS speaker ID must be a non-negative integer, got '{self.voice_tts_speaker_id}'."
            )

        # Validate voice_tts_speed
        try:
            tts_speed_val = float(self.voice_tts_speed)
            if tts_speed_val < 0.5 or tts_speed_val > 2.0 or math.isnan(tts_speed_val) or math.isinf(tts_speed_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Voice TTS speed must be a number between 0.5 and 2.0, got '{self.voice_tts_speed}'."
            )

        # Validate voice_tts_volume
        try:
            tts_vol_val = float(self.voice_tts_volume)
            if tts_vol_val < 0.1 or tts_vol_val > 2.0 or math.isnan(tts_vol_val) or math.isinf(tts_vol_val):
                raise ValueError()
        except (TypeError, ValueError):
            raise ConfigurationError(
                f"Voice TTS volume must be a number between 0.1 and 2.0, got '{self.voice_tts_volume}'."
            )

        # Validate voice_conversation_enabled
        if not isinstance(self.voice_conversation_enabled, bool):
            raise ConfigurationError(
                f"Voice conversation enabled must be a boolean, got '{self.voice_conversation_enabled}'."
            )

        # Validate voice_auto_speak
        if not isinstance(self.voice_auto_speak, bool):
            raise ConfigurationError(
                f"Voice auto speak must be a boolean, got '{self.voice_auto_speak}'."
            )

        # Validate voice_response_language
        if not isinstance(self.voice_response_language, str) or not self.voice_response_language.strip():
            raise ConfigurationError("Voice response language must be a non-empty string.")

        # Validate voice_barge_in_enabled
        if not isinstance(self.voice_barge_in_enabled, bool):
            raise ConfigurationError(
                f"Voice barge-in enabled must be a boolean, got '{self.voice_barge_in_enabled}'."
            )

        # Validate voice_monitoring_enabled
        if not isinstance(self.voice_monitoring_enabled, bool):
            raise ConfigurationError(
                f"Voice monitoring enabled must be a boolean, got '{self.voice_monitoring_enabled}'."
            )

        # Validate voice_monitoring_chunk_size
        if (
            not isinstance(self.voice_monitoring_chunk_size, int)
            or isinstance(self.voice_monitoring_chunk_size, bool)
            or self.voice_monitoring_chunk_size <= 0
        ):
            raise ConfigurationError(
                f"Voice monitoring chunk size must be a positive integer, got '{self.voice_monitoring_chunk_size}'."
            )

        # Validate voice_japanese_wake_word_enabled
        if not isinstance(self.voice_japanese_wake_word_enabled, bool):
            raise ConfigurationError(
                f"Voice Japanese wake word enabled must be a boolean, got '{self.voice_japanese_wake_word_enabled}'."
            )

        # Validate voice_wake_word_engine
        if not isinstance(self.voice_wake_word_engine, str) or self.voice_wake_word_engine.lower() not in ("sherpa", "reazonspeech"):
            raise ConfigurationError(
                f"Voice wake word engine must be 'sherpa' or 'reazonspeech', got '{self.voice_wake_word_engine}'."
            )
