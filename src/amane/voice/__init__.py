"""Amane local-first voice intelligence package."""

from amane.voice.linux_audio import configure_host_audio
configure_host_audio()

from amane.voice.audio_buffer import AudioBuffer, AudioBufferOverflowError
from amane.voice.audio_format import (
    DEFAULT_CHANNELS,
    DEFAULT_DTYPE,
    DEFAULT_SAMPLE_RATE,
    AudioFormat,
    AudioFormatError,
    calculate_duration_seconds,
    ensure_float32,
    ensure_mono,
    validate_channels,
    validate_sample_rate,
)
from amane.voice.audio_input import AudioInput, AudioInputError, StreamAlreadyActiveError
from amane.voice.audio_output import AudioOutput, AudioOutputError
from amane.voice.cli_mode import run_voice_mode
from amane.voice.conversation_controller import (
    ConversationCallable,
    VoiceConversationController,
)
from amane.voice.conversation_state import (
    ALLOWED_TRANSITIONS,
    InvalidStateTransitionError,
    VoiceConversationState,
    VoiceStateMachine,
)
from amane.voice.conversation_turn import VoiceTurn
from amane.voice.device_manager import (
    AudioDeviceError,
    AudioDeviceInfo,
    AudioDeviceManager,
    DeviceNotFoundError,
    DeviceUnavailableError,
)
from amane.voice.japanese_normalizer import (
    JapaneseSpeechNormalizer,
    normalize_japanese_speech_text,
)
from amane.voice.kws_model_manager import (
    DEFAULT_KWS_MODEL_NAME,
    KNOWN_KWS_MODELS,
    KWSModelCorruptError,
    KWSModelDownloadError,
    KWSModelError,
    KWSModelManager,
    KWSModelNotFoundError,
    KWSModelPaths,
)
from amane.voice.language_detector import (
    detect_primary_language,
    has_japanese_text,
    is_synthesizable_by_voicevox,
)
from amane.voice.microphone_monitoring_service import (
    DEFAULT_HANGOVER_CHUNKS,
    DEFAULT_MONITORING_CHUNK_SIZE,
    DEFAULT_MONITORING_QUEUE_SIZE,
    DEFAULT_MONITORING_SAMPLE_RATE,
    DEFAULT_PRE_SPEECH_CHUNKS,
    MicrophoneMonitoringService,
    MonitoringAlreadyActiveError,
    MonitoringDeviceError,
    MonitoringError,
    MonitoringState,
)
from amane.voice.session_manager import (
    AudioSessionState,
    AudioTooShortError,
    InvalidSessionStateError,
    VoiceSessionError,
    VoiceSessionManager,
)
from amane.voice.stt_model_manager import (
    DEFAULT_MODEL_NAME,
    KNOWN_MODELS,
    ModelCorruptError,
    ModelDownloadError,
    ModelNotFoundError,
    STTModelError,
    STTModelManager,
    get_default_models_dir,
)
from amane.voice.stt_runtime import (
    RuntimeExecutionError,
    RuntimeNotFoundError,
    RuntimeTimeoutError,
    STTRuntimeError,
    WhisperCppRuntime,
)
from amane.voice.synthesis_service import AudioSynthesisService, SynthesisResult
from amane.voice.text_preprocessor import preprocess_japanese_text
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult
from amane.voice.tts_model_manager import (
    TTSModelCorruptError,
    TTSModelDownloadError,
    TTSModelError,
    TTSModelManager,
    TTSModelNotFoundError,
    get_default_voicevox_dir,
)
from amane.voice.tts_runtime import (
    TTSInitializationError,
    TTSRuntimeError,
    TTSSynthesisError,
    VoicevoxRuntime,
)
from amane.voice.tts_speaker_manager import (
    FALLBACK_SPEAKER_ID,
    PRIMARY_SPEAKER_ID,
    SpeakerCharacter,
    SpeakerStyle,
    VoicevoxSpeakerManager,
)
from amane.voice.vad_model_manager import (
    DEFAULT_VAD_MODEL_NAME,
    KNOWN_VAD_MODELS,
    VADModelCorruptError,
    VADModelDownloadError,
    VADModelError,
    VADModelManager,
    VADModelNotFoundError,
)
from amane.voice.vad_service import (
    SileroVADService,
    VADAudioError,
    VADResult,
    VADRuntimeError,
)
from amane.voice.wake_word_service import (
    DEFAULT_WAKE_WORD,
    SherpaWakeWordService,
    WakeWordAudioError,
    WakeWordError,
    WakeWordResult,
    WakeWordRuntimeError,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "AudioBuffer",
    "AudioBufferOverflowError",
    "AudioDeviceError",
    "AudioDeviceInfo",
    "AudioDeviceManager",
    "AudioFormat",
    "AudioFormatError",
    "AudioInput",
    "AudioInputError",
    "AudioOutput",
    "AudioOutputError",
    "AudioSessionState",
    "AudioSynthesisService",
    "AudioTooShortError",
    "AudioTranscriptionService",
    "ConversationCallable",
    "DEFAULT_CHANNELS",
    "DEFAULT_DTYPE",
    "DEFAULT_HANGOVER_CHUNKS",
    "DEFAULT_KWS_MODEL_NAME",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_MONITORING_CHUNK_SIZE",
    "DEFAULT_MONITORING_QUEUE_SIZE",
    "DEFAULT_MONITORING_SAMPLE_RATE",
    "DEFAULT_PRE_SPEECH_CHUNKS",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_VAD_MODEL_NAME",
    "DEFAULT_WAKE_WORD",
    "DeviceNotFoundError",
    "DeviceUnavailableError",
    "FALLBACK_SPEAKER_ID",
    "InvalidSessionStateError",
    "InvalidStateTransitionError",
    "JapaneseSpeechNormalizer",
    "KNOWN_KWS_MODELS",
    "KNOWN_MODELS",
    "KNOWN_VAD_MODELS",
    "KWSModelCorruptError",
    "KWSModelDownloadError",
    "KWSModelError",
    "KWSModelManager",
    "KWSModelNotFoundError",
    "KWSModelPaths",
    "MicrophoneMonitoringService",
    "ModelCorruptError",
    "ModelDownloadError",
    "ModelNotFoundError",
    "MonitoringAlreadyActiveError",
    "MonitoringDeviceError",
    "MonitoringError",
    "MonitoringState",
    "PRIMARY_SPEAKER_ID",
    "RuntimeExecutionError",
    "RuntimeNotFoundError",
    "RuntimeTimeoutError",
    "STTModelError",
    "STTModelManager",
    "STTRuntimeError",
    "SherpaWakeWordService",
    "SileroVADService",
    "SpeakerCharacter",
    "SpeakerStyle",
    "StreamAlreadyActiveError",
    "SynthesisResult",
    "TTSInitializationError",
    "TTSModelCorruptError",
    "TTSModelDownloadError",
    "TTSModelError",
    "TTSModelManager",
    "TTSModelNotFoundError",
    "TTSRuntimeError",
    "TTSSynthesisError",
    "TranscriptionResult",
    "VADAudioError",
    "VADModelCorruptError",
    "VADModelDownloadError",
    "VADModelError",
    "VADModelManager",
    "VADModelNotFoundError",
    "VADResult",
    "VADRuntimeError",
    "VoiceConversationController",
    "VoiceConversationState",
    "VoiceSessionError",
    "VoiceSessionManager",
    "VoiceStateMachine",
    "VoiceTurn",
    "VoicevoxRuntime",
    "VoicevoxSpeakerManager",
    "WakeWordAudioError",
    "WakeWordError",
    "WakeWordResult",
    "WakeWordRuntimeError",
    "WhisperCppRuntime",
    "calculate_duration_seconds",
    "detect_primary_language",
    "ensure_float32",
    "ensure_mono",
    "get_default_models_dir",
    "get_default_voicevox_dir",
    "has_japanese_text",
    "is_synthesizable_by_voicevox",
    "normalize_japanese_speech_text",
    "preprocess_japanese_text",
    "run_voice_mode",
    "validate_channels",
    "validate_sample_rate",
]
