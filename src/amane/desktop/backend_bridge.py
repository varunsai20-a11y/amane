"""Desktop Backend Bridge for Amane Companion (Checkpoints 2B.1, 2B.4–2B.8, 2C).

Integrates the floating desktop companion with:
- Existing Ollama provider (qwen2.5:3b)
- SQLite conversation repository and persistent history
- Long-term memory and persona injection
- Dynamic host temporal context (clock, date, day of week, timezone)
- Live web search and research engine (Tavily, Endless)
- Career and job automation subsystem (/jobs, matching, tailoring, packages)
- Everyday Windows awareness (time, battery, disk, audio, network, weather)
- PermissionManager with interactive desktop confirmation gate
- Voice pipeline: whisper.cpp STT and dual bilingual TTS (WindowsSpeechRuntime English & VOICEVOX Core Japanese)
- Bilingual English subtitle system and speech synchronization
- Automatic speech for every response across English and Japanese conversation modes
- Immediate stop and barge-in controls
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from amane.conversation_text import ConversationText, create_model_provider
from amane.text_turn import TextTurn, TurnCancelled, TurnEvent
from amane.agent.file_access import AgentFileAccess
from amane.agent.memory import TaskMemoryManager
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import PermissionManager
from amane.agent.tools import create_default_tool_registry
from amane.config import Settings
from amane.desktop.character_renderer import CharacterState
from amane.desktop.settings import CompanionSettings
from amane.translation import translate_japanese_to_english
from amane.persona import DEFAULT_SYSTEM_PROMPT
from amane.providers.base import LLMProvider, ProviderError
from amane.providers.ollama import inference_cancellation
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository, MemoryRepository
from amane.voice.audio_output import AudioOutput
from amane.voice.english_tts_runtime import WindowsSpeechRuntime
from amane.voice.language_detector import has_japanese_text, is_synthesizable_by_voicevox
from amane.voice.session_manager import AudioTooShortError, VoiceSessionError, VoiceSessionManager
from amane.voice.synthesis_service import AudioSynthesisService
from amane.voice.transcription_service import AudioTranscriptionService

logger = logging.getLogger(__name__)


class DesktopBackendBridge(QObject):
    """Bridge coordinating desktop GUI components with backend services."""

    # Qt Signals for GUI Updates
    state_changed = Signal(object)  # CharacterState
    message_received = Signal(str, str)  # (role, content)
    speech_started = Signal(str, float, bool)  # (english_subtitles, duration_s, is_translation)
    speech_chunk_updated = Signal(str)  # (current_chunk)
    speech_finished = Signal()
    speech_clock_started = Signal()
    task_progress = Signal(int, str)  # (step_idx, message)
    authorization_requested = Signal(str, dict)  # (prompt_text, context_dict)
    error_occurred = Signal(str)
    recording_started = Signal()
    recording_stopped = Signal(float)  # (duration_seconds)
    transcription_received = Signal(str, str)  # (text, language)
    voice_language_changed = Signal(str)  # ("auto", "ja", "en")
    conversation_mode_changed = Signal(str)  # ("en", "ja")

    def __init__(
        self,
        settings: Settings | None = None,
        companion_settings: CompanionSettings | None = None,
        provider: LLMProvider | None = None,
        repository: ConversationRepository | None = None,
        agent_orchestrator: AgentOrchestrator | None = None,
        session_manager: VoiceSessionManager | None = None,
        transcription_service: AudioTranscriptionService | None = None,
        synthesis_service: AudioSynthesisService | None = None,
        english_tts: WindowsSpeechRuntime | None = None,
        audio_output: AudioOutput | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings: Settings = settings or Settings.from_env()
        self.companion_settings: CompanionSettings = companion_settings or CompanionSettings.load()

        # Database and Storage
        if repository is not None:
            self.repository = repository
            self.conn = getattr(repository, "_conn", None)
        else:
            self.conn = connect_db(check_same_thread=False)
            self.repository = ConversationRepository(self.conn, own_connection=True)

        self.memory_repository = (
            MemoryRepository(self.conn, own_connection=False)
            if self.conn is not None
            else None
        )

        self.task_memory = TaskMemoryManager(self.conn, conversation_repo=self.repository)
        if self.task_memory:
            try:
                self.task_memory.recover_interrupted_tasks()
            except Exception as exc:
                logger.warning("Could not recover interrupted tasks: %s", exc)

        # Active conversation session tracking
        self.current_conversation = self.repository.create_conversation()

        # LLM Provider
        self.provider = provider or create_model_provider(self.settings)
        self._translate_subtitle = lambda text: translate_japanese_to_english(text, provider=self.provider)

        self.search_provider = None
        self._search_status = {}
        self.reload_search_providers()

        # Career Repository
        self.career_repo = None
        try:
            from amane.storage.career_repository import CareerRepository
            from amane.vault.encryption import default_encryption_service
            if self.conn is not None:
                enc = default_encryption_service()
                self.career_repo = CareerRepository(self.conn, encryption_service=enc)
        except Exception as exc:
            logger.warning("Could not initialize CareerRepository: %s", exc)

        # Permission Manager with Desktop Confirmation Gate
        self._active_turn: TextTurn | None = None
        self._turn_worker = threading.local()
        self._turn_lock = threading.Lock()
        self.permission_manager = PermissionManager(
            confirmation_callback=self._on_authorization_requested,
            auto_approve_category_b=True,
        )

        # Agent Orchestrator with all registered capabilities
        tool_reg = create_default_tool_registry(
            search_provider=self.search_provider,
            career_repository=self.career_repo,
            file_access=AgentFileAccess(self.settings.agent_file_roots),
        )
        self.agent_orchestrator: AgentOrchestrator = agent_orchestrator or AgentOrchestrator(
            provider=self.provider,
            tool_registry=tool_reg,
            permission_manager=self.permission_manager,
            task_memory=self.task_memory,
            progress_callback=self._on_agent_progress,
            system_prompt=self.settings.system_prompt or DEFAULT_SYSTEM_PROMPT,
        )

        # Voice Pipeline
        self.audio_output: AudioOutput = audio_output or AudioOutput()
        self.session_manager: VoiceSessionManager = session_manager or VoiceSessionManager(
            audio_output=self.audio_output
        )
        self.transcription_service: AudioTranscriptionService = (
            transcription_service
            or AudioTranscriptionService(
                language=self.companion_settings.voice_language,
                cpu_threads=getattr(self.settings, "voice_stt_cpu_threads", 6) or 6,
                timeout_seconds=getattr(self.settings, "voice_stt_timeout_seconds", 45.0) or 45.0,
                voice_activity_gate=sys.platform == "linux",
            )
        )
        self.transcription_service.set_language(self.companion_settings.voice_language)

        # Bilingual TTS Engines
        self.synthesis_service: AudioSynthesisService = synthesis_service or AudioSynthesisService(
            audio_output=self.audio_output
        )
        if english_tts is None and sys.platform == "linux":
            from amane.voice.piper_runtime import PiperSpeechRuntime

            english_tts = PiperSpeechRuntime(model_path=self.companion_settings.piper_model_path)
        self.english_tts = english_tts or WindowsSpeechRuntime()

        # Threading executor and control flags
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="AmaneDesktopWorker")
        self._speech_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AmaneDesktopSpeech")
        self._local_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AmaneDesktopLocal")
        self._local_tool_slot = threading.Lock()
        from amane.desktop.background_reads import BackgroundReads

        self._background_reads = BackgroundReads(lambda text: self.message_received.emit("assistant", text))
        self._stop_requested = threading.Event()
        self._speech_cancelled = threading.Event()
        self._speech_revision = 0
        self._speech_preview = False
        self._is_recording = False
        self._is_generating = False
        self._is_speaking = False

        # Initialize conversation mode conditioning
        self.apply_voice_settings()
        self.set_conversation_mode(self.companion_settings.conversation_mode, persist=False)

    @property
    def is_recording(self) -> bool:
        """True if microphone recording is in progress."""
        return self._is_recording

    @property
    def is_generating(self) -> bool:
        """True if model generation or agent execution is running."""
        return self._is_generating

    @property
    def is_speaking(self) -> bool:
        """True if audio speech is playing."""
        return (self.audio_output and self.audio_output.is_playing) or self._is_speaking

    @property
    def conversation_mode(self) -> str:
        """Current conversation mode ('en' or 'ja')."""
        return getattr(self.companion_settings, "conversation_mode", "en")

    def set_conversation_mode(self, mode: str, *, persist: bool = True) -> None:
        """Update conversation mode, persist to settings, and notify UI."""
        clean = (mode or "en").strip().lower()
        if clean not in ("en", "ja"):
            clean = "en"
        self.companion_settings.conversation_mode = clean
        try:
            if persist:
                self.companion_settings.save()
        except Exception as exc:
            logger.warning("Could not persist companion settings: %s", exc)

        # Synchronize agent orchestrator system prompt
        if hasattr(self, "agent_orchestrator") and self.agent_orchestrator:
            mode_instruction = (
                "\n\nImportant: Conversation mode is strictly Japanese (日本語). You MUST respond in Japanese (日本語)."
                if clean == "ja"
                else "\n\nImportant: Conversation mode is strictly English. You MUST respond in English."
            )
            base_prompt = self.settings.system_prompt or DEFAULT_SYSTEM_PROMPT
            self.agent_orchestrator.system_prompt = f"{base_prompt}{mode_instruction}"

        self.conversation_mode_changed.emit(clean)

    @property
    def voice_language(self) -> str:
        """Current voice input recognition language ('auto', 'ja', 'en')."""
        return self.companion_settings.voice_language

    def set_voice_language(self, language: str) -> None:
        """Update voice recognition language, persist to settings, and notify UI."""
        clean = (language or "auto").strip().lower()
        if clean not in ("auto", "ja", "en"):
            clean = "auto"
        self.companion_settings.voice_language = clean
        try:
            self.companion_settings.save()
        except Exception as exc:
            logger.warning("Could not persist companion settings: %s", exc)
        self.transcription_service.set_language(clean)
        self.voice_language_changed.emit(clean)

    # -------------------------------------------------------------------------
    # Authorization Gate
    # -------------------------------------------------------------------------

    def _on_authorization_requested(self, prompt: str, context: dict[str, Any]) -> bool:
        """Invoked by PermissionManager on worker thread when Category C is triggered."""
        turn = getattr(self._turn_worker, "turn", None)
        return turn.request_approval(prompt, context) if turn else False

    def resolve_authorization(self, approval_id: str, approved: bool) -> None:
        if self._active_turn is not None:
            self._active_turn.resolve_approval(approval_id, approved)

    def _on_agent_progress(self, step_idx: int, message: str) -> None:
        turn = getattr(self._turn_worker, "turn", None)
        if turn is not None:
            turn.publish("tool_progress", step=step_idx, message=message)

    def _on_turn_event(self, event: TurnEvent) -> None:
        if self._active_turn is None or self._active_turn.id != event.turn_id:
            return
        if event.kind == "reply":
            self.message_received.emit("assistant", event.payload["text"])
        elif event.kind == "approval_requested":
            self.authorization_requested.emit(event.payload["prompt"], event.payload)
        elif event.kind == "tool_progress":
            self.task_progress.emit(event.payload["step"], event.payload["message"])

    def _new_text_turn(self) -> TextTurn:
        self._cancel_text_turn()
        self._active_turn = TextTurn(self._on_turn_event)
        return self._active_turn

    def _cancel_text_turn(self) -> None:
        if self._active_turn is not None:
            self._active_turn.cancel()
            self.agent_orchestrator.cancel_active_task()

    # -------------------------------------------------------------------------
    # Text Turn Execution
    # -------------------------------------------------------------------------

    def reload_search_providers(self) -> None:
        from amane.agent.tools import WebSearchTool
        from amane.research.endless import EndlessSearchProvider
        from amane.research.keyring import SearchKeyringError, search_key
        from amane.research.tavily import TavilySearchProvider

        selected = None
        selection = None
        status = {}
        for name, setting, provider_type in (
            ("tavily", "tavily_api_key", TavilySearchProvider),
            ("endless", "endless_search_key", EndlessSearchProvider),
        ):
            key = getattr(self.settings, setting, None)
            source = "environment"
            if not key:
                try:
                    key = search_key(name)
                    source = "keyring"
                except SearchKeyringError:
                    status[name] = "Keyring unavailable or locked"
                    continue
            if not key:
                status[name] = "Not configured"
            elif selected is None:
                try:
                    selected = provider_type(api_key=key, timeout=self.settings.search_timeout_seconds,
                                             max_results=self.settings.max_search_results)
                except (OSError, ValueError, ImportError) as exc:
                    logger.warning("Could not initialize %s search (%s).", name, type(exc).__name__)
                    status[name] = "Configured but unavailable"
                    continue
                selection = (name, source)
                status[name] = f"Selected ({source}); authentication checked on the next search"
            else:
                status[name] = f"Configured ({source}); not selected"
        if selected is not None and selection is not None:
            from amane.research.observed import ObservedSearchProvider

            name, source = selection
            selected = ObservedSearchProvider(
                selected,
                lambda outcome: status.__setitem__(name, f"Selected ({source}); {outcome}"),
                display_name=name.title(),
            )
        self.search_provider = selected
        self._search_status = status
        orchestrator = getattr(self, "agent_orchestrator", None)
        if orchestrator is not None:
            orchestrator.tool_registry.register(WebSearchTool(selected))

    def submit_local_tool(self, command: str, argument: str = "", *, selected_file: str | None = None) -> None:
        from amane.desktop.local_tools import run_local_tool
        from amane.discovery.network import DiscoverySecurityError

        if not self._local_tool_slot.acquire(blocking=False):
            self.message_received.emit("assistant", "A local tool is already running.")
            return

        audible = command in {"/weather", "/system", "/diagnostics", "/read-public"}
        if audible:
            self._stop_requested.clear()
        revision = self._speech_revision

        def read():
            try:
                if command == "/providers":
                    from amane.browser.configuration import BrowserConfiguration

                    config = BrowserConfiguration.load().effective()
                    mcp = sum(tool.name.startswith("mcp__")
                              for tool in self.agent_orchestrator.tool_registry.list_tools())
                    screen = ("Experimental opt-in (live capture is unverified)"
                              if os.environ.get("AMANE_EXPERIMENTAL_SCREEN_OCR") == "1" else "Disabled")
                    obscura = "Executable ready" if config.available(config.obscura) else "Not configured or unavailable"
                    chromium = ("Executable ready" if config.available(config.chromium)
                                else "Uses the matching installed Playwright browser, if available")
                    http = f"{len(config.hosts)} allowed public hosts" if config.hosts else "No public hosts allowed"
                    probe = getattr(self.provider, "health", None)
                    local_model = probe() if callable(probe) else "Health unavailable"
                    result = (f"Local LLM: {local_model}\n"
                              f"Tavily adapter: installed. {self._search_status.get('tavily', 'Unavailable')}\n"
                              f"Endless adapter: installed. {self._search_status.get('endless', 'Unavailable')}\n"
                              f"HTTP: {http}\nObscura: {obscura}\nChromium: {chromium}\n"
                              f"MCP tools: {mcp} registered\nScreen OCR: {screen}\n"
                              "Desktop hands-free wake: Disabled")
                elif command in {"/remember", "/memories"}:
                    from amane.cli import handle_memories_command, handle_remember_command

                    lines = []
                    handler = handle_remember_command if command == "/remember" else handle_memories_command
                    handler(argument, self.repository, lines.append)
                    result = "\n".join(lines)
                else:
                    result = run_local_tool(command, argument, self.agent_orchestrator.tool_registry,
                                            selected_file=selected_file)
                self.message_received.emit("assistant", result)
                if audible and revision == self._speech_revision:
                    self._queue_speech(result, tool_result=True)
            except DiscoverySecurityError:
                self.message_received.emit(
                    "assistant", "Public browser safety policy refused the request. Only allowed public HTTPS hosts can be read."
                )
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                self.message_received.emit("assistant", str(error))
            except Exception:
                logger.warning("A desktop local tool failed.")
                self.message_received.emit("assistant", "The selected tool could not complete.")
            finally:
                self._local_tool_slot.release()

        try:
            self._local_executor.submit(read)
        except RuntimeError:
            self._local_tool_slot.release()

    def submit_text_prompt(self, prompt: str) -> None:
        """Submit text message from interaction overlay."""
        clean_prompt = prompt.strip()
        if not clean_prompt:
            return
        from amane.desktop.local_tools import COMMANDS

        parts = clean_prompt.split(maxsplit=1)
        argument = parts[1] if len(parts) == 2 else ""
        if parts[0] == "/run-public":
            self._background_reads.start(argument)
            return
        if parts[0] == "/tasks":
            self._background_reads.command(argument)
            return
        if parts[0] in COMMANDS:
            self.submit_local_tool(parts[0], argument)
            return
        from amane.agent.status_reports import status_command

        if (status := status_command(clean_prompt)) is not None:
            self.submit_local_tool(*status)
            return
        self._speech_revision += 1
        self._speech_cancelled.set()

        # Barge-in: immediately cancel active playback before starting new turn
        if self.is_speaking:
            try:
                self.audio_output.stop()
            except Exception:
                pass
            self._is_speaking = False
            self.speech_finished.emit()

        self._stop_requested.clear()
        self._is_generating = True
        self.state_changed.emit(CharacterState.THINKING)

        self._executor.submit(self._execute_text_turn, clean_prompt, None, self._new_text_turn())

    def _execute_text_turn(
        self, prompt: str, input_language: str | None = None, turn: TextTurn | None = None,
    ) -> None:
        turn = turn or self._new_text_turn()
        has_error = False
        try:
            with self._turn_lock:
                self._turn_worker.turn = turn
                try:
                    response = turn.run(
                        lambda: self._resolve_text_turn(prompt, turn),
                        commit=lambda reply: self.repository.add_turn(self.current_conversation.id, prompt, reply),
                    )
                finally:
                    self._turn_worker.turn = None
            if turn is self._active_turn:
                self._queue_speech(response, tool_result=prompt.startswith(("/jobs ", "/research ", "/search ")))
        except TurnCancelled:
            pass
        except ProviderError as exc:
            if turn is not self._active_turn:
                return
            has_error = True
            logger.warning("Local inference failed (%s).", type(exc).__name__)
            err_msg = f"[Ollama Service Error] {exc}"
            self.error_occurred.emit(err_msg)
            self.state_changed.emit(CharacterState.ERROR)
        except Exception as exc:
            if turn is not self._active_turn:
                return
            has_error = True
            logger.exception("Unexpected error during text turn: %s", exc)
            err_msg = f"[Processing Error] {exc}"
            self.error_occurred.emit(err_msg)
            self.message_received.emit("assistant", err_msg)
            self.state_changed.emit(CharacterState.ERROR)
        finally:
            if turn is self._active_turn:
                self._is_generating = False
                if not self._is_speaking and not has_error:
                    self.state_changed.emit(CharacterState.IDLE)

    def _resolve_text_turn(self, prompt: str, turn: TextTurn) -> str:
        return ConversationText(
            self.settings, self.repository, self.current_conversation.id,
            self.memory_repository, self.task_memory, self.search_provider,
            self.agent_orchestrator, self.provider, self.conversation_mode,
        ).resolve(prompt, turn=turn)

    def preview_speech(self, language: str) -> bool:
        """Speak a fixed local example using the normal speech and subtitle path."""
        fixtures = {
            "en": ("Hello. I am Amane. This is an English speech preview.", None),
            "ja": ("こんにちは。アマネです。日本語の音声テストです。",
                   "Hello. I'm Amane. This is a Japanese speech preview."),
        }
        if (language not in fixtures or self._speech_preview or self._is_generating
                or self.is_speaking or self._is_recording):
            return False
        self._stop_requested.clear()
        self._speech_preview = True
        text, subtitles = fixtures[language]

        def speak():
            try:
                self._handle_spoken_response_if_applicable(text, language=language, subtitles=subtitles)
            finally:
                self._speech_preview = False

        threading.Thread(target=speak, name="AmaneSpeechPreview", daemon=True).start()
        return True

    def _queue_speech(self, text: str, *, tool_result: bool = False) -> None:
        if self._is_recording or self._stop_requested.is_set():
            return
        request = threading.Event()
        self._speech_cancelled.set()
        self._speech_cancelled = request
        mode = self.conversation_mode

        def check_speech_cancelled():
            if request.is_set():
                raise TurnCancelled()

        def speak():
            if request.is_set():
                return
            from amane.reply import BilingualReply

            language = mode
            subtitles = None
            if isinstance(text, BilingualReply) and text.japanese is not None:
                prepared = text.japanese if mode == "ja" else text.english
                if mode == "ja":
                    subtitles = text.english
            else:
                source = text.english if isinstance(text, BilingualReply) else text
                prepared = re.sub(r"https?://[^\s]+", "", source).strip() if tool_result else source.strip()
                prepared = re.sub(r"(?m)^[\s#*•-]+", "", prepared)
                if len(prepared) > 700:
                    prepared = prepared[:700].rsplit(maxsplit=1)[0].rstrip(",;:") + "."
                if mode == "ja" and prepared and not is_synthesizable_by_voicevox(prepared):
                    subtitles = prepared
                    try:
                        from amane.translation import translate_readout_to_japanese

                        with inference_cancellation(check_speech_cancelled):
                            prepared = translate_readout_to_japanese(prepared, self.provider)
                    except Exception as exc:
                        if request.is_set():
                            return
                        logger.warning("Japanese reply translation unavailable (%s).", type(exc).__name__)
                        fallback = self.companion_settings.voice["translation_fallback"]
                        if fallback == "text":
                            self.error_occurred.emit("Japanese translation is unavailable. Showing the original text.")
                            return
                        if fallback == "english":
                            self.message_received.emit("assistant", "Japanese translation is unavailable. Playing the configured English fallback.")
                            language, prepared, subtitles = "en", subtitles, None
                        else:
                            prepared = "日本語に翻訳できませんでした。回答は画面でご確認ください。"
                            subtitles = "Japanese translation is unavailable. Please read the reply on screen."
            if prepared and not request.is_set():
                self._handle_spoken_response_if_applicable(
                    prepared, language=language, subtitles=subtitles, request=request,
                )

        try:
            self._speech_executor.submit(speak)
        except RuntimeError:
            logger.debug("Speech was not queued during shutdown.")

    def _handle_spoken_response_if_applicable(self, response_text: str, *,
                                              language=None, subtitles=None, request=None) -> None:
        """Handle automatic speech synthesis and synchronized English subtitles for every response."""
        if self._stop_requested.is_set():
            return

        clean_text = (response_text or "").strip()
        if not clean_text:
            return
        if request is None:
            self._speech_cancelled.set()
            request = self._speech_cancelled = threading.Event()

        mode = language or getattr(self.companion_settings, "conversation_mode", "en")

        if issubclass(type(self.audio_output), AudioOutput):
            def check_captions_cancelled():
                if request.is_set():
                    raise TurnCancelled()

            with inference_cancellation(check_captions_cancelled):
                self._play_timed_speech(clean_text, mode, request, subtitles)
            return

        if mode == "ja":
            # Japanese mode: VOICEVOX synthesis; subtitles are natural English translation
            is_japanese = is_synthesizable_by_voicevox(clean_text)
            if is_japanese:
                en_subtitles = subtitles if subtitles is not None else self._translate_subtitle(clean_text)
                is_translation = True
            else:
                en_subtitles = clean_text
                is_translation = False

            if not self.synthesis_service.runtime.is_available():
                logger.warning("VOICEVOX runtime not available; skipping audio playback.")
                self.error_occurred.emit("Japanese speech synthesis (VOICEVOX) runtime is unavailable.")
                duration = max(3.0, len(clean_text) * 0.12)
                self.speech_started.emit(en_subtitles, duration, is_translation)
                self.state_changed.emit(CharacterState.IDLE)
                return

            synth_result = self.synthesis_service.synthesize(clean_text)
            if not synth_result.success or synth_result.audio_data.size == 0:
                logger.warning("Japanese synthesis failed: %s", synth_result.error_message)
                self.error_occurred.emit(f"Speech synthesis error: {synth_result.error_message or 'Unknown error'}")
                duration = max(3.0, len(clean_text) * 0.12)
                self.speech_started.emit(en_subtitles, duration, is_translation)
                self.state_changed.emit(CharacterState.IDLE)
                return

            audio_data = synth_result.audio_data
            sample_rate = synth_result.sample_rate
            duration = synth_result.duration_seconds or 3.0
        else:
            # English mode: WindowsSpeechRuntime synthesis; subtitles are English response
            en_subtitles = clean_text
            is_translation = False

            if not self.english_tts.is_available():
                logger.warning("English TTS runtime not available; skipping audio playback.")
                self.error_occurred.emit("English speech synthesis runtime is unavailable.")
                duration = max(3.0, len(clean_text.split()) * 0.35)
                self.speech_started.emit(en_subtitles, duration, False)
                self.state_changed.emit(CharacterState.IDLE)
                return

            synth_result = self.english_tts.synthesize(clean_text)
            if not synth_result.success or synth_result.audio_data.size == 0:
                logger.warning("English synthesis failed: %s", synth_result.error_message)
                self.error_occurred.emit(f"Speech synthesis error: {synth_result.error_message or 'Unknown error'}")
                duration = max(3.0, len(clean_text.split()) * 0.35)
                self.speech_started.emit(en_subtitles, duration, False)
                self.state_changed.emit(CharacterState.IDLE)
                return

            audio_data = synth_result.audio_data
            sample_rate = synth_result.sample_rate
            duration = synth_result.duration_seconds or 3.0

        if self._stop_requested.is_set() or request.is_set():
            return

        # Audio Playback & Subtitle Synchronization
        self._is_speaking = True
        self.state_changed.emit(CharacterState.SPEAKING)
        self.speech_started.emit(en_subtitles, duration, is_translation)

        try:
            self.audio_output.play(audio_data=audio_data, sample_rate=sample_rate, blocking=False)

            # Monitor playback completion or interruption
            start_t = time.perf_counter()
            max_wait = duration + 5.0
            while self.audio_output.is_playing:
                if request.is_set():
                    break
                if self._stop_requested.is_set():
                    self.audio_output.stop()
                    break
                if (time.perf_counter() - start_t) > max_wait:
                    self.audio_output.stop()
                    break
                time.sleep(0.04)

        except Exception as exc:
            logger.warning("Audio playback error: %s", exc)
            self.error_occurred.emit(f"Audio playback error: {exc}")
        finally:
            if self._speech_cancelled is request and not request.is_set():
                self._is_speaking = False
                self.speech_finished.emit()
                self.state_changed.emit(CharacterState.IDLE)

    def apply_voice_settings(self):
        from amane.voice.audio_input import AudioInput
        from amane.voice.piper_runtime import PiperSpeechRuntime

        preferences = self.companion_settings.voice
        self.transcription_service.set_language(self.companion_settings.voice_language)
        if issubclass(type(self.audio_output), AudioOutput):
            self.audio_output.device = preferences["output_device"] or None
        audio_input = getattr(self.session_manager, "audio_input", None)
        if isinstance(audio_input, AudioInput):
            audio_input.device = preferences["input_device"] or None
        if isinstance(self.english_tts, PiperSpeechRuntime):
            selected = PiperSpeechRuntime(model_path=self.companion_settings.piper_model_path)
            if selected.model != self.english_tts.model:
                self.english_tts = selected

    def _play_timed_speech(self, text, mode, request, subtitles):
        """Synthesize paired source phrases, then play one contiguous PCM stream."""
        from amane.voice.subtitle_timeline import phrase_cue, speech_phrases
        from amane.voice.piper_runtime import PiperSpeechRuntime

        preferences = self.companion_settings.voice.copy()
        english_tts = self.english_tts
        japanese = mode == "ja"
        phrases = speech_phrases(text, japanese)
        if not phrases:
            return
        translated = japanese and is_synthesizable_by_voicevox(text)
        subtitle_phrases = speech_phrases(subtitles or "", False)
        audio, cues = [], []
        frames = 0
        rate = None
        phrases = phrases[:12]
        try:
            if sys.platform == "linux" and isinstance(english_tts, PiperSpeechRuntime):
                from amane.voice.desktop_synthesis import synthesize

                produced = synthesize(phrases, mode, preferences, english_tts.model, request)
                if produced is None or request.is_set():
                    return
                rate, isolated_buffers = produced
            else:
                isolated_buffers = None

            for index, phrase in enumerate(phrases):
                if request.is_set() or self._stop_requested.is_set():
                    return
                if isolated_buffers is not None:
                    pcm, phrase_rate = isolated_buffers[index], rate
                elif japanese:
                    result = self.synthesis_service.synthesize(
                        phrase, speaker_id=preferences["japanese_style"],
                        speed=preferences["speed"], volume=preferences["volume"],
                    )
                elif isinstance(english_tts, PiperSpeechRuntime):
                    result = english_tts.synthesize(
                        phrase, speed=preferences["speed"], volume=preferences["volume"],
                    )
                else:
                    result = english_tts.synthesize(
                        phrase, voice_name=preferences["windows_voice"] or None,
                        speed=preferences["speed"], volume=preferences["volume"],
                    )
                if isolated_buffers is None:
                    if not result.success or not result.audio_data.size:
                        raise RuntimeError(result.error_message or "No speech audio was produced.")
                    pcm, phrase_rate = result.audio_data, result.sample_rate
                if rate is not None and rate != phrase_rate:
                    raise RuntimeError("Speech sample rate changed between phrases.")
                rate = phrase_rate
                caption = phrase
                if len(subtitle_phrases) == len(phrases):
                    caption = subtitle_phrases[index]
                elif translated and not subtitles:
                    caption = self._translate_subtitle(phrase)
                cues.append(phrase_cue(pcm, rate, frames, caption, translated))
                audio.append(pcm)
                frames += pcm.size

            if request.is_set() or self._stop_requested.is_set():
                return
            if subtitles and len(subtitle_phrases) != len(phrases):
                from amane.voice.subtitle_timeline import SpeechCue

                cues = [SpeechCue(cues[0].start_frame, frames, subtitles, japanese)]
            self.audio_output.play_speech(np.concatenate(audio), rate, cancelled=request, cues=cues)
            if request.is_set():
                return
            self._is_speaking = True
            self.state_changed.emit(CharacterState.SPEAKING)
            self.speech_clock_started.emit()
            deadline = time.monotonic() + frames / rate + 5
            while self.audio_output.is_playing and not request.wait(.04):
                if time.monotonic() >= deadline:
                    self.audio_output.stop()
                    break
            metrics = self.audio_output.last_speech_metrics or {}
            if not request.is_set() and metrics.get("error"):
                self.error_occurred.emit(f"Speech playback error: {metrics['error']}")
            elif not request.is_set() and metrics:
                logger.info("Desktop speech %s completed: %d/%d frames at %d Hz, %d underruns",
                            mode, metrics["submitted_frames"], metrics["total_frames"],
                            metrics["sample_rate"], metrics["underflows"])
        except Exception as exc:
            if not request.is_set():
                logger.warning("Timed speech failed: %s", exc)
                self.error_occurred.emit(f"Speech playback error: {exc}")
        finally:
            if self._speech_cancelled is request and not request.is_set():
                self._is_speaking = False
                self.speech_finished.emit()
                self.state_changed.emit(CharacterState.IDLE)

    # -------------------------------------------------------------------------
    # Voice Turn Execution (Push-to-Talk)
    # -------------------------------------------------------------------------

    def start_voice_recording(self) -> None:
        """Start microphone capture session (push-to-talk)."""
        if self._is_recording:
            logger.warning("Recording already in progress; ignoring start request.")
            return
        self._speech_cancelled.set()
        self._cancel_text_turn()
        self._active_turn = None
        self._is_generating = False

        # Stop active playback immediately on push-to-talk and reset stop flag
        if self.is_speaking:
            try:
                self.audio_output.stop()
            except Exception:
                pass
            self._is_speaking = False
            self.speech_finished.emit()

        self._stop_requested.clear()

        try:
            self.session_manager.start_recording()
            self._is_recording = True
            self.recording_started.emit()
            self.state_changed.emit(CharacterState.LISTENING)
            logger.info("Voice recording started.")
        except Exception as exc:
            logger.error("Failed to start recording: %s", exc)
            self.error_occurred.emit(f"Microphone error: {exc}")
            self.state_changed.emit(CharacterState.ERROR)

    def stop_voice_recording(self) -> None:
        """Stop microphone capture and dispatch transcription in background thread."""
        if not self._is_recording:
            return

        self._is_recording = False
        self._stop_requested.clear()
        try:
            audio_data = self.session_manager.stop_recording()
            duration = self.session_manager.last_duration_seconds
            self.recording_stopped.emit(duration)
            self.state_changed.emit(CharacterState.THINKING)

            logger.info("Captured %.2fs of audio; dispatching transcription.", duration)
            self._executor.submit(self._process_recorded_audio, audio_data, self._new_text_turn())

        except AudioTooShortError:
            logger.warning("Recorded audio too short.")
            self.message_received.emit("assistant", "[Recording was too short. Please speak again.]")
            self.state_changed.emit(CharacterState.IDLE)
        except VoiceSessionError as exc:
            logger.error("Audio capture session error: %s", exc)
            self.error_occurred.emit(f"Capture error: {exc}")
            self.state_changed.emit(CharacterState.ERROR)

    def _process_recorded_audio(self, audio_data: np.ndarray, turn: TextTurn | None = None) -> None:
        """Background worker transcribing audio via whisper.cpp and feeding conversation."""
        try:
            if self._stop_requested.is_set():
                self.state_changed.emit(CharacterState.IDLE)
                return

            if not self.transcription_service.runtime.is_available():
                self.error_occurred.emit("Speech transcription service is unavailable.")
                self.state_changed.emit(CharacterState.ERROR)
                return

            stt_result = self.transcription_service.transcribe_audio(
                audio_data,
                sample_rate=self.session_manager.sample_rate,
                language=self.voice_language,
            )

            if turn is not None:
                turn.check_cancelled()
            if not stt_result.success or not stt_result.has_speech or not stt_result.text.strip():
                if stt_result.error_message:
                    self.message_received.emit("assistant", f"[{stt_result.error_message}]")
                else:
                    self.message_received.emit(
                        "assistant", "[No clear speech detected. Please speak in Japanese or English.]"
                    )
                self.state_changed.emit(CharacterState.IDLE)
                return

            recognized_text = stt_result.text.strip()
            detected_lang = stt_result.language

            # Safety gate: Filter out any foreign scripts from being displayed or fed to LLM
            if detected_lang not in ("ja", "en") and not has_japanese_text(recognized_text):
                logger.warning(
                    "Rejecting non-Japanese/English transcript: lang=%s, text=%s",
                    detected_lang,
                    recognized_text,
                )
                self.message_received.emit(
                    "assistant",
                    "[Speech language could not be verified as Japanese or English. Please try again.]",
                )
                self.state_changed.emit(CharacterState.IDLE)
                return

            self.transcription_received.emit(recognized_text, detected_lang)
            self.message_received.emit("user", recognized_text)

            # Feed recognized text into conversational engine (strictly preserving conversation mode)
            self._is_generating = True
            self._execute_text_turn(recognized_text, input_language=detected_lang, turn=turn)

        except TurnCancelled:
            return
        except Exception as exc:
            logger.exception("Error processing voice audio: %s", exc)
            self.error_occurred.emit(f"Voice processing error: {exc}")
            self.state_changed.emit(CharacterState.ERROR)

    # -------------------------------------------------------------------------
    # Stop & Interruption Controls
    # -------------------------------------------------------------------------

    def stop(self) -> None:
        """Immediately interrupt active speech, generation, or recording."""
        logger.info("Stop requested by user.")
        self._stop_requested.set()
        self._speech_revision += 1
        self._speech_cancelled.set()
        self._cancel_text_turn()
        self._active_turn = None

        # Stop audio playback immediately
        if self.is_speaking or (self.audio_output and self.audio_output.is_playing):
            try:
                self.audio_output.stop()
            except Exception:
                pass
            self._is_speaking = False
            self.speech_finished.emit()

        # Cancel recording if active
        if self._is_recording:
            try:
                self.session_manager.cancel_recording()
            except Exception:
                pass
            self._is_recording = False

        self._is_generating = False
        self.state_changed.emit(CharacterState.IDLE)

    def shutdown(self) -> None:
        """Release audio devices, threads, and models."""
        self.stop()
        self._background_reads.close()
        self._speech_executor.shutdown(wait=False, cancel_futures=True)
        self._local_executor.shutdown(wait=False, cancel_futures=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        try:
            if hasattr(self.audio_output, "close"):
                self.audio_output.close()
            elif hasattr(self.audio_output, "stop"):
                self.audio_output.stop()
        except Exception:
            pass
        try:
            if hasattr(self.provider, "close"):
                self.provider.close()
        except Exception:
            pass
