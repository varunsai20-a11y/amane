"""Interactive modal push-to-talk voice interface for Amane CLI.

Implements the modal /voice CLI interaction:
- Press ENTER to start recording
- Press ENTER again to stop and finish recording
- Automatic local CPU transcription via whisper.cpp
- Integrated persona and conversation generation via Ollama local model
- Automatic Japanese speech synthesis via VOICEVOX Core CPU
- Supervised interruption / barge-in
- Type /exit to leave voice mode
- Type /lang to view or set STT language (auto, ja, en)
- Type /play to listen to the recorded audio
- Type /devices to list detected audio hardware
- Type /models to view whisper.cpp STT model status
- Type /voices to view VOICEVOX TTS voices and terms
- Type /speak <text> to synthesize and play Japanese speech
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Callable

from amane.voice.conversation_controller import ConversationCallable, VoiceConversationController
from amane.voice.device_manager import AudioDeviceManager
from amane.voice.language_detector import is_synthesizable_by_voicevox
from amane.voice.session_manager import (
    AudioSessionState,
    AudioTooShortError,
    VoiceSessionError,
    VoiceSessionManager,
)
from amane.voice.transcription_service import (
    AudioTranscriptionService,
    SUPPORTED_STT_LANGUAGES,
    TranscriptionResult,
)

if TYPE_CHECKING:
    from amane.voice.synthesis_service import AudioSynthesisService


def run_voice_mode(
    session_manager: VoiceSessionManager,
    device_manager: AudioDeviceManager | None = None,
    transcription_service: AudioTranscriptionService | None = None,
    synthesis_service: Any | None = None,
    conversation_engine: ConversationCallable | None = None,
    controller: VoiceConversationController | None = None,
    print_fn: Callable[[str], None] = print,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Run the interactive modal push-to-talk voice loop with local whisper.cpp and VOICEVOX TTS."""
    dev_mgr = device_manager or AudioDeviceManager()

    # Create controller if not explicitly provided
    ctrl = controller or VoiceConversationController(
        session_manager=session_manager,
        transcription_service=transcription_service,
        synthesis_service=synthesis_service,
        conversation_engine=conversation_engine,
        auto_speak=True,
        barge_in_enabled=True,
    )

    print_fn("\n[Voice Mode Active]")

    active_stt = transcription_service or ctrl.transcription_service
    active_tts = synthesis_service or ctrl.synthesis_service

    # Display STT readiness status
    if active_stt is not None:
        status = active_stt.get_readiness_status()
        if status["ready"]:
            print_fn(
                f"[STT Ready: whisper.cpp (model: {status['model_name']}, threads: {status['cpu_threads']}, lang: {status['language']})]"
            )
        elif not status["runtime_available"]:
            print_fn("[STT Warning: whisper.cpp runtime not found. Transcription will be unavailable.]")
        elif not status["model_available"]:
            print_fn(
                f"[STT Warning: Model '{status['model_name']}' not installed. "
                "Run 'amane --download-stt-model' or /models for options.]"
            )
    else:
        print_fn("[STT: Disabled or not configured]")

    # Display TTS readiness status
    if active_tts is not None:
        tts_status = active_tts.get_readiness_status()
        if tts_status.get("ready"):
            print_fn(
                f"[TTS Ready: VOICEVOX Core (Speaker: {tts_status['primary_speaker']}, "
                f"Style: {tts_status['primary_style']}, Attribution: {tts_status['attribution']})]"
            )
        else:
            print_fn("[TTS Warning: VOICEVOX Core runtime or voice models not ready]")

    if ctrl.conversation_engine is not None:
        print_fn("[Conversation Engine: Connected (Persona + Memory + Ollama)]")

    print_fn("Press ENTER to start recording.")
    print_fn("Press ENTER again to stop and finish recording.")
    print_fn("Type /exit to leave voice mode.\n")

    try:
        while True:
            # 1. Ready state: prompt user to start recording or type a command
            try:
                print_fn("[Ready]")
                user_input = input_fn("> ").strip()
            except (KeyboardInterrupt, EOFError):
                print_fn("\n[Exited Voice Mode]\n")
                break

            # Handle commands at the ready prompt
            if user_input.lower() in ("/exit", "/quit"):
                print_fn("[Exited Voice Mode]\n")
                break
            elif user_input.lower() == "/lang" or user_input.lower().startswith("/lang "):
                _handle_lang(user_input, active_stt, print_fn)
                continue
            elif user_input.lower() == "/devices":
                _display_devices(dev_mgr, print_fn)
                continue
            elif user_input.lower() == "/models":
                _display_models(active_stt, print_fn)
                continue
            elif user_input.lower() == "/voices":
                _display_voices(active_tts, print_fn)
                continue
            elif user_input.lower().startswith("/speak"):
                _handle_speak(user_input, active_tts, print_fn)
                continue
            elif user_input.lower() == "/play":
                _handle_playback(session_manager, print_fn)
                continue
            elif user_input.lower() == "/help":
                print_fn("Voice Mode Commands:")
                print_fn("  <ENTER>       Start recording turn")
                print_fn("  /lang [code]  View or set STT language (auto, ja, en)")
                print_fn("  /play         Play back the most recently recorded audio")
                print_fn("  /speak <text> Synthesize and play Japanese text through speakers")
                print_fn("  /voices       List available VOICEVOX voices, styles, and terms")
                print_fn("  /devices      List available microphones and speakers")
                print_fn("  /models       Inspect whisper.cpp STT models and availability")
                print_fn("  /exit         Return to standard text chat\n")
                continue
            elif user_input.startswith("/"):
                print_fn(f"[Unknown voice command '{user_input}'. Type /help for options.]\n")
                continue
            elif user_input:
                print_fn("[Note] In Voice Mode, press ENTER with empty input to record, or type /exit.\n")
                continue

            # 2. User pressed ENTER on empty input -> Start Recording
            try:
                ctrl.start_listening()
            except VoiceSessionError as exc:
                print_fn(f"\n[Audio Error] {exc}\n")
                continue

            # 3. Recording state: prompt user to press ENTER again to stop
            print_fn("[Recording... Press ENTER to finish]")
            try:
                stop_input = input_fn("> ").strip()
            except (KeyboardInterrupt, EOFError):
                ctrl.cancel_listening()
                print_fn("\n[Recording cancelled by user]\n")
                continue

            if stop_input.lower() == "/cancel":
                ctrl.cancel_listening()
                print_fn("[Recording cancelled]\n")
                continue

            # 4. Stop Recording & Process Turn
            if ctrl.conversation_engine is not None and ctrl.transcription_service is not None:
                def _on_rec_stopped(duration: float) -> None:
                    print_fn("[Recording stopped]")
                    print_fn(f"[Audio captured: {duration:.1f} seconds]")
                    print_fn("[Transcribing (whisper.cpp)...]")

                def _on_rec(text: str, lang: str) -> None:
                    print_fn(f"[Recognized ({lang})]: {text}\n")
                    print_fn("[Thinking (Amane / local model)...]")

                def _on_resp(resp: str) -> None:
                    print_fn(f"\nAmane: {resp}\n")
                    if is_synthesizable_by_voicevox(resp):
                        print_fn("[Synthesizing (VOICEVOX)...]")
                    else:
                        print_fn("[Spoken English synthesis is not configured for M4. Text response shown above.]\n")

                def _on_spk(attr: str) -> None:
                    print_fn(f"[{attr}] [Speaking...]")

                turn = ctrl.process_turn(
                    on_recognized=_on_rec,
                    on_response=_on_resp,
                    on_speaking=_on_spk,
                    on_recording_stopped=_on_rec_stopped,
                )

                if turn.success:
                    if turn.spoken:
                        print_fn(
                            f"[Turn Complete: STT {turn.stt_latency_seconds:.2f}s, "
                            f"LLM {turn.llm_latency_seconds:.2f}s, "
                            f"TTS {turn.tts_latency_seconds:.2f}s, "
                            f"Audio {turn.playback_duration_seconds:.2f}s]\n"
                        )
                    else:
                        print_fn(
                            f"[Turn Complete: STT {turn.stt_latency_seconds:.2f}s, "
                            f"LLM {turn.llm_latency_seconds:.2f}s]\n"
                        )
                else:
                    if turn.error_message:
                        print_fn(f"[Turn Warning: {turn.error_message}]\n")

            else:
                # Fallback: STT-only turn (when conversation engine is not wired)
                try:
                    audio = session_manager.stop_recording()
                    duration = session_manager.last_duration_seconds
                    print_fn("[Recording stopped]")
                    print_fn(f"[Audio captured: {duration:.1f} seconds]")

                    if active_stt is not None:
                        if not active_stt.runtime.is_available():
                            print_fn("[STT unavailable: whisper.cpp runtime not installed]\n")
                        else:
                            print_fn("[Transcribing...]")
                            result = active_stt.transcribe_audio(
                                audio, sample_rate=session_manager.sample_rate
                            )
                            if result.success:
                                if result.has_speech:
                                    print_fn(f"[Recognized ({result.language})]: {result.text}\n")
                                else:
                                    print_fn("[No speech detected]\n")
                            else:
                                print_fn(f"[Transcription Error: {result.error_message}]\n")
                    else:
                        print_fn("[STT disabled]\n")
                except AudioTooShortError as exc:
                    print_fn(f"[Recording discarded: {exc}]\n")
                except VoiceSessionError as exc:
                    print_fn(f"[Audio Capture Error] {exc}\n")

    finally:
        ctrl.reset()


def _handle_lang(
    user_input: str,
    transcription_service: AudioTranscriptionService | None,
    print_fn: Callable[[str], None],
) -> None:
    """Handle /lang [code] command in voice mode."""
    if transcription_service is None:
        print_fn("\n[STT is disabled or not configured]\n")
        return

    parts = user_input.strip().split(maxsplit=1)
    if len(parts) == 1:
        curr = transcription_service.language
        desc = SUPPORTED_STT_LANGUAGES.get(curr.lower(), curr)
        print_fn(f"\n[Current STT language: {curr} ({desc})]\n")
        return

    new_lang = parts[1].strip().lower()
    if new_lang not in SUPPORTED_STT_LANGUAGES:
        valid_opts = ", ".join(SUPPORTED_STT_LANGUAGES.keys())
        print_fn(f"\n[Invalid language '{parts[1].strip()}'. Supported: {valid_opts}]\n")
        return

    transcription_service.set_language(new_lang)
    desc = SUPPORTED_STT_LANGUAGES[new_lang]
    print_fn(f"\n[STT language set to: {new_lang} ({desc})]\n")


def _display_devices(dev_mgr: AudioDeviceManager, print_fn: Callable[[str], None]) -> None:
    """Print enumerated audio input and output devices."""
    inputs = dev_mgr.list_input_devices()
    outputs = dev_mgr.list_output_devices()

    print_fn("\nAvailable Audio Input Devices (Microphones):")
    if not inputs:
        print_fn("  [No input devices detected]")
    for dev in inputs:
        marker = " [DEFAULT]" if dev.is_default_input else ""
        print_fn(f"  [{dev.id}] {dev.name} ({dev.host_api}, {dev.max_input_channels}ch){marker}")

    print_fn("\nAvailable Audio Output Devices (Speakers):")
    if not outputs:
        print_fn("  [No output devices detected]")
    for dev in outputs:
        marker = " [DEFAULT]" if dev.is_default_output else ""
        print_fn(f"  [{dev.id}] {dev.name} ({dev.host_api}, {dev.max_output_channels}ch){marker}")
    print_fn("")


def _display_models(
    transcription_service: AudioTranscriptionService | None,
    print_fn: Callable[[str], None],
) -> None:
    """Print available and known whisper.cpp models."""
    if transcription_service is None:
        print_fn("\n[STT is disabled or not configured]\n")
        return

    mgr = transcription_service.model_manager
    models = mgr.list_known_models()
    active_model = transcription_service.model_name

    print_fn("\nwhisper.cpp Models Catalog:")
    print_fn(f"Storage Directory: {mgr.models_dir}")
    for m in models:
        active_tag = " [ACTIVE]" if m["name"] == active_model else ""
        installed_tag = "INSTALLED" if m["installed"] else "NOT DOWNLOADED"
        print_fn(
            f"  * {m['name']} ({m['size_mb']} MB) [{installed_tag}]{active_tag}\n"
            f"    {m['description']}"
        )
    print_fn("\nTo download a model, run: amane --download-stt-model <model_name>\n")


def _display_voices(synthesis_service: Any | None, print_fn: Callable[[str], None]) -> None:
    """Print available VOICEVOX speakers, styles, and attribution terms."""
    if synthesis_service is not None and hasattr(synthesis_service, "speaker_manager"):
        print_fn("\n" + synthesis_service.speaker_manager.format_speakers_table() + "\n")
    else:
        from amane.voice.tts_speaker_manager import VoicevoxSpeakerManager

        print_fn("\n" + VoicevoxSpeakerManager().format_speakers_table() + "\n")


def _handle_speak(
    user_input: str,
    synthesis_service: Any | None,
    print_fn: Callable[[str], None],
) -> None:
    """Handle /speak <text> command in voice mode."""
    text = user_input[6:].strip()
    if not text:
        print_fn("Usage: /speak <japanese text>\n")
        return

    if synthesis_service is None:
        print_fn("[TTS Warning: Speech synthesis service is not configured or disabled.]\n")
        return

    print_fn(f'[Synthesizing: "{text}"...]')
    result = synthesis_service.synthesize_and_play(text=text, blocking=True)
    if result.success:
        print_fn(
            f"[{result.attribution}] "
            f"(Latency: {result.latency_seconds:.2f}s, Audio: {result.duration_seconds:.2f}s, 24kHz mono)\n"
        )
    else:
        print_fn(f"[TTS Error: {result.error_message}]\n")


def _handle_playback(session_manager: VoiceSessionManager, print_fn: Callable[[str], None]) -> None:
    """Play the last recorded audio buffer."""
    if session_manager.last_recording is None or len(session_manager.last_recording) == 0:
        print_fn("[No audio recorded yet to play. Press ENTER to record first.]\n")
        return

    duration = session_manager.last_duration_seconds
    print_fn(f"[Playing recorded audio ({duration:.1f}s)... Press Ctrl+C to cancel]")
    try:
        session_manager.play_recorded(blocking=True)
        print_fn("[Playback finished]\n")
    except KeyboardInterrupt:
        session_manager.stop_playback()
        print_fn("\n[Playback cancelled]\n")
    except VoiceSessionError as exc:
        print_fn(f"[Playback Error] {exc}\n")
