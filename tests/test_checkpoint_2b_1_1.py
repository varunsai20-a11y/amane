"""Regression and Contract Tests for Checkpoint 2B.1.1: Fix Whisper Runtime API Contract Mismatch.

Verifies:
1. transcribe_audio() successfully invokes runtime without TypeError (both threads and cpu_threads).
2. WhisperCppRuntime.transcribe() accepts threads=N and produces ["-t", str(N)] in CLI arguments.
3. WhisperCppRuntime.transcribe() accepts cpu_threads=N and produces ["-t", str(N)] in CLI arguments.
4. Language configuration ('ja') reaches whisper-cli.exe as ['-l', 'ja'].
5. Language configuration ('en') reaches whisper-cli.exe as ['-l', 'en'].
6. AudioTranscriptionService handles runtime errors cleanly without raising exceptions.
7. DesktopBackendBridge handles runtime transcription failures gracefully and recovers on subsequent recording.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, create_autospec, patch

# Windows ICU preload safeguard must come before PySide6
import amane.desktop  # noqa: F401

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.character_renderer import CharacterState
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository
from amane.voice.stt_runtime import (
    RuntimeExecutionError,
    WhisperCppRuntime,
)
from amane.voice.transcription_service import AudioTranscriptionService, TranscriptionResult


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    """Ensure a singleton QApplication instance exists."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_whisper_runtime_transcribe_accepts_threads_param(tmp_path: Path):
    """Verify WhisperCppRuntime.transcribe accepts 'threads' keyword argument."""
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywav")
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"dummy")

    runtime = WhisperCppRuntime()

    with patch("subprocess.run") as mock_run, \
         patch.object(WhisperCppRuntime, "get_executable_path", return_value=Path("whisper-cli.exe")):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="[00:00:00.000 --> 00:00:02.000] こんにちは\n",
            stderr="",
        )
        # Calling with threads=4
        res = runtime.transcribe(audio_file, model_file, language="ja", threads=4)
        assert res["text"] == "こんにちは"

        called_args = mock_run.call_args[0][0]
        assert "-t" in called_args
        t_index = called_args.index("-t")
        assert called_args[t_index + 1] == "4"


def test_whisper_runtime_transcribe_accepts_cpu_threads_param(tmp_path: Path):
    """Verify WhisperCppRuntime.transcribe accepts legacy 'cpu_threads' keyword argument."""
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywav")
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"dummy")

    runtime = WhisperCppRuntime()

    with patch("subprocess.run") as mock_run, \
         patch.object(WhisperCppRuntime, "get_executable_path", return_value=Path("whisper-cli.exe")):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="[00:00:00.000 --> 00:00:02.000] Hello world\n",
            stderr="",
        )
        # Calling with cpu_threads=8
        res = runtime.transcribe(audio_file, model_file, language="en", cpu_threads=8)
        assert res["text"] == "Hello world"

        called_args = mock_run.call_args[0][0]
        assert "-t" in called_args
        t_index = called_args.index("-t")
        assert called_args[t_index + 1] == "8"


def test_whisper_runtime_language_forwarding_ja_and_en(tmp_path: Path):
    """Verify WhisperCppRuntime forwards language 'ja' and 'en' to CLI flags."""
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywav")
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"dummy")

    runtime = WhisperCppRuntime()

    with patch("subprocess.run") as mock_run, \
         patch.object(WhisperCppRuntime, "get_executable_path", return_value=Path("whisper-cli.exe")):
        mock_run.return_value = MagicMock(returncode=0, stdout="test", stderr="")

        # Test Japanese
        runtime.transcribe(audio_file, model_file, language="ja")
        cmd_ja = mock_run.call_args[0][0]
        assert "-l" in cmd_ja
        assert cmd_ja[cmd_ja.index("-l") + 1] == "ja"

        # Test English
        runtime.transcribe(audio_file, model_file, language="en")
        cmd_en = mock_run.call_args[0][0]
        assert "-l" in cmd_en
        assert cmd_en[cmd_en.index("-l") + 1] == "en"


def test_transcription_service_invokes_runtime_with_autospec():
    """Verify AudioTranscriptionService calls WhisperCppRuntime.transcribe without signature mismatch."""
    # Using create_autospec ensures keyword arguments are strictly validated against real class signature
    mock_runtime = create_autospec(WhisperCppRuntime, instance=True)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.return_value = {
        "text": "おはようございます",
        "language": "ja",
        "segments": [{"from": "00:00:00", "to": "00:00:02", "text": "おはようございます"}],
        "raw_stdout": "[00:00:00.000 --> 00:00:02.000] おはようございます",
    }

    service = AudioTranscriptionService(
        runtime=mock_runtime,
        language="ja",
        cpu_threads=6,
    )

    audio_data = np.ones(16000, dtype=np.float32) * 0.1  # Non-silent
    result = service.transcribe_audio(audio_data, sample_rate=16000, language="ja")

    assert result.success is True
    assert result.text == "おはようございます"
    assert result.language == "ja"
    assert mock_runtime.transcribe.called

    # Check arguments received by runtime.transcribe
    call_kwargs = mock_runtime.transcribe.call_args.kwargs
    assert call_kwargs["language"] == "ja"
    assert call_kwargs.get("threads") == 6 or call_kwargs.get("cpu_threads") == 6


def test_transcription_service_handles_runtime_failure_cleanly():
    """Verify AudioTranscriptionService catches runtime execution errors and returns error TranscriptionResult."""
    mock_runtime = create_autospec(WhisperCppRuntime, instance=True)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.side_effect = RuntimeExecutionError("Runtime process failed with code 1")

    service = AudioTranscriptionService(
        runtime=mock_runtime,
        language="ja",
    )

    audio_data = np.ones(16000, dtype=np.float32) * 0.1
    result = service.transcribe_audio(audio_data, sample_rate=16000)

    assert result.success is False
    assert "process failed" in (result.error_message or "").lower() or "runtime" in (result.error_message or "").lower()


def test_desktop_bridge_recovers_after_transcription_failure(tmp_path: Path):
    """Verify DesktopBackendBridge reports transcription failure and recovers cleanly for subsequent recording."""
    conn = connect_db(":memory:", check_same_thread=False)
    repo = ConversationRepository(conn, own_connection=False)
    mock_provider = MagicMock()
    mock_provider.chat.return_value = "はい、天音です。"
    mock_provider.stream_chat = None

    # Service that fails on first call, succeeds on second call
    mock_runtime = create_autospec(WhisperCppRuntime, instance=True)
    mock_runtime.is_available.return_value = True
    mock_runtime.transcribe.side_effect = [
        RuntimeExecutionError("Simulated Whisper Crash"),
        {
            "text": "こんにちは",
            "language": "ja",
            "segments": [{"from": "00:00:00", "to": "00:00:02", "text": "こんにちは"}],
            "raw_stdout": "[00:00:00.000 --> 00:00:02.000] こんにちは",
        },
    ]

    stt_service = AudioTranscriptionService(runtime=mock_runtime, language="ja")

    mock_session = MagicMock()
    mock_session.sample_rate = 16000
    mock_session.last_duration_seconds = 2.0
    mock_session.start_recording = MagicMock()
    mock_session.stop_recording = MagicMock(return_value=np.ones(16000, dtype=np.float32) * 0.1)

    from amane.desktop.settings import CompanionSettings

    bridge = DesktopBackendBridge(
        repository=repo,
        provider=mock_provider,
        companion_settings=CompanionSettings(custom_settings_path=tmp_path / "settings.json"),
        session_manager=mock_session,
        transcription_service=stt_service,
    )

    messages = []
    bridge.message_received.connect(lambda role, text: messages.append((role, text)))

    # Call 1: Should fail gracefully without crashing
    bridge._process_recorded_audio(np.ones(16000, dtype=np.float32) * 0.1)
    assert any("[Simulated Whisper Crash" in msg[1] or "error" in msg[1].lower() for msg in messages)

    # Call 2: Second recording should succeed and feed conversation
    bridge._process_recorded_audio(np.ones(16000, dtype=np.float32) * 0.1)
    assert any("こんにちは" in msg[1] for msg in messages)
    assert any("天音です" in msg[1] for msg in messages)
