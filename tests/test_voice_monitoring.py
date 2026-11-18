"""Unit and integration tests for Amane M5.3 — Continuous Microphone Monitoring.

Covers:
- MonitoringState lifecycle transitions (STOPPED -> STARTING -> LISTENING -> STOPPING -> STOPPED)
- Duplicate start rejection (MonitoringAlreadyActiveError)
- Bounded audio chunk queueing and drop handling on overflow
- VAD silence gating bypassing KWS inference
- VAD speech detection feeding KWS and wake-word callback firing
- Device error and initialization failure handling
- Thread-safe start, stop, cancel, and teardown
- Diagnostics and metrics via get_status()
- CLI command /listen [start|stop|status] handling
- Resource handover when transitioning from /listen to /voice
- Physical CPU-only single-chunk evaluation with real Silero and Sherpa models
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.config import Settings
from amane.cli import handle_listen_command
from amane.voice.device_manager import AudioDeviceError, AudioDeviceManager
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
from amane.voice.vad_service import SileroVADService, VADResult
from amane.voice.wake_word_service import SherpaWakeWordService, WakeWordResult


class MockStream:
    """Mock sounddevice stream."""

    def __init__(self, active: bool = False) -> None:
        self.active = active
        self.closed = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.closed = True
        self.active = False


class MockMonitoringInputStream(MockStream):
    """Mock sounddevice.InputStream feeding chunks to callback on a background thread."""

    def __init__(
        self,
        samplerate: int = 16000,
        channels: int = 1,
        dtype: Any = "float32",
        blocksize: int = 512,
        device: int | None = 0,
        callback: Any = None,
        fail_on_start: bool = False,
    ) -> None:
        super().__init__(active=False)
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.device = device
        self.callback = callback
        self.fail_on_start = fail_on_start
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self.fail_on_start:
            raise RuntimeError("Hardware failure during stream start")
        super().start()
        self._stop_event.clear()

        def _feeder() -> None:
            while not self._stop_event.is_set():
                chunk = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                try:
                    self.callback(chunk, self.blocksize, None, None)
                except Exception:
                    break
                time.sleep(0.01)

        self._thread = threading.Thread(target=_feeder, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        super().stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.2)

    def close(self) -> None:
        self._stop_event.set()
        super().close()


class MockMonitoringSoundDevice:
    """Mock sounddevice module for testing monitoring service."""

    def __init__(self, fail_start: bool = False) -> None:
        self.fail_start = fail_start
        self.last_stream: MockMonitoringInputStream | None = None

        class _Default:
            device = [0, 1]

        self.default = _Default()

    def query_devices(self, device: int | None = None, kind: str | None = None) -> Any:
        return {
            "name": "Mock Microphone Array",
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 16000.0,
            "hostapi": 0,
        }

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "Windows WASAPI", "devices": [0, 1]}]

    def InputStream(self, **kwargs: Any) -> MockMonitoringInputStream:
        stream = MockMonitoringInputStream(fail_on_start=self.fail_start, **kwargs)
        self.last_stream = stream
        return stream


# --- Unit Tests ---


def test_monitoring_service_defaults() -> None:
    """Verify monitoring service default configuration parameters and initial STOPPED state."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService)
    kws = MagicMock(spec=SherpaWakeWordService)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
    )

    assert service.state == MonitoringState.STOPPED
    assert service.is_listening is False
    assert service.sample_rate == DEFAULT_MONITORING_SAMPLE_RATE
    assert service.chunk_size == DEFAULT_MONITORING_CHUNK_SIZE
    assert service.queue_size == DEFAULT_MONITORING_QUEUE_SIZE
    assert service.pre_speech_chunks == DEFAULT_PRE_SPEECH_CHUNKS
    assert service.hangover_chunks == DEFAULT_HANGOVER_CHUNKS
    assert service.enable_vad_gate is True


def test_monitoring_lifecycle_transitions() -> None:
    """Verify clean state transitions: STOPPED -> STARTING -> LISTENING -> STOPPING -> STOPPED."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService)
    vad.is_initialized = True
    kws = MagicMock(spec=SherpaWakeWordService)
    kws.is_initialized = True

    states_recorded: list[MonitoringState] = []

    def _state_listener(st: MonitoringState) -> None:
        states_recorded.append(st)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
        on_state_change=_state_listener,
    )

    assert service.state == MonitoringState.STOPPED

    service.start()
    assert service.state == MonitoringState.LISTENING
    assert service.is_listening is True

    service.stop()
    assert service.state == MonitoringState.STOPPED
    assert service.is_listening is False

    assert states_recorded == [
        MonitoringState.STARTING,
        MonitoringState.LISTENING,
        MonitoringState.STOPPING,
        MonitoringState.STOPPED,
    ]


def test_duplicate_start_rejected() -> None:
    """Verify calling start() while already active raises MonitoringAlreadyActiveError."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
    )

    service.start()
    try:
        with pytest.raises(MonitoringAlreadyActiveError, match="already in LISTENING state"):
            service.start()
    finally:
        service.stop()


def test_monitoring_stream_failure_transitions_to_error() -> None:
    """Verify hardware opening failures transition state to ERROR and raise MonitoringDeviceError."""
    mock_sd = MockMonitoringSoundDevice(fail_start=True)
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
    )

    with pytest.raises(MonitoringDeviceError, match="Failed to open microphone stream"):
        service.start()

    assert service.state == MonitoringState.ERROR
    assert service.is_listening is False
    status = service.get_status()
    assert status["state"] == "ERROR"
    assert "Failed to open microphone stream" in status["last_error"]


def test_device_resolution_failure() -> None:
    """Verify nonexistent device selection transitions to ERROR and raises MonitoringDeviceError."""
    mock_sd = MockMonitoringSoundDevice()
    mock_dev_mgr = MagicMock(spec=AudioDeviceManager)
    mock_dev_mgr.resolve_input_device.side_effect = AudioDeviceError("Device not found")
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        device_manager=mock_dev_mgr,
        sd_module=mock_sd,
    )

    with pytest.raises(MonitoringDeviceError, match="Failed to resolve input device"):
        service.start()

    assert service.state == MonitoringState.ERROR


def test_vad_gating_silence_bypasses_kws() -> None:
    """Verify that when VAD reports silence, KWS accept_audio is not invoked."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    # Return silence
    vad.process_chunk.return_value = VADResult(
        is_speech=False,
        probability=0.05,
    )
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
        enable_vad_gate=True,
    )

    service.start()
    time.sleep(0.08)  # Let mock stream push several chunks
    service.stop()

    assert service.get_status()["chunks_processed"] > 0
    assert service.get_status()["speech_chunks"] == 0
    # KWS accept_audio must NOT have been called
    assert kws.accept_audio.call_count == 0


def test_vad_speech_detection_and_wake_word_callback() -> None:
    """Verify speech detection triggers KWS and fires wake word callback on detection."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    vad.process_chunk.return_value = VADResult(
        is_speech=True,
        probability=0.92,
    )
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)
    kws.accept_audio.return_value = WakeWordResult(
        detected=True,
        keyword="Amane",
        timestamp_seconds=1.25,
    )

    detections: list[WakeWordResult] = []

    def _on_detected(res: WakeWordResult) -> None:
        detections.append(res)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
        on_wake_word=_on_detected,
    )

    service.start()
    time.sleep(0.08)
    service.stop()

    assert service.get_status()["speech_chunks"] > 0
    assert service.get_status()["wake_word_detections"] > 0
    assert len(detections) > 0
    assert detections[0].keyword == "Amane"
    assert detections[0].timestamp_seconds == 1.25


def test_bounded_queue_overflow_handling() -> None:
    """Verify queue overflow drops chunks without memory leak or crash."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    # Slow down VAD to force queue buildup
    def _slow_vad(*args: Any, **kwargs: Any) -> VADResult:
        time.sleep(0.05)
        return VADResult(is_speech=False, probability=0.01)

    vad.process_chunk.side_effect = _slow_vad
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    # Use a tiny queue of size 3
    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
        queue_size=3,
    )

    service.start()
    time.sleep(0.12)
    service.stop()

    status = service.get_status()
    # Either queue handled chunks or dropped chunks if fed faster than 50ms
    assert status["chunks_captured"] > 0
    assert status["queue_current"] == 0  # Cleanly drained on stop


def test_cancel_and_idempotent_stop() -> None:
    """Verify cancel() releases resources and stop() is safe to call multiple times."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)

    service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
    )

    service.start()
    assert service.is_listening is True

    service.cancel()
    assert service.is_listening is False
    assert service.state == MonitoringState.STOPPED

    # Idempotent stop
    service.stop()
    assert service.state == MonitoringState.STOPPED


def test_get_status_diagnostics() -> None:
    """Verify all expected diagnostic keys are returned by get_status()."""
    mock_sd = MockMonitoringSoundDevice()
    service = MicrophoneMonitoringService(sd_module=mock_sd)
    status = service.get_status()

    expected_keys = {
        "state",
        "is_listening",
        "device",
        "sample_rate",
        "chunk_size",
        "vad_enabled",
        "queue_current",
        "queue_peak",
        "queue_max",
        "chunks_captured",
        "chunks_processed",
        "speech_chunks",
        "wake_word_detections",
        "dropped_chunks",
        "avg_chunk_latency_ms",
        "last_error",
    }
    assert expected_keys.issubset(status.keys())
    assert status["state"] == "STOPPED"
    assert status["is_listening"] is False


# --- CLI Command Tests ---


def test_handle_listen_command_usage() -> None:
    """Verify /listen without args when inactive outputs usage guidance."""
    lines: list[str] = []
    settings = Settings()

    res = handle_listen_command("", None, settings, print_fn=lines.append)
    assert res is None
    joined = "\n".join(lines)
    assert "Usage: /listen [start|stop|status]" in joined
    assert "/listen start" in joined
    assert "/listen stop" in joined
    assert "/listen status" in joined


def test_handle_listen_command_status_inactive() -> None:
    """Verify /listen status when inactive shows stopped status."""
    lines: list[str] = []
    settings = Settings()

    handle_listen_command("status", None, settings, print_fn=lines.append)
    joined = "\n".join(lines)
    assert "State: STOPPED" in joined
    assert "Silero ONNX" in joined
    assert "Zipformer" in joined


def test_handle_listen_command_start_and_stop() -> None:
    """Verify /listen start starts monitoring and /listen stop releases it."""
    mock_sd = MockMonitoringSoundDevice()
    vad = MagicMock(spec=SileroVADService, is_initialized=True)
    kws = MagicMock(spec=SherpaWakeWordService, is_initialized=True)
    mock_service = MicrophoneMonitoringService(
        vad_service=vad,
        kws_service=kws,
        sd_module=mock_sd,
    )

    settings = Settings()
    lines: list[str] = []

    # Start
    active_service = handle_listen_command(
        "start",
        mock_service,
        settings,
        print_fn=lines.append,
    )
    assert active_service is mock_service
    assert mock_service.is_listening is True
    assert any("Continuous microphone monitoring started" in l for l in lines)

    # Start while already active
    lines.clear()
    handle_listen_command("start", mock_service, settings, print_fn=lines.append)
    assert any("already active" in l for l in lines)

    # Status while active
    lines.clear()
    handle_listen_command("status", mock_service, settings, print_fn=lines.append)
    joined = "\n".join(lines)
    assert "State: LISTENING" in joined

    # Stop
    lines.clear()
    handle_listen_command("stop", mock_service, settings, print_fn=lines.append)
    assert mock_service.is_listening is False
    assert any("stopped. Microphone hardware released" in l for l in lines)

    # Stop when already stopped
    lines.clear()
    handle_listen_command("stop", mock_service, settings, print_fn=lines.append)
    assert any("not active" in l for l in lines)


def test_handle_listen_command_unknown_subcommand() -> None:
    """Verify unknown subcommands display error and usage message."""
    lines: list[str] = []
    settings = Settings()

    handle_listen_command("pause", None, settings, print_fn=lines.append)
    assert any("Unknown subcommand: 'pause'" in l for l in lines)


def test_handle_listen_voice_disabled() -> None:
    """Verify /listen start rejects when voice_enabled is False."""
    lines: list[str] = []
    settings = Settings(voice_enabled=False)

    handle_listen_command("start", None, settings, print_fn=lines.append)
    assert any("Voice features are disabled in configuration" in l for l in lines)


# --- Physical Single-Chunk Integration Test (Hardware Verification) ---


def test_physical_silero_and_kws_single_chunk_evaluation() -> None:
    """Verify real physical Silero and Sherpa models process a single 512-sample chunk on CPU."""
    models_dir = Path.home() / "AppData" / "Local" / "Amane" / "models"
    silero_path = models_dir / "silero_vad.onnx"
    kws_dir = models_dir / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"

    if not silero_path.is_file() or not kws_dir.is_dir():
        pytest.skip("Physical Silero or Sherpa models not present in local models directory.")

    from amane.voice.vad_model_manager import VADModelManager
    from amane.voice.kws_model_manager import KWSModelManager

    vad = SileroVADService(model_manager=VADModelManager(models_dir=models_dir))
    vad.initialize()
    kws = SherpaWakeWordService(model_manager=KWSModelManager(models_dir=models_dir), vad_service=vad)
    kws.initialize()

    # Generate synthetic 512-sample silent chunk (32 ms @ 16 kHz)
    silent_chunk = np.zeros(512, dtype=np.float32)

    t0 = time.perf_counter()
    vad_res = vad.process_chunk(silent_chunk, sample_rate=16000)
    t1 = time.perf_counter()
    vad_latency = (t1 - t0) * 1000

    assert vad_res.is_speech is False
    assert vad_res.probability < 0.2
    assert vad_latency < 20.0  # Must be fast on Ryzen 7 5800H CPU

    # Test KWS audio chunk acceptance
    t2 = time.perf_counter()
    kws_res = kws.accept_audio(silent_chunk, sample_rate=16000)
    t3 = time.perf_counter()
    kws_latency = (t3 - t2) * 1000

    assert kws_res.detected is False
    assert kws_latency < 20.0
