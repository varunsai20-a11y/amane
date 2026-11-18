"""Comprehensive unit and integration test suite for Amane M1 Voice Foundation.

Tests:
1. Audio format validation.
2. Buffer duration calculation.
3. Maximum buffer enforcement.
4. Device enumeration.
5. Missing input device.
6. Missing output device.
7. Recording start and stop.
8. Recording cancellation.
9. Empty recording rejection.
10. Extremely short recording rejection.
11. Playback start.
12. Playback cancellation.
13. Repeated start/stop.
14. Exception cleanup.
15. Invalid session transitions.
16. CLI /voice entry and exit.
17. Normal CLI commands remain unaffected.
18. Configuration validation and defaults.
19. M1.1 Default audio device duck-typing and fallback resolution.
20. M1.1 CLI configuration forwarding to audio streams.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any
import numpy as np
import pytest

from amane.config import ConfigurationError, Settings
from amane.voice.audio_buffer import AudioBuffer
from amane.voice.audio_format import (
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
from amane.voice.device_manager import (
    AudioDeviceError,
    AudioDeviceInfo,
    AudioDeviceManager,
    DeviceNotFoundError,
)
from amane.voice.session_manager import (
    AudioSessionState,
    AudioTooShortError,
    InvalidSessionStateError,
    VoiceSessionError,
    VoiceSessionManager,
)


# ===========================================================================
# Test Doubles / Mock Sounddevice Implementation
# ===========================================================================


class MockStream:
    """Mock sounddevice stream."""

    def __init__(self, active: bool = True) -> None:
        self.active = active
        self.closed = False
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True
        self.active = True

    def stop(self) -> None:
        self.stopped = True
        self.active = False

    def close(self) -> None:
        self.closed = True
        self.active = False


class MockInputStream(MockStream):
    """Mock sounddevice.InputStream feeding synthetic frames to callback."""

    def __init__(
        self,
        samplerate: int,
        channels: int,
        dtype: Any,
        device: int | None,
        callback: Any,
        frames_per_buffer: int = 1600,
        fail_on_start: bool = False,
    ) -> None:
        super().__init__(active=False)
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.device = device
        self.callback = callback
        self.frames_per_buffer = frames_per_buffer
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
                chunk = np.full((self.frames_per_buffer, self.channels), 0.05, dtype=np.float32)
                try:
                    self.callback(chunk, self.frames_per_buffer, None, None)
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


class MockInputOutputPair:
    """Mock simulating sounddevice._InputOutputPair on Windows.

    Supports indexed access like pair[0], pair[1], but is explicitly NOT an
    instance of list or tuple, recreating the exact runtime behavior on Windows.
    """

    def __init__(self, in_idx: int, out_idx: int) -> None:
        self._in = in_idx
        self._out = out_idx

    def __getitem__(self, index: int) -> int:
        if index == 0:
            return self._in
        elif index == 1:
            return self._out
        raise IndexError(f"Index out of range: {index}")

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return f"[{self._in}, {self._out}]"


class MockSoundDevice:
    """Mock sounddevice module for deterministic testing."""

    def __init__(self) -> None:
        self.devices = [
            {
                "name": "Microphone (Realtek Audio)",
                "hostapi": 2,
                "max_input_channels": 2,
                "max_output_channels": 0,
                "default_samplerate": 48000.0,
            },
            {
                "name": "Speakers (Realtek Audio)",
                "hostapi": 2,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
            {
                "name": "USB Headset Mic",
                "hostapi": 2,
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 16000.0,
            },
            {
                "name": "USB Headset Out",
                "hostapi": 2,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 44100.0,
            },
        ]
        self.hostapis = [
            {"name": "MME"},
            {"name": "Windows DirectSound"},
            {"name": "Windows WASAPI"},
        ]

        class _Default:
            device = [0, 1]

        self.default = _Default()
        self.active_stream = MockStream(active=False)
        self.last_played_audio: np.ndarray | None = None
        self.last_played_samplerate: int | None = None
        self.last_played_device: int | None = None
        self.play_called = False
        self.stop_called = False
        self.fail_input_start = False

    def query_devices(self) -> list[dict[str, Any]]:
        return self.devices

    def query_hostapis(self) -> list[dict[str, Any]]:
        return self.hostapis

    def InputStream(self, **kwargs: Any) -> MockInputStream:
        return MockInputStream(fail_on_start=self.fail_input_start, **kwargs)

    def play(self, audio: np.ndarray, samplerate: int = 16000, device: int | None = None) -> None:
        self.play_called = True
        self.stop_called = False
        self.last_played_audio = audio
        self.last_played_samplerate = samplerate
        self.last_played_device = device
        self.active_stream = MockStream(active=True)

    def stop(self) -> None:
        self.stop_called = True
        if self.active_stream:
            self.active_stream.stop()

    def get_stream(self) -> MockStream:
        return self.active_stream


# ===========================================================================
# 1. Audio Format Tests
# ===========================================================================


class TestAudioFormat:
    def test_audio_format_validation(self) -> None:
        fmt = AudioFormat(sample_rate=16000, channels=1)
        assert fmt.sample_rate == 16000
        assert fmt.channels == 1

        with pytest.raises(AudioFormatError, match="Sample rate"):
            AudioFormat(sample_rate=4000)

        with pytest.raises(AudioFormatError, match="Sample rate"):
            AudioFormat(sample_rate=96000)

        with pytest.raises(AudioFormatError, match="channel count"):
            AudioFormat(channels=5)

    def test_duration_calculation(self) -> None:
        assert calculate_duration_seconds(16000, 16000) == 1.0
        assert calculate_duration_seconds(8000, 16000) == 0.5
        assert calculate_duration_seconds(0, 16000) == 0.0

        with pytest.raises(AudioFormatError, match="Sample rate must be positive"):
            calculate_duration_seconds(100, 0)

        with pytest.raises(AudioFormatError, match="cannot be negative"):
            calculate_duration_seconds(-50, 16000)

    def test_ensure_mono(self) -> None:
        # 1D already mono
        mono = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        assert np.array_equal(ensure_mono(mono), mono)

        # 2D stereo averaged
        stereo = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
        expected = np.array([0.3, 0.7], dtype=np.float32)
        np.testing.assert_allclose(ensure_mono(stereo), expected, atol=1e-5)

        # 2D 1-channel column
        single_col = np.array([[0.5], [0.9]], dtype=np.float32)
        np.testing.assert_allclose(ensure_mono(single_col), np.array([0.5, 0.9], dtype=np.float32))

        # Empty
        assert ensure_mono(np.zeros(0, dtype=np.float32)).size == 0

    def test_ensure_float32(self) -> None:
        # Int16 normalization
        int16_arr = np.array([32767, -32768, 0], dtype=np.int16)
        normalized = ensure_float32(int16_arr)
        assert normalized.dtype == np.float32
        assert np.isclose(normalized[0], 1.0, atol=1e-4)
        assert np.isclose(normalized[1], -1.0, atol=1e-4)
        assert normalized[2] == 0.0

        # Clipping values > 1.0
        clipped = ensure_float32(np.array([1.5, -2.0, 0.5], dtype=np.float32))
        assert clipped[0] == 1.0
        assert clipped[1] == -1.0
        assert clipped[2] == 0.5


# ===========================================================================
# 2. Audio Buffer Tests
# ===========================================================================


class TestAudioBuffer:
    def test_buffer_append_and_duration(self) -> None:
        buf = AudioBuffer(sample_rate=16000, max_duration_seconds=5.0)
        assert buf.duration_seconds == 0.0
        assert buf.total_samples == 0

        # Append 1 second (16000 samples)
        chunk = np.full(16000, 0.1, dtype=np.float32)
        appended = buf.append(chunk)
        assert appended == 16000
        assert buf.total_samples == 16000
        assert buf.duration_seconds == 1.0

        # Append another 0.5s (8000 samples)
        buf.append(np.full(8000, 0.2, dtype=np.float32))
        assert buf.duration_seconds == 1.5
        audio = buf.get_audio()
        assert len(audio) == 24000
        assert audio.dtype == np.float32

    def test_maximum_buffer_enforcement(self) -> None:
        # 1.0 second max buffer (16000 samples)
        buf = AudioBuffer(sample_rate=16000, max_duration_seconds=1.0)
        assert not buf.is_full

        # Append 12000 samples (0.75s)
        appended1 = buf.append(np.full(12000, 0.1, dtype=np.float32))
        assert appended1 == 12000
        assert not buf.is_full

        # Attempt to append 8000 samples (0.5s); only 4000 should be accepted
        appended2 = buf.append(np.full(8000, 0.2, dtype=np.float32))
        assert appended2 == 4000
        assert buf.is_full
        assert buf.total_samples == 16000
        assert buf.duration_seconds == 1.0

        # Subsequent append rejected
        assert buf.append(np.full(1000, 0.3, dtype=np.float32)) == 0

    def test_buffer_clear_releases_memory(self) -> None:
        buf = AudioBuffer(sample_rate=16000, max_duration_seconds=2.0)
        buf.append(np.full(16000, 0.1, dtype=np.float32))
        assert buf.total_samples == 16000

        buf.clear()
        assert buf.total_samples == 0
        assert buf.duration_seconds == 0.0
        assert len(buf.get_audio()) == 0


# ===========================================================================
# 3. Audio Device Manager Tests
# ===========================================================================


class TestAudioDeviceManager:
    def test_device_enumeration(self) -> None:
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        all_devs = mgr.get_all_devices()
        assert len(all_devs) == 4

        inputs = mgr.list_input_devices()
        assert len(inputs) == 2
        assert inputs[0].name == "Microphone (Realtek Audio)"
        assert inputs[0].is_default_input is True

        outputs = mgr.list_output_devices()
        assert len(outputs) == 2
        assert outputs[0].name == "Speakers (Realtek Audio)"
        assert outputs[0].is_default_output is True

    def test_resolve_devices_success(self) -> None:
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        # Default resolution
        assert mgr.resolve_input_device(None) == 0
        assert mgr.resolve_output_device(None) == 1

        # Integer ID resolution
        assert mgr.resolve_input_device(2) == 2
        assert mgr.resolve_output_device(3) == 3

        # String name prefix resolution
        assert mgr.resolve_input_device("usb headset") == 2
        assert mgr.resolve_output_device("speakers") == 1

    def test_missing_input_and_output_device_errors(self) -> None:
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        with pytest.raises(DeviceNotFoundError, match="No audio input device matching"):
            mgr.resolve_input_device("Nonexistent Microphone")

        with pytest.raises(DeviceNotFoundError, match="No audio output device matching"):
            mgr.resolve_output_device("Nonexistent Speaker")

        with pytest.raises(DeviceNotFoundError, match="has 0 input channels"):
            mgr.resolve_input_device(1)  # ID 1 is output-only speaker

    def test_default_device_custom_indexable_sequence(self) -> None:
        """Verify duck-typed indexed access handles non-list/non-tuple sequences (_InputOutputPair)."""
        mock_sd = MockSoundDevice()
        pair = MockInputOutputPair(2, 3)
        assert not isinstance(pair, (list, tuple))
        mock_sd.default.device = pair
        mgr = AudioDeviceManager(sd_module=mock_sd)

        # Should safely extract 2 for input and 3 for output via duck-typing
        assert mgr.resolve_input_device(None) == 2
        assert mgr.resolve_output_device(None) == 3

    def test_default_device_tuple_and_list_pairs(self) -> None:
        """Verify standard tuple and list pairs resolve correctly."""
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        # Standard list
        mock_sd.default.device = [0, 1]
        assert mgr.resolve_input_device(None) == 0
        assert mgr.resolve_output_device(None) == 1

        # Standard tuple
        mock_sd.default.device = (2, 3)
        assert mgr.resolve_input_device(None) == 2
        assert mgr.resolve_output_device(None) == 3

    def test_default_device_scalar_int(self) -> None:
        """Verify a single scalar integer default device is accepted."""
        mock_sd = MockSoundDevice()
        mock_sd.default.device = 2
        mgr = AudioDeviceManager(sd_module=mock_sd)
        assert mgr.resolve_input_device(None) == 2

    def test_default_device_negative_indices_fallback(self) -> None:
        """Verify negative indices (PortAudio sentinel for no default) fall back to first available device."""
        mock_sd = MockSoundDevice()
        mock_sd.default.device = [-1, -1]
        mgr = AudioDeviceManager(sd_module=mock_sd)

        # Realtek Mic (0) and Realtek Speakers (1) are first available input/output
        assert mgr.resolve_input_device(None) == 0
        assert mgr.resolve_output_device(None) == 1

    def test_default_device_malformed_indices_fallback(self) -> None:
        """Verify malformed, out-of-range, or non-int indices fall back gracefully."""
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        for malformed in [
            ["invalid", "pair"],
            [],
            None,
            [None, None],
            "not_a_pair",
            [True, False],  # booleans should be rejected from int checks
        ]:
            mock_sd.default.device = malformed
            assert mgr.resolve_input_device(None) == 0
            assert mgr.resolve_output_device(None) == 1

    def test_no_input_devices_available_raises_device_not_found(self) -> None:
        """When host has zero input devices, resolve_input_device(None) raises DeviceNotFoundError."""
        mock_sd = MockSoundDevice()
        mock_sd.devices = [
            {
                "name": "Speakers",
                "hostapi": 0,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            }
        ]
        mgr = AudioDeviceManager(sd_module=mock_sd)

        assert mgr.list_input_devices() == []
        assert mgr.get_default_input_device() is None
        with pytest.raises(DeviceNotFoundError, match="No audio input device found"):
            mgr.resolve_input_device(None)

    def test_no_output_devices_available_raises_device_not_found(self) -> None:
        """When host has zero output devices, resolve_output_device(None) raises DeviceNotFoundError."""
        mock_sd = MockSoundDevice()
        mock_sd.devices = [
            {
                "name": "Mic",
                "hostapi": 0,
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 16000.0,
            }
        ]
        mgr = AudioDeviceManager(sd_module=mock_sd)

        assert mgr.list_output_devices() == []
        assert mgr.get_default_output_device() is None
        with pytest.raises(DeviceNotFoundError, match="No audio output device found"):
            mgr.resolve_output_device(None)

    def test_explicit_device_spec_never_falls_back(self) -> None:
        """Explicitly configured device specifications must never be silently substituted."""
        mock_sd = MockSoundDevice()
        mgr = AudioDeviceManager(sd_module=mock_sd)

        with pytest.raises(DeviceNotFoundError, match="not found or has 0 input channels"):
            mgr.resolve_input_device(999)

        with pytest.raises(DeviceNotFoundError, match="No audio input device matching"):
            mgr.resolve_input_device("MissingMic")

        with pytest.raises(DeviceNotFoundError, match="not found or has 0 output channels"):
            mgr.resolve_output_device(999)

        with pytest.raises(DeviceNotFoundError, match="No audio output device matching"):
            mgr.resolve_output_device("MissingSpeaker")


# ===========================================================================
# 4. Audio Input & Capture Tests
# ===========================================================================


class TestAudioInput:
    def test_recording_start_and_stop(self) -> None:
        mock_sd = MockSoundDevice()
        audio_in = AudioInput(
            sample_rate=16000,
            sd_module=mock_sd,
            device_manager=AudioDeviceManager(sd_module=mock_sd),
        )

        assert not audio_in.is_recording
        audio_in.start_recording()
        assert audio_in.is_recording

        time.sleep(0.05)
        assert audio_in.current_duration_seconds > 0.0

        audio = audio_in.stop_recording()
        assert not audio_in.is_recording
        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0

    def test_stream_already_active_error(self) -> None:
        mock_sd = MockSoundDevice()
        audio_in = AudioInput(sd_module=mock_sd)
        audio_in.start_recording()

        with pytest.raises(StreamAlreadyActiveError):
            audio_in.start_recording()

        audio_in.stop_recording()

    def test_recording_cancellation_discards_audio(self) -> None:
        mock_sd = MockSoundDevice()
        audio_in = AudioInput(sd_module=mock_sd)
        audio_in.start_recording()
        time.sleep(0.04)

        audio_in.cancel_recording()
        assert not audio_in.is_recording
        assert len(audio_in.get_captured_audio()) == 0

    def test_exception_cleanup_on_start_failure(self) -> None:
        mock_sd = MockSoundDevice()
        mock_sd.fail_input_start = True
        audio_in = AudioInput(sd_module=mock_sd)

        with pytest.raises(AudioInputError, match="Failed to open microphone stream"):
            audio_in.start_recording()

        assert not audio_in.is_recording


# ===========================================================================
# 5. Audio Output & Playback Tests
# ===========================================================================


class TestAudioOutput:
    def test_playback_start_and_completion(self) -> None:
        mock_sd = MockSoundDevice()
        audio_out = AudioOutput(sd_module=mock_sd)

        tone = np.full(16000, 0.2, dtype=np.float32)
        audio_out.play(tone, sample_rate=16000, blocking=False)
        assert mock_sd.play_called
        assert mock_sd.last_played_samplerate == 16000

        audio_out.stop()
        assert mock_sd.stop_called
        assert not audio_out.is_playing

    def test_playback_cancellation_idempotent(self) -> None:
        mock_sd = MockSoundDevice()
        audio_out = AudioOutput(sd_module=mock_sd)
        audio_out.stop()  # Stop while idle
        assert not audio_out.is_playing

        audio_out.play(np.full(8000, 0.1, dtype=np.float32), blocking=False)
        audio_out.stop()
        audio_out.stop()  # Repeated stop
        assert not audio_out.is_playing


# ===========================================================================
# 6. Session Lifecycle & State Machine Tests
# ===========================================================================


class TestVoiceSessionManager:
    def test_lifecycle_transitions(self) -> None:
        mock_sd = MockSoundDevice()
        audio_in = AudioInput(sample_rate=16000, sd_module=mock_sd)
        audio_out = AudioOutput(sd_module=mock_sd)
        session = VoiceSessionManager(
            audio_input=audio_in,
            audio_output=audio_out,
            min_recording_seconds=0.05,
        )

        assert session.state == AudioSessionState.IDLE

        # Start recording
        session.start_recording()
        assert session.state == AudioSessionState.RECORDING

        # Let mock stream generate frames >= 0.05s
        time.sleep(0.08)

        # Stop recording
        audio = session.stop_recording()
        assert session.state == AudioSessionState.RECORDED
        assert session.last_duration_seconds >= 0.05
        assert len(audio) > 0

        # Playback recorded audio
        session.play_recorded(blocking=False)
        assert session.state == AudioSessionState.PLAYING

        # Stop playback
        session.stop_playback()
        assert session.state in (AudioSessionState.RECORDED, AudioSessionState.IDLE)

        # Reset
        session.reset()
        assert session.state == AudioSessionState.IDLE
        assert session.last_recording is None

    def test_empty_and_short_recording_rejection(self) -> None:
        mock_sd = MockSoundDevice()
        audio_in = AudioInput(sample_rate=16000, sd_module=mock_sd)
        session = VoiceSessionManager(
            audio_input=audio_in,
            min_recording_seconds=0.5,  # Requires at least 0.5s
        )

        session.start_recording()
        # Immediately stop without letting feeder accumulate 0.5s
        with pytest.raises(AudioTooShortError, match="below minimum threshold"):
            session.stop_recording()

        # Session resets to IDLE
        assert session.state == AudioSessionState.IDLE
        assert session.last_recording is None

    def test_invalid_session_transitions(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(
            audio_input=AudioInput(sd_module=mock_sd),
            audio_output=AudioOutput(sd_module=mock_sd),
        )

        # Cannot stop recording from IDLE
        with pytest.raises(InvalidSessionStateError, match="Cannot stop recording while in IDLE"):
            session.stop_recording()

        # Cannot play from IDLE
        with pytest.raises(InvalidSessionStateError, match="Cannot play recorded audio while in IDLE"):
            session.play_recorded()

    def test_cancel_recording_transition(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))
        session.start_recording()
        assert session.state == AudioSessionState.RECORDING

        session.cancel_recording()
        assert session.state == AudioSessionState.IDLE
        assert session.last_recording is None


# ===========================================================================
# 7. CLI Modal /voice Mode Tests
# ===========================================================================


class TestVoiceCLIMode:
    def test_voice_mode_entry_and_exit(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(
            audio_input=AudioInput(sd_module=mock_sd),
            min_recording_seconds=0.01,
        )

        inputs = iter(["/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=session,
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "[Voice Mode Active]" in text
        assert "Press ENTER to start recording." in text
        assert "[Exited Voice Mode]" in text

    def test_voice_mode_recording_turn(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(
            audio_input=AudioInput(sd_module=mock_sd),
            min_recording_seconds=0.01,
        )

        # Sequence: empty string (Enter to start) -> sleep briefly -> empty string (Enter to stop) -> /exit
        def _mock_input(prompt: str) -> str:
            if not hasattr(_mock_input, "call_count"):
                _mock_input.call_count = 0
            _mock_input.call_count += 1

            if _mock_input.call_count == 1:
                return ""  # Press Enter at [Ready] -> Starts recording
            elif _mock_input.call_count == 2:
                time.sleep(0.03)  # Accumulate audio frames
                return ""  # Press Enter at [Recording...] -> Stops recording
            else:
                return "/exit"

        outputs: list[str] = []
        run_voice_mode(
            session_manager=session,
            print_fn=outputs.append,
            input_fn=_mock_input,
        )

        text = "\n".join(outputs)
        assert "[Recording... Press ENTER to finish]" in text
        assert "[Recording stopped]" in text
        assert "[Audio captured:" in text
        assert ("[STT disabled" in text or "[STT not installed yet" in text)

    def test_voice_mode_cancel_recording(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))

        def _mock_input(prompt: str) -> str:
            if not hasattr(_mock_input, "count"):
                _mock_input.count = 0
            _mock_input.count += 1
            if _mock_input.count == 1:
                return ""  # Start
            elif _mock_input.count == 2:
                return "/cancel"  # Cancel
            else:
                return "/exit"

        outputs: list[str] = []
        run_voice_mode(
            session_manager=session,
            print_fn=outputs.append,
            input_fn=_mock_input,
        )

        text = "\n".join(outputs)
        assert "[Recording cancelled]" in text

    def test_voice_mode_devices_command(self) -> None:
        mock_sd = MockSoundDevice()
        session = VoiceSessionManager(audio_input=AudioInput(sd_module=mock_sd))

        inputs = iter(["/devices", "/exit"])
        outputs: list[str] = []

        run_voice_mode(
            session_manager=session,
            device_manager=AudioDeviceManager(sd_module=mock_sd),
            print_fn=outputs.append,
            input_fn=lambda _: next(inputs),
        )

        text = "\n".join(outputs)
        assert "Available Audio Input Devices (Microphones):" in text
        assert "Microphone (Realtek Audio)" in text
        assert "Available Audio Output Devices (Speakers):" in text
        assert "Speakers (Realtek Audio)" in text

    def test_cli_repl_voice_command_forwards_configured_devices(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify /voice in REPL passes configured voice_input_device and voice_output_device."""
        from amane.cli import run_repl
        from amane.storage.db import connect_db
        from amane.storage.repository import ConversationRepository

        settings = Settings(
            voice_enabled=True,
            voice_sample_rate=16000,
            voice_channels=1,
            voice_input_device="Custom Mic",
            voice_output_device="Custom Speaker",
        )
        captured_sessions: list[VoiceSessionManager] = []

        def _mock_run_voice_mode(session_manager: VoiceSessionManager, **kwargs: Any) -> None:
            captured_sessions.append(session_manager)

        monkeypatch.setattr("amane.cli.run_voice_mode", _mock_run_voice_mode)

        conn = connect_db(tmp_path / "repl_voice.db")
        repo = ConversationRepository(conn)

        class DummyProvider:
            def is_available(self) -> bool:
                return True

            def close(self) -> None:
                pass

        inputs = iter(["/voice", "/exit"])
        outputs: list[str] = []
        run_repl(
            provider=DummyProvider(),  # type: ignore
            repository=repo,
            settings=settings,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )

        assert len(captured_sessions) == 1
        mgr = captured_sessions[0]
        assert mgr.audio_input.device == "Custom Mic"
        assert mgr.audio_output.device == "Custom Speaker"

    def test_cli_main_voice_flag_forwards_configured_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify --voice CLI flag passes configured voice_input_device and voice_output_device."""
        from amane.cli import main

        settings = Settings(
            voice_enabled=True,
            voice_input_device=2,
            voice_output_device=3,
        )
        monkeypatch.setattr("amane.cli.Settings.from_env", lambda: settings)

        captured_sessions: list[VoiceSessionManager] = []

        def _mock_run_voice_mode(session_manager: VoiceSessionManager, **kwargs: Any) -> None:
            captured_sessions.append(session_manager)

        monkeypatch.setattr("amane.cli.run_voice_mode", _mock_run_voice_mode)

        exit_code = main(["--voice"])
        assert exit_code == 0
        assert len(captured_sessions) == 1
        mgr = captured_sessions[0]
        assert mgr.audio_input.device == 2
        assert mgr.audio_output.device == 3

    def test_cli_voice_disabled_handling(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify /voice and --voice display error and do not enter voice mode when voice is disabled."""
        from amane.cli import main, run_repl
        from amane.storage.db import connect_db
        from amane.storage.repository import ConversationRepository

        settings = Settings(voice_enabled=False)
        monkeypatch.setattr("amane.cli.Settings.from_env", lambda: settings)

        # 1. Main --voice
        ret = main(["--voice"])
        assert ret == 1

        # 2. REPL /voice
        conn = connect_db(tmp_path / "voice_disabled.db")
        repo = ConversationRepository(conn)

        class DummyProvider:
            def is_available(self) -> bool:
                return True

            def close(self) -> None:
                pass

        inputs = iter(["/voice", "/exit"])
        outputs: list[str] = []
        run_repl(
            provider=DummyProvider(),  # type: ignore
            repository=repo,
            settings=settings,
            input_fn=lambda _: next(inputs),
            print_fn=outputs.append,
        )
        text = "\n".join(outputs)
        assert "Voice mode is disabled in configuration" in text


# ===========================================================================
# 8. Configuration Validation Tests
# ===========================================================================


class TestVoiceConfiguration:
    def test_default_settings(self) -> None:
        settings = Settings()
        assert settings.voice_enabled is True
        assert settings.voice_sample_rate == 16000
        assert settings.voice_channels == 1
        assert settings.voice_max_recording_seconds == 30.0
        assert settings.voice_min_recording_seconds == 0.3
        assert settings.voice_input_device is None
        assert settings.voice_output_device is None

    def test_from_env_voice_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AMANE_VOICE_ENABLED", "false")
        monkeypatch.setenv("AMANE_VOICE_SAMPLE_RATE", "24000")
        monkeypatch.setenv("AMANE_VOICE_CHANNELS", "2")
        monkeypatch.setenv("AMANE_VOICE_MAX_RECORDING_SECONDS", "45.0")
        monkeypatch.setenv("AMANE_VOICE_MIN_RECORDING_SECONDS", "0.5")
        monkeypatch.setenv("AMANE_VOICE_INPUT_DEVICE", "1")
        monkeypatch.setenv("AMANE_VOICE_OUTPUT_DEVICE", "Realtek")

        settings = Settings.from_env()
        assert settings.voice_enabled is False
        assert settings.voice_sample_rate == 24000
        assert settings.voice_channels == 2
        assert settings.voice_max_recording_seconds == 45.0
        assert settings.voice_min_recording_seconds == 0.5
        assert settings.voice_input_device == 1
        assert settings.voice_output_device == "Realtek"

    def test_invalid_voice_settings_raise_error(self) -> None:
        with pytest.raises(ConfigurationError, match="Voice enabled must be a boolean"):
            Settings(voice_enabled="not_a_bool")  # type: ignore

        with pytest.raises(ConfigurationError, match="Voice sample rate must be an integer"):
            Settings(voice_sample_rate=5000)

        with pytest.raises(ConfigurationError, match="Voice channels must be 1 or 2"):
            Settings(voice_channels=4)

        with pytest.raises(ConfigurationError, match="Voice max recording seconds must be a positive number"):
            Settings(voice_max_recording_seconds=-10.0)

        with pytest.raises(ConfigurationError, match="Voice min recording seconds must be a positive number less than max"):
            Settings(voice_min_recording_seconds=35.0, voice_max_recording_seconds=30.0)
