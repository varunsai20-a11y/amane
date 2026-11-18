"""Regression tests for Japanese wake-word benchmark device resolution and missing-device handling."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

# Ensure repository root is on sys.path for script imports
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from amane.voice.device_manager import (
    AudioDeviceError,
    AudioDeviceInfo,
    AudioDeviceManager,
    DeviceNotFoundError,
)
from amane.voice.japanese_wake_word_verifier import JapaneseWakeWordResult, JapaneseWakeWordVerifier
from scripts.verify_japanese_wake_word_accuracy import (
    DEFAULT_NEGATIVE_CONTROL_SPECS,
    format_device_display,
    is_transcription_match,
    resolve_benchmark_device,
    run_controlled_benchmark,
    run_diagnostic_mode,
    run_interactive_physical_benchmark,
    run_physical_negative_controls,
    run_single_utterance_benchmark,
)


@pytest.fixture
def sample_device() -> AudioDeviceInfo:
    return AudioDeviceInfo(
        id=1,
        name="Microphone Array (AMD Audio Device)",
        max_input_channels=2,
        max_output_channels=0,
        default_sample_rate=44100.0,
        host_api="MME",
        is_default_input=True,
        is_default_output=False,
    )


class TestBenchmarkDeviceResolution:
    """Test device resolution under default, explicit, and missing device scenarios."""

    def test_resolve_default_device_when_available(self, sample_device: AudioDeviceInfo) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.return_value = 1
        mgr.list_input_devices.return_value = [sample_device]
        mgr.get_default_input_device.return_value = sample_device

        dev = resolve_benchmark_device(mgr, None)
        assert dev is not None
        assert dev.id == 1
        assert dev.name == "Microphone Array (AMD Audio Device)"
        assert dev.host_api == "MME"

    def test_resolve_default_device_when_none_exist(self) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.side_effect = DeviceNotFoundError("No audio input device found")
        mgr.list_input_devices.return_value = []
        mgr.get_default_input_device.return_value = None

        dev = resolve_benchmark_device(mgr, None)
        assert dev is None

    def test_resolve_explicit_device_by_name(self, sample_device: AudioDeviceInfo) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.return_value = 1
        mgr.list_input_devices.return_value = [sample_device]

        dev = resolve_benchmark_device(mgr, "AMD Audio")
        assert dev is not None
        assert dev.id == 1
        assert dev.name == sample_device.name
        mgr.resolve_input_device.assert_called_once_with("AMD Audio")

    def test_resolve_explicit_device_by_id(self, sample_device: AudioDeviceInfo) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.return_value = 1
        mgr.list_input_devices.return_value = [sample_device]

        dev = resolve_benchmark_device(mgr, 1)
        assert dev is not None
        assert dev.id == 1

    def test_resolve_explicit_device_not_found(self) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.side_effect = DeviceNotFoundError("Device not found")
        mgr.list_input_devices.return_value = []

        dev = resolve_benchmark_device(mgr, "Nonexistent Mic")
        assert dev is None


class TestDeviceDisplayFormatting:
    """Test safe formatting of device details for display."""

    def test_format_valid_device(self, sample_device: AudioDeviceInfo) -> None:
        text = format_device_display(sample_device)
        assert "[1]" in text
        assert "Microphone Array (AMD Audio Device)" in text
        assert "MME" in text

    def test_format_none_device(self) -> None:
        text = format_device_display(None)
        assert text == "[None] No input device detected"

    def test_format_device_with_missing_optional_fields(self) -> None:
        # Construct duck-typed device object missing optional fields
        incomplete_dev = MagicMock(spec=[])
        incomplete_dev.id = 5
        # name and host_api not present
        text = format_device_display(incomplete_dev)
        assert "[5]" in text
        assert "Default Microphone" in text
        assert "Unknown API" in text


class TestBenchmarkMissingDeviceGracefulHandling:
    """Test that the interactive benchmarks handle missing devices without crashing."""

    def test_interactive_benchmark_handles_missing_device(self) -> None:
        mock_verifier = MagicMock()
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.side_effect = DeviceNotFoundError("No audio input device")
        mgr.list_input_devices.return_value = []
        mgr.get_default_input_device.return_value = None

        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording") as mock_start:
            from amane.voice.audio_input import AudioInputError
            mock_start.side_effect = AudioInputError("No microphone available")

            run_interactive_physical_benchmark(
                verifier=mock_verifier,
                trials=1,
                listen_seconds=0.1,
                device_manager=mgr,
            )

    def test_single_utterance_benchmark_handles_missing_device(self) -> None:
        mock_verifier = MagicMock()
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.side_effect = DeviceNotFoundError("No audio input device")
        mgr.list_input_devices.return_value = []
        mgr.get_default_input_device.return_value = None

        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording") as mock_start:
            from amane.voice.audio_input import AudioInputError
            mock_start.side_effect = AudioInputError("No microphone available")

            run_single_utterance_benchmark(
                verifier=mock_verifier,
                trials=1,
                max_wait_seconds=0.1,
                device_manager=mgr,
            )

    def test_physical_negative_controls_handles_missing_device(self) -> None:
        mock_verifier = MagicMock()
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.resolve_input_device.side_effect = DeviceNotFoundError("No audio input device")
        mgr.list_input_devices.return_value = []
        mgr.get_default_input_device.return_value = None

        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording") as mock_start:
            from amane.voice.audio_input import AudioInputError
            mock_start.side_effect = AudioInputError("No microphone available")

            # Must run and complete negative control set safely
            run_physical_negative_controls(
                verifier=mock_verifier,
                device_manager=mgr,
            )


class TestBenchmarkExecutionAndDiagnostics:
    """Test benchmark execution flow, diagnostics reporting, and table rendering."""

    def test_single_utterance_benchmark_success_hit(self, sample_device: AudioDeviceInfo, capsys: pytest.CaptureFixture[str]) -> None:
        mock_verifier = MagicMock()
        hit_result = JapaneseWakeWordResult(
            detected=True,
            keyword="あまね",
            raw_text="あまね",
            normalized_text="あまね",
            latency_ms=48.2,
            speech_duration_s=0.75,
            utterance_samples=12000,
            vad_start_time_s=0.5,
            endpoint_time_s=1.25,
            pre_speech_chunks_retained=10,
            audio_peak=0.12,
            audio_rms=0.03,
        )
        mock_verifier.accept_chunk.return_value = hit_result

        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.get_default_input_device.return_value = sample_device

        dummy_samples = np.full(1024, 0.05, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_samples), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_samples):
            run_single_utterance_benchmark(
                verifier=mock_verifier,
                trials=1,
                max_wait_seconds=0.5,
                device_manager=mgr,
            )

        captured = capsys.readouterr().out
        assert "[HIT]" in captured
        assert "Raw ASR Text:       'あまね'" in captured
        assert "Pre-Speech Chunks:  10 (320 ms)" in captured
        assert "REALISTIC SINGLE-UTTERANCE TRIAL BREAKDOWN" in captured
        assert "Successful Hits:            1/1 (100.0%)" in captured

    def test_single_utterance_benchmark_mismatch_diagnostics(self, sample_device: AudioDeviceInfo, capsys: pytest.CaptureFixture[str]) -> None:
        mock_verifier = MagicMock()
        mismatch_result = JapaneseWakeWordResult(
            detected=False,
            keyword=None,
            raw_text="まね",
            normalized_text="まね",
            latency_ms=45.0,
            speech_duration_s=0.6,
            utterance_samples=9600,
            vad_start_time_s=0.4,
            endpoint_time_s=1.0,
            pre_speech_chunks_retained=10,
            audio_peak=0.08,
            audio_rms=0.02,
        )
        # Returns mismatch endpoint
        mock_verifier.accept_chunk.return_value = mismatch_result

        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.get_default_input_device.return_value = sample_device

        dummy_samples = np.full(1024, 0.05, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_samples), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_samples):
            run_single_utterance_benchmark(
                verifier=mock_verifier,
                trials=1,
                max_wait_seconds=0.1,
                device_manager=mgr,
            )

        captured = capsys.readouterr().out
        assert "[MISSED - ASR MISMATCH]" in captured
        assert "Missed (ASR Mismatch):      1/1" in captured

    def test_physical_negative_controls_table_rendering(self, sample_device: AudioDeviceInfo, capsys: pytest.CaptureFixture[str]) -> None:
        mock_verifier = MagicMock()
        clean_result = JapaneseWakeWordResult(
            detected=False,
            keyword=None,
            raw_text="こんにちは",
            normalized_text="こんにちは",
            latency_ms=50.0,
            speech_duration_s=0.8,
            utterance_samples=12800,
            audio_peak=0.09,
            audio_rms=0.02,
        )
        mock_verifier.accept_chunk.return_value = clean_result
        mock_verifier.verify_audio.return_value = clean_result

        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.get_default_input_device.return_value = sample_device

        dummy_samples = np.full(1024, 0.05, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_samples), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_samples):
            res = run_physical_negative_controls(
                verifier=mock_verifier,
                device_manager=mgr,
                max_wait_seconds=0.1,
            )

        captured = capsys.readouterr().out
        assert "PHYSICAL NEGATIVE CONTROLS TRIAL BREAKDOWN" in captured
        assert "真似をする" in captured
        assert "こんにちは" in captured
        assert "今日の天気はどうですか" in captured
        assert "あたまが痛い" in captured
        assert "ありがとうございます" in captured
        assert "[CLEAN" in captured
        assert "False Activations:                      0/5 (0.0%)" in captured
        assert "Total Clean Wake-Word Rejections:          5/5 (100.0%)" in captured
        assert res["total"] == 5
        assert res["clean_rejections"] == 5
        assert res["false_activations"] == 0

    def test_is_transcription_match_variants(self) -> None:
        assert is_transcription_match("まねをする", "まねをする", ["真似をする", "まねをする", "マネをする"])
        assert is_transcription_match("真似をする", "真似をする", ["真似をする", "まねをする", "マネをする"])
        assert is_transcription_match("頭が痛い", "頭が痛い", ["あたまが痛い", "頭が痛い"])
        assert is_transcription_match("あたまが痛い", "あたまが痛い", ["あたまが痛い", "頭が痛い"])
        assert is_transcription_match("ありがとうございま", "ありがとうございま", ["ありがとうございます", "有難うございます"])
        assert is_transcription_match("こんにちは", "こんにちは", ["こんにちは", "今日は"])
        assert not is_transcription_match("おはようございます", "おはようございます", ["こんにちは", "今日は"])
        assert not is_transcription_match("まね", "まね", ["真似をする", "まねをする"])

    def test_negative_controls_four_way_classification(self, sample_device: AudioDeviceInfo) -> None:
        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.get_default_input_device.return_value = sample_device

        # Case 1: Accurately transcribed clean rejection
        v1 = MagicMock()
        r1 = JapaneseWakeWordResult(
            detected=False, keyword=None, raw_text="こんにちは", normalized_text="こんにちは",
            latency_ms=45.0, speech_duration_s=0.6, utterance_samples=9600,
            vad_start_time_s=0.5, endpoint_time_s=1.1,
        )
        v1.accept_chunk.side_effect = [r1, None, None, None]
        v1.verify_audio.return_value = r1
        dummy_audio = np.full(1024, 0.05, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_audio), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_audio):
            res1 = run_physical_negative_controls(
                v1, device_manager=mgr, max_wait_seconds=0.1,
                specs=[{"phrase": "こんにちは", "desc": "greeting", "accepted_variants": ["こんにちは"]}],
            )
        assert res1["accurate_transcriptions"] == 1
        assert res1["results"][0]["classification"] == "[CLEAN - ACCURATELY TRANSCRIBED]"

        # Case 2: ASR mismatch clean rejection
        v2 = MagicMock()
        r2 = JapaneseWakeWordResult(
            detected=False, keyword=None, raw_text="こんばんは", normalized_text="こんばんは",
            latency_ms=45.0, speech_duration_s=0.6, utterance_samples=9600,
            vad_start_time_s=0.5, endpoint_time_s=1.1,
        )
        v2.accept_chunk.side_effect = [r2, None, None, None]
        v2.verify_audio.return_value = r2
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_audio), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_audio):
            res2 = run_physical_negative_controls(
                v2, device_manager=mgr, max_wait_seconds=0.1,
                specs=[{"phrase": "こんにちは", "desc": "greeting", "accepted_variants": ["こんにちは"]}],
            )
        assert res2["asr_mismatches"] == 1
        assert res2["results"][0]["classification"] == "[CLEAN - ASR MISMATCH]"

        # Case 3: False activation
        v3 = MagicMock()
        r3 = JapaneseWakeWordResult(
            detected=True, keyword="あまね", raw_text="あまね", normalized_text="あまね",
            latency_ms=45.0, speech_duration_s=0.6, utterance_samples=9600,
            vad_start_time_s=0.5, endpoint_time_s=1.1,
        )
        v3.accept_chunk.side_effect = [r3, None, None, None]
        v3.verify_audio.return_value = r3
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_audio), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_audio):
            res3 = run_physical_negative_controls(
                v3, device_manager=mgr, max_wait_seconds=0.1,
                specs=[{"phrase": "真似をする", "desc": "similar", "accepted_variants": ["真似をする"]}],
            )
        assert res3["false_activations"] == 1
        assert res3["results"][0]["classification"] == "[FALSE ACTIVATION]"

        # Case 4: Capture or VAD failure (silence)
        v4 = MagicMock()
        v4.accept_chunk.return_value = None
        v4.verify_audio.return_value = None
        silent_audio = np.zeros(1024, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=silent_audio), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=silent_audio):
            res4 = run_physical_negative_controls(
                v4, device_manager=mgr, max_wait_seconds=0.1,
                specs=[{"phrase": "真似をする", "desc": "similar", "accepted_variants": ["真似をする"]}],
            )
        assert res4["vad_failures"] == 1
        assert res4["results"][0]["classification"] == "[CAPTURE OR VAD FAILURE]"

    def test_run_controlled_benchmark_flow(self, sample_device: AudioDeviceInfo, capsys: pytest.CaptureFixture[str]) -> None:
        mock_verifier = MagicMock()
        hit_res = JapaneseWakeWordResult(
            detected=True, keyword="あまね", raw_text="あまね", normalized_text="あまね",
            latency_ms=52.0, speech_duration_s=0.7, utterance_samples=11200,
        )
        clean_res = JapaneseWakeWordResult(
            detected=False, keyword=None, raw_text="こんにちは", normalized_text="こんにちは",
            latency_ms=48.0, speech_duration_s=0.8, utterance_samples=12800,
        )
        # Alternate returning hit for positive, clean for negative
        mock_verifier.accept_chunk.return_value = hit_res
        mock_verifier.verify_audio.return_value = hit_res

        mgr = MagicMock(spec=AudioDeviceManager)
        mgr.get_default_input_device.return_value = sample_device

        dummy_audio = np.full(1024, 0.05, dtype=np.float32)
        with patch("builtins.input", return_value=""), \
             patch("amane.voice.audio_input.AudioInput.start_recording"), \
             patch("amane.voice.audio_input.AudioInput.get_captured_audio", return_value=dummy_audio), \
             patch("amane.voice.audio_input.AudioInput.stop_recording", return_value=dummy_audio):
            out = run_controlled_benchmark(
                verifier=mock_verifier,
                positive_trials=2,
                max_wait_seconds=0.1,
                device_manager=mgr,
            )

        captured = capsys.readouterr().out
        assert "AMANE OPTION B — FINAL CONTROLLED JAPANESE WAKE-WORD VALIDATION" in captured
        assert "AMANE FINAL CONTROLLED VALIDATION GATE SUMMARY" in captured
        assert "Positive Utterance Hits:" in captured
        assert "Negative False Activations:" in captured
        assert "Negative Clean Rejections:" in captured
        assert "GATE VERDICT:" in captured
        assert "positive" in out
        assert "negative" in out

    def test_diagnostic_mode_synthetic_execution(self, capsys: pytest.CaptureFixture[str]) -> None:
        verifier = JapaneseWakeWordVerifier()
        run_diagnostic_mode(
            verifier=verifier,
            synthetic_phrase="あまね",
            repeats=2,
        )
        captured = capsys.readouterr().out
        assert "REAZONSPEECH REPEAT-INFERENCE & ACOUSTIC DIAGNOSTIC MODE" in captured
        assert "Determinism Check: PASS (100% Identical)" in captured
        assert "DIAGNOSTIC MATRIX SUMMARY TABLE" in captured
        assert "Determinism" in captured
        assert "Preprocessing" in captured
        assert "Decoding" in captured
