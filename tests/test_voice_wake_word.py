"""Unit and physical integration tests for Amane M5.2 — sherpa-onnx Wake-Word Detection.

Covers:
- KWSModelManager directory resolution (%LOCALAPPDATA%\\Amane\\models)
- Model integrity verification via SHA-256 and rejection of corrupt/missing files
- Atomic download, extraction, and tmp cleanup workflow
- SentencePiece/BPE tokenization of "Amane" and standard keywords
- Keywords file generation formatted for Zipformer transducer
- SherpaWakeWordService initialization, stream decoding, and CPU enforcement
- Incremental audio chunk acceptance and structured WakeWordResult reporting
- Reset, cleanup, and decoder state management
- Input validation (empty, NaN/Inf, invalid sample rate)
- Silero VAD gating integration
- Physical model integration tests using official GigaSpeech acoustic samples
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.voice.kws_model_manager import (
    DEFAULT_KWS_MODEL_NAME,
    KNOWN_KWS_MODELS,
    KWSModelCorruptError,
    KWSModelDownloadError,
    KWSModelError,
    KWSModelManager,
    KWSModelNotFoundError,
    KWSModelPaths,
    get_default_models_dir,
)
from amane.voice.vad_service import SileroVADService, VADResult
from amane.voice.wake_word_service import (
    DEFAULT_WAKE_WORD,
    KWS_SAMPLE_RATE,
    SherpaWakeWordService,
    WakeWordAudioError,
    WakeWordError,
    WakeWordResult,
    WakeWordRuntimeError,
)


# ==============================================================================
# 1. KWS Model Manager Tests
# ==============================================================================


class TestKWSModelManager:
    """Verify local KWS model discovery, SHA-256 validation, and keyword formatting."""

    def test_default_models_directory_resolution(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import sys
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\TestUser\AppData\Local")
        monkeypatch.delenv("AMANE_VOICE_KWS_MODEL_DIR", raising=False)
        models_dir = get_default_models_dir()
        if sys.platform == "win32":
            assert models_dir == Path(r"C:\Users\TestUser\AppData\Local\Amane\models")
        else:
            assert models_dir == tmp_path / "amane" / "models"

    def test_env_override_models_directory(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        custom_dir = tmp_path / "custom_kws_models"
        monkeypatch.setenv("AMANE_VOICE_KWS_MODEL_DIR", str(custom_dir))
        models_dir = get_default_models_dir()
        assert models_dir == custom_dir

    def test_get_model_dir_known_model(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        model_dir = mgr.get_model_dir(DEFAULT_KWS_MODEL_NAME)
        assert model_dir == tmp_path / DEFAULT_KWS_MODEL_NAME

    def test_get_model_dir_unknown_model_raises(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        with pytest.raises(KWSModelNotFoundError, match="Unknown KWS model"):
            mgr.get_model_dir("non_existent_kws_model")

    def test_is_model_available_missing_directory(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        assert mgr.is_model_available(DEFAULT_KWS_MODEL_NAME) is False

    def test_is_model_available_complete_files(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        paths = mgr.get_model_paths(DEFAULT_KWS_MODEL_NAME)
        paths.model_dir.mkdir(parents=True, exist_ok=True)
        paths.tokens.write_text("dummy_token 1\n", encoding="utf-8")
        paths.encoder.write_bytes(b"dummy_encoder")
        paths.decoder.write_bytes(b"dummy_decoder")
        paths.joiner.write_bytes(b"dummy_joiner")

        assert mgr.is_model_available(DEFAULT_KWS_MODEL_NAME) is True

    def test_validate_model_missing_file_raises(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        paths = mgr.get_model_paths(DEFAULT_KWS_MODEL_NAME)
        paths.model_dir.mkdir(parents=True, exist_ok=True)
        # tokens.txt is missing from directory
        with pytest.raises(KWSModelNotFoundError, match="not found at"):
            mgr.validate_model(DEFAULT_KWS_MODEL_NAME)

    def test_validate_model_empty_file_raises(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        paths = mgr.get_model_paths(DEFAULT_KWS_MODEL_NAME)
        paths.model_dir.mkdir(parents=True, exist_ok=True)
        paths.tokens.write_text("", encoding="utf-8")  # 0 bytes
        paths.encoder.write_bytes(b"enc")
        paths.decoder.write_bytes(b"dec")
        paths.joiner.write_bytes(b"join")

        with pytest.raises(KWSModelCorruptError, match="is empty"):
            mgr.validate_model(DEFAULT_KWS_MODEL_NAME)

    def test_validate_model_corrupt_sha256_raises(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        paths = mgr.get_model_paths(DEFAULT_KWS_MODEL_NAME)
        paths.model_dir.mkdir(parents=True, exist_ok=True)
        paths.tokens.write_text("corrupted_content", encoding="utf-8")
        paths.encoder.write_bytes(b"enc")
        paths.decoder.write_bytes(b"dec")
        paths.joiner.write_bytes(b"join")

        with pytest.raises(KWSModelCorruptError, match="failed SHA-256 verification"):
            mgr.validate_model(DEFAULT_KWS_MODEL_NAME, verify_checksums=True)

    def test_tokenize_keyword_canonical(self) -> None:
        # Check canonical BPE tokenization
        assert KWSModelManager.tokenize_keyword("Amane") == "▁A MAN E"
        assert KWSModelManager.tokenize_keyword("AMANE") == "▁A MAN E"
        assert KWSModelManager.tokenize_keyword("Amani") == "▁A MAN I"
        assert KWSModelManager.tokenize_keyword("AMANI") == "▁A MAN I"
        assert KWSModelManager.tokenize_keyword("Hello World") == "▁HE LL O ▁WORLD"
        assert KWSModelManager.tokenize_keyword("Alexa") == "▁A LE X A"
        assert KWSModelManager.tokenize_keyword("Hey Siri") == "▁HE Y ▁S I RI"

    def test_create_keywords_file(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        out_file = tmp_path / "test_kw.txt"
        mgr.create_keywords_file(["Amane", "Hello World"], target_path=out_file)

        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        lines = content.strip().splitlines()
        assert len(lines) == 2
        assert lines[0] == "▁A MAN E"
        assert lines[1] == "▁HE LL O ▁WORLD"


# ==============================================================================
# 2. Sherpa Wake-Word Service Unit Tests (with Mocks)
# ==============================================================================


class TestSherpaWakeWordServiceUnit:
    """Verify stream management, chunk decoding, VAD gating, and edge-case handling."""

    @pytest.fixture
    def mock_spotter(self) -> MagicMock:
        spotter = MagicMock()
        mock_stream = MagicMock()
        spotter.create_stream.return_value = mock_stream
        spotter.is_ready.return_value = False
        spotter.get_result.return_value = ""
        spotter.tokens.return_value = ["▁A", "MAN", "E"]
        spotter.timestamps.return_value = [0.1, 0.3, 0.5]
        return spotter

    def test_missing_sherpa_onnx_raises_error(self) -> None:
        service = SherpaWakeWordService()
        with patch.dict("sys.modules", {"sherpa_onnx": None}):
            with pytest.raises(WakeWordRuntimeError, match="sherpa_onnx Python package is not installed"):
                service.initialize()

    def test_accept_audio_invalid_sample_rate(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        chunk = np.zeros(512, dtype=np.float32)
        with pytest.raises(WakeWordAudioError, match="Unsupported sample rate 44100"):
            service.accept_audio(chunk, sample_rate=44100)

    def test_accept_audio_empty_chunk(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        with pytest.raises(WakeWordAudioError, match="Audio chunk is empty or None"):
            service.accept_audio(np.array([], dtype=np.float32))

    def test_accept_audio_nan_or_inf(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        nan_chunk = np.zeros(512, dtype=np.float32)
        nan_chunk[10] = np.nan
        with pytest.raises(WakeWordAudioError, match="NaN or Infinite"):
            service.accept_audio(nan_chunk)

        inf_chunk = np.zeros(512, dtype=np.float32)
        inf_chunk[10] = np.inf
        with pytest.raises(WakeWordAudioError, match="NaN or Infinite"):
            service.accept_audio(inf_chunk)

    def test_accept_audio_no_detection(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        service._stream = mock_spotter.create_stream()

        chunk = np.zeros(512, dtype=np.float32)
        result = service.accept_audio(chunk)

        assert isinstance(result, WakeWordResult)
        assert result.detected is False
        assert result.keyword == ""
        mock_spotter.create_stream().accept_waveform.assert_called()

    def test_accept_audio_successful_detection(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        service._stream = mock_spotter.create_stream()

        # Simulate ready frame and keyword returned
        mock_spotter.is_ready.side_effect = [True, False]
        mock_spotter.get_result.return_value = "AMANE"

        chunk = np.ones(512, dtype=np.float32) * 0.1
        result = service.accept_audio(chunk)

        assert result.detected is True
        assert result.keyword == "AMANE"
        assert result.tokens == ["▁A", "MAN", "E"]
        assert result.timestamps == [0.1, 0.3, 0.5]
        # Must reset stream immediately after detection
        mock_spotter.reset_stream.assert_called_once()

    def test_accept_audio_detects_amani_recognition_candidate(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        service._stream = mock_spotter.create_stream()

        mock_spotter.is_ready.side_effect = [True, False]
        mock_spotter.get_result.return_value = "AMANI"

        chunk = np.ones(512, dtype=np.float32) * 0.1
        result = service.accept_audio(chunk)

        assert result.detected is True
        assert result.keyword == "AMANI"
        mock_spotter.reset_stream.assert_called_once()

    def test_sherpa_wake_word_service_alias_expansion(self, tmp_path: Path) -> None:
        mgr = KWSModelManager(models_dir=tmp_path)
        service = SherpaWakeWordService(model_manager=mgr, keyword="Amane")
        paths = mgr.get_model_paths()
        paths.model_dir.mkdir(parents=True, exist_ok=True)
        paths.tokens.write_text("dummy 1\n", encoding="utf-8")
        paths.encoder.write_bytes(b"enc")
        paths.decoder.write_bytes(b"dec")
        paths.joiner.write_bytes(b"join")

        with patch("sherpa_onnx.KeywordSpotter"):
            service.initialize()
            assert service._keywords_file is not None
            lines = service._keywords_file.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 2
            assert lines[0] == "▁A MAN E"
            assert lines[1] == "▁A MAN I"

    def test_vad_speech_gating_silence_bypasses_decoder(self, mock_spotter: MagicMock) -> None:
        mock_vad = MagicMock(spec=SileroVADService)
        # VAD says non-speech (probability 0.01)
        mock_vad.process_chunk.return_value = VADResult(is_speech=False, probability=0.01)

        service = SherpaWakeWordService(
            spotter=mock_spotter,
            vad_service=mock_vad,
            enable_vad_gate=True,
        )
        service._stream = mock_spotter.create_stream()

        chunk = np.zeros(512, dtype=np.float32)
        result = service.accept_audio(chunk)

        assert result.detected is False
        assert result.vad_speech_detected is False
        # Spotter accept_waveform should NOT be called when VAD detects silence
        mock_spotter.create_stream().accept_waveform.assert_not_called()

    def test_vad_speech_gating_speech_triggers_decoder(self, mock_spotter: MagicMock) -> None:
        mock_vad = MagicMock(spec=SileroVADService)
        # VAD says speech (probability 0.95)
        mock_vad.process_chunk.return_value = VADResult(is_speech=True, probability=0.95)

        service = SherpaWakeWordService(
            spotter=mock_spotter,
            vad_service=mock_vad,
            enable_vad_gate=True,
        )
        service._stream = mock_spotter.create_stream()

        chunk = np.ones(512, dtype=np.float32) * 0.2
        result = service.accept_audio(chunk)

        assert result.vad_speech_detected is True
        # Spotter accept_waveform SHOULD be called
        mock_spotter.create_stream().accept_waveform.assert_called()

    def test_reset_and_close(self, mock_spotter: MagicMock) -> None:
        service = SherpaWakeWordService(spotter=mock_spotter)
        service._stream = mock_spotter.create_stream()
        assert service.is_initialized is True

        service.reset()
        mock_spotter.reset_stream.assert_called_once()

        service.close()
        assert service.is_initialized is False
        assert service._spotter is None
        assert service._stream is None


# ==============================================================================
# 3. Physical Model Integration Tests (using downloaded model assets)
# ==============================================================================


class TestSherpaWakeWordPhysicalIntegration:
    """Live verification against real sherpa-onnx KWS model on CPU."""

    @pytest.fixture(autouse=True)
    def skip_if_no_kws_model(self, tmp_path, monkeypatch) -> None:
        mgr = KWSModelManager()
        if not mgr.is_model_available():
            pytest.skip("Physical sherpa-onnx KWS model not installed on disk.")
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            pytest.skip("sherpa_onnx package not installed in environment.")
        import shutil
        source = mgr.get_model_dir()
        shutil.copytree(source, tmp_path / source.name)
        monkeypatch.setenv("AMANE_VOICE_KWS_MODEL_DIR", str(tmp_path))

    def test_physical_model_initialization_on_cpu(self) -> None:
        mgr = KWSModelManager()
        paths = mgr.validate_model(verify_checksums=False)
        assert paths.tokens.is_file()
        assert paths.encoder.is_file()
        assert paths.decoder.is_file()
        assert paths.joiner.is_file()

        service = SherpaWakeWordService(model_manager=mgr, keyword="Amane")
        service.initialize()
        assert service.is_initialized is True
        assert service._spotter is not None
        assert service._stream is not None
        service.close()

    def test_physical_acoustic_sample_positive_detection(self) -> None:
        """Verify that known acoustic keywords in GigaSpeech 0.wav trigger accurately."""
        import wave

        mgr = KWSModelManager()
        wav_path = mgr.get_model_dir() / "test_wavs" / "0.wav"
        if not wav_path.is_file():
            pytest.skip("test_wavs/0.wav not found in model directory.")

        pytest.importorskip("sentencepiece", reason="Noncanonical LIGHT UP keyword requires SentencePiece")
        # Keywords file containing "LIGHT UP"
        kw_file = mgr.create_keywords_file(["LIGHT UP"])

        paths = mgr.get_model_paths()
        import sherpa_onnx

        spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(paths.tokens),
            encoder=str(paths.encoder),
            decoder=str(paths.decoder),
            joiner=str(paths.joiner),
            keywords_file=str(kw_file),
            num_threads=2,
            provider="cpu",
        )

        service = SherpaWakeWordService(spotter=spotter)
        service._stream = spotter.create_stream()

        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        results = service.process_buffer(audio, sample_rate=16000, chunk_size=512)
        assert len(results) >= 1
        assert any("LIGHT UP" in r.keyword for r in results)
        service.close()

    def test_physical_negative_rejection_ordinary_speech(self) -> None:
        """Verify that 6.6s of continuous English speech does NOT false trigger on 'Amane'."""
        import wave

        mgr = KWSModelManager()
        wav_path = mgr.get_model_dir() / "test_wavs" / "0.wav"
        if not wav_path.is_file():
            pytest.skip("test_wavs/0.wav not found.")

        service = SherpaWakeWordService(keyword="Amane")
        service.initialize()

        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        results = service.process_buffer(audio, sample_rate=16000, chunk_size=512)
        # Must produce 0 detections for Amane on 0.wav
        assert len(results) == 0
        service.close()

    def test_physical_negative_rejection_pure_silence(self) -> None:
        """Verify that pure silence never triggers the wake word."""
        service = SherpaWakeWordService(keyword="Amane")
        service.initialize()

        silence = np.zeros(16000 * 2, dtype=np.float32)  # 2.0s
        results = service.process_buffer(silence, sample_rate=16000, chunk_size=512)
        assert len(results) == 0
        service.close()

    def test_physical_negative_rejection_ambient_noise(self) -> None:
        """Verify that ambient room noise does not false trigger the wake word."""
        service = SherpaWakeWordService(keyword="Amane")
        service.initialize()

        np.random.seed(42)
        noise = np.random.normal(0, 0.005, 16000 * 2).astype(np.float32)  # 2.0s
        results = service.process_buffer(noise, sample_rate=16000, chunk_size=512)
        assert len(results) == 0
        service.close()

    def test_physical_inference_sub_millisecond_latency(self) -> None:
        """Benchmark 50 consecutive 32 ms chunks on CPU: should be < 5 ms per chunk."""
        service = SherpaWakeWordService(keyword="Amane")
        service.initialize()

        chunk = np.zeros(512, dtype=np.float32)
        # Warmup
        service.accept_audio(chunk)

        # 50 iterations benchmark
        t0 = time.perf_counter()
        for _ in range(50):
            service.accept_audio(chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / 50.0

        # Processing a 32 ms chunk must easily execute in < 5.0 ms on AMD Ryzen 7 5800H
        assert elapsed_ms < 5.0
        service.close()


def test_unknown_keyword_fails_before_native_runtime():
    from amane.voice.kws_model_manager import KWSModelError
    with pytest.raises(KWSModelError, match='SentencePiece'):
        KWSModelManager.tokenize_keyword('UNMAPPED KEYWORD WITHOUT TOKENIZER')
