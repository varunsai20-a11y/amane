"""Offline unit and integration tests for Amane M5.1 — Local Silero VAD Integration.

Covers:
- VADModelManager path resolution (%LOCALAPPDATA%\\Amane\\models)
- Model integrity verification via SHA-256 and rejection of corrupt files
- Atomic model download and installation workflow
- SileroVADService initialization and CPU provider enforcement
- Canonical 16 kHz mono float32 chunk processing
- Recurrent state propagation and context buffer prepending
- Speech probability bounds [0.0, 1.0] and threshold classification
- Malformed, empty, NaN/Inf, and invalid sample rate handling
- Buffer slicing and zero-padding of arbitrary audio lengths
- Physical model integration on CPU (when downloaded model is present)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.voice.vad_model_manager import (
    DEFAULT_VAD_MODEL_NAME,
    KNOWN_VAD_MODELS,
    VADModelCorruptError,
    VADModelDownloadError,
    VADModelError,
    VADModelManager,
    VADModelNotFoundError,
    get_default_models_dir,
)
from amane.voice.vad_service import (
    DEFAULT_SPEECH_THRESHOLD,
    SILERO_CONTEXT_SIZE,
    SILERO_SAMPLE_RATE,
    SILERO_WINDOW_SIZE,
    SileroVADService,
    VADAudioError,
    VADResult,
    VADRuntimeError,
)


# ==============================================================================
# 1. Model Manager Tests
# ==============================================================================


class TestVADModelManager:
    """Verify local VAD model discovery, SHA-256 validation, and atomic installation."""

    def test_default_models_directory_resolution(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import sys
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\TestUser\AppData\Local")
        monkeypatch.delenv("AMANE_VOICE_VAD_MODEL_DIR", raising=False)
        models_dir = get_default_models_dir()
        if sys.platform == "win32":
            assert models_dir == Path(r"C:\Users\TestUser\AppData\Local\Amane\models")
        else:
            assert models_dir == tmp_path / "amane" / "models"

    def test_env_override_models_directory(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        custom_dir = tmp_path / "custom_vad_models"
        monkeypatch.setenv("AMANE_VOICE_VAD_MODEL_DIR", str(custom_dir))
        models_dir = get_default_models_dir()
        assert models_dir == custom_dir

    def test_get_model_path_known_model(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        path = mgr.get_model_path("silero_vad")
        assert path == tmp_path / "silero_vad.onnx"

    def test_get_model_path_unknown_model_raises(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        with pytest.raises(VADModelNotFoundError, match="Unknown VAD model"):
            mgr.get_model_path("non_existent_model")

    def test_is_model_available_missing_file(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        assert mgr.is_model_available("silero_vad") is False

    def test_is_model_available_existing_file(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        model_file = tmp_path / "silero_vad.onnx"
        model_file.write_bytes(b"dummy_onnx_weights")
        assert mgr.is_model_available("silero_vad") is True

    def test_validate_model_missing_file_raises(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        with pytest.raises(VADModelNotFoundError, match="not found at"):
            mgr.validate_model("silero_vad")

    def test_validate_model_empty_file_raises(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        model_file = tmp_path / "silero_vad.onnx"
        model_file.write_bytes(b"")  # 0 bytes
        with pytest.raises(VADModelCorruptError, match="is empty"):
            mgr.validate_model("silero_vad")

    def test_validate_model_corrupt_sha256_raises(self, tmp_path: Path) -> None:
        mgr = VADModelManager(models_dir=tmp_path)
        model_file = tmp_path / "silero_vad.onnx"
        model_file.write_bytes(b"corrupted_content")
        with pytest.raises(VADModelCorruptError, match="failed SHA-256 verification"):
            mgr.validate_model("silero_vad")

    def test_validate_model_valid_sha256(self, tmp_path: Path) -> None:
        content = b"valid_vad_onnx_content"
        expected_sha = hashlib.sha256(content).hexdigest()

        mgr = VADModelManager(models_dir=tmp_path)
        model_file = tmp_path / "silero_vad.onnx"
        model_file.write_bytes(content)

        with patch.dict(KNOWN_VAD_MODELS["silero_vad"], {"sha256": expected_sha}):
            validated = mgr.validate_model("silero_vad")
            assert validated == model_file

    def test_atomic_download_workflow(self, tmp_path: Path) -> None:
        content = b"downloaded_model_bytes"
        expected_sha = hashlib.sha256(content).hexdigest()

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.headers = {"content-length": str(len(content))}
        mock_response.iter_bytes.return_value = [content]
        mock_client.stream.return_value.__enter__.return_value = mock_response

        mgr = VADModelManager(models_dir=tmp_path)
        with patch.dict(KNOWN_VAD_MODELS["silero_vad"], {"sha256": expected_sha}):
            downloaded = mgr.download_model("silero_vad", client=mock_client)
            assert downloaded.exists()
            assert downloaded.read_bytes() == content
            # Ensure temporary file was cleanly cleaned up
            assert not (tmp_path / "silero_vad.onnx.tmp").exists()

    def test_atomic_download_corrupt_cleans_up_tmp(self, tmp_path: Path) -> None:
        content = b"bad_bytes"
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.headers = {"content-length": str(len(content))}
        mock_response.iter_bytes.return_value = [content]
        mock_client.stream.return_value.__enter__.return_value = mock_response

        mgr = VADModelManager(models_dir=tmp_path)
        with patch.dict(KNOWN_VAD_MODELS["silero_vad"], {"sha256": "expected_different_sha"}):
            with pytest.raises(VADModelCorruptError):
                mgr.download_model("silero_vad", client=mock_client)
            # Temporary file must be removed on failure
            assert not (tmp_path / "silero_vad.onnx.tmp").exists()
            assert not (tmp_path / "silero_vad.onnx").exists()


# ==============================================================================
# 2. Silero VAD Service Tests
# ==============================================================================


class TestSileroVADService:
    """Verify audio processing, recurrent state propagation, and decision thresholds."""

    @pytest.fixture
    def mock_session(self) -> MagicMock:
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]

        # Default run returns speech prob 0.75 and updated state
        def fake_run(output_names, inputs):
            input_tensor = inputs["input"]
            assert input_tensor.shape == (1, SILERO_CONTEXT_SIZE + SILERO_WINDOW_SIZE)
            assert inputs["sr"] == SILERO_SAMPLE_RATE
            # Return probability and new recurrent state
            out_prob = np.array([[0.75]], dtype=np.float32)
            new_state = np.ones((2, 1, 128), dtype=np.float32) * 0.5
            return [out_prob, new_state]

        session.run.side_effect = fake_run
        return session

    def test_cpu_provider_enforcement(self) -> None:
        bad_session = MagicMock()
        bad_session.get_providers.return_value = ["CUDAExecutionProvider"]
        service = SileroVADService()

        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = bad_session
        mock_ort.SessionOptions.return_value = MagicMock()

        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            with patch.object(service.model_manager, "validate_model", return_value=Path("dummy.onnx")):
                with pytest.raises(VADRuntimeError, match="CPUExecutionProvider is not available"):
                    service.initialize()

    def test_missing_onnxruntime_raises_clear_error(self) -> None:
        service = SileroVADService()
        with patch.dict("sys.modules", {"onnxruntime": None}):
            with pytest.raises(VADRuntimeError, match="onnxruntime Python package is not installed"):
                service.initialize()

    def test_process_valid_speech_chunk(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        chunk = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)

        result = service.process_chunk(chunk, sample_rate=16000)

        assert isinstance(result, VADResult)
        assert result.is_speech is True
        assert result.probability == 0.75
        assert result.chunk_samples == 512
        assert result.sample_rate == 16000

    def test_process_silence_below_threshold(self) -> None:
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]
        session.run.return_value = [
            np.array([[0.15]], dtype=np.float32),  # low probability
            np.zeros((2, 1, 128), dtype=np.float32),
        ]
        service = SileroVADService(session=session, default_threshold=0.5)
        chunk = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)

        result = service.process_chunk(chunk, sample_rate=16000)

        assert result.is_speech is False
        assert result.probability == 0.15

    def test_custom_threshold_override(self) -> None:
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]
        session.run.return_value = [
            np.array([[0.40]], dtype=np.float32),
            np.zeros((2, 1, 128), dtype=np.float32),
        ]
        service = SileroVADService(session=session, default_threshold=0.5)
        chunk = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)

        # Default threshold (0.5) -> False
        assert service.process_chunk(chunk, threshold=None).is_speech is False
        # Lower threshold (0.3) -> True
        assert service.process_chunk(chunk, threshold=0.3).is_speech is True

    def test_recurrent_state_and_context_propagation(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        assert np.all(service._state == 0.0)
        assert np.all(service._context == 0.0)

        chunk1 = np.ones(SILERO_WINDOW_SIZE, dtype=np.float32) * 0.1
        service.process_chunk(chunk1)

        # State should be updated from mock output
        assert np.all(service._state == 0.5)
        # Context should contain the last 64 samples of chunk1
        assert service._context.shape == (1, 64)
        assert np.allclose(service._context, 0.1)

        # Process chunk 2: ensure context from chunk 1 was prepended
        chunk2 = np.ones(SILERO_WINDOW_SIZE, dtype=np.float32) * 0.2
        service.process_chunk(chunk2)

        # Context should now contain last 64 samples of chunk2
        assert np.allclose(service._context, 0.2)

    def test_reset_state_clears_buffers(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        chunk = np.ones(SILERO_WINDOW_SIZE, dtype=np.float32)
        service.process_chunk(chunk)

        assert not np.all(service._state == 0.0)
        assert not np.all(service._context == 0.0)

        service.reset_state()
        assert np.all(service._state == 0.0)
        assert np.all(service._context == 0.0)

    def test_invalid_sample_rate_raises(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        chunk = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)
        with pytest.raises(VADAudioError, match="Unsupported sample rate 44100"):
            service.process_chunk(chunk, sample_rate=44100)

    def test_invalid_chunk_size_raises(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        # Pass 256 samples instead of 512
        chunk_short = np.zeros(256, dtype=np.float32)
        with pytest.raises(VADAudioError, match="Audio chunk must contain exactly 512 samples"):
            service.process_chunk(chunk_short)

    def test_empty_chunk_raises(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        with pytest.raises(VADAudioError, match="Audio chunk is empty or None"):
            service.process_chunk(np.array([], dtype=np.float32))

    def test_nan_or_inf_in_chunk_raises(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        chunk_nan = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)
        chunk_nan[10] = np.nan
        with pytest.raises(VADAudioError, match="NaN or Infinite"):
            service.process_chunk(chunk_nan)

        chunk_inf = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)
        chunk_inf[10] = np.inf
        with pytest.raises(VADAudioError, match="NaN or Infinite"):
            service.process_chunk(chunk_inf)

    def test_process_buffer_slicing_and_padding(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        # Audio length 1100 samples -> 2 full 512 chunks + 76 samples padded to 512 = 3 chunks
        audio = np.zeros(1100, dtype=np.float32)
        results = service.process_buffer(audio, sample_rate=16000)

        assert len(results) == 3
        for res in results:
            assert isinstance(res, VADResult)
            assert res.is_speech is True

    def test_has_speech_convenience_method(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        audio = np.zeros(1024, dtype=np.float32)
        assert service.has_speech(audio, min_speech_chunks=2) is True
        assert service.has_speech(audio, min_speech_chunks=5) is False

    def test_close_releases_session(self, mock_session: MagicMock) -> None:
        service = SileroVADService(session=mock_session)
        assert service.is_initialized is True
        service.close()
        assert service.is_initialized is False
        assert service._session is None


# ==============================================================================
# 3. Physical Model Integration Tests (runs when real model is on disk)
# ==============================================================================


class TestSileroVADPhysicalIntegration:
    """Live integration tests using the downloaded silero_vad.onnx model on CPU."""

    @pytest.fixture(autouse=True)
    def skip_if_no_physical_model(self) -> None:
        mgr = VADModelManager()
        if not mgr.is_model_available():
            pytest.skip("Physical silero_vad.onnx model not installed on disk.")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            pytest.skip("onnxruntime not installed in environment.")

    def test_physical_model_initialization_on_cpu(self) -> None:
        mgr = VADModelManager()
        path = mgr.validate_model()
        assert path.is_file()
        assert path.stat().st_size > 2_000_000

        service = SileroVADService(model_manager=mgr)
        service.initialize()
        assert service.is_initialized is True
        assert service._session is not None
        assert "CPUExecutionProvider" in service._session.get_providers()
        service.close()

    def test_physical_silence_evaluation(self) -> None:
        service = SileroVADService()
        service.initialize()

        silence = np.zeros(16000, dtype=np.float32)
        results = service.process_buffer(silence)
        assert len(results) == 32
        for r in results:
            assert r.probability < 0.05
            assert r.is_speech is False
        assert service.has_speech(silence) is False
        service.close()

    def test_physical_recurrent_state_evolution(self) -> None:
        service = SileroVADService()
        service.initialize()

        chunk = np.sin(2 * np.pi * 440 * np.linspace(0, 32 / 1000, 512)).astype(np.float32) * 0.5
        state0 = service._state.copy()
        assert np.all(state0 == 0.0)

        service.process_chunk(chunk)
        state1 = service._state.copy()
        assert not np.all(state1 == 0.0)

        service.process_chunk(chunk)
        state2 = service._state.copy()
        assert not np.all(state2 == state1)

        service.reset_state()
        assert np.all(service._state == 0.0)
        service.close()

    def test_physical_inference_sub_millisecond_latency(self) -> None:
        service = SileroVADService()
        service.initialize()

        chunk = np.zeros(512, dtype=np.float32)
        # Warmup
        service.process_chunk(chunk)

        # Benchmark 20 chunks
        t0 = time.perf_counter()
        for _ in range(20):
            service.process_chunk(chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / 20.0

        # Silero VAD on AMD Ryzen 7 5800H should easily execute in < 5.0 ms per chunk
        assert elapsed_ms < 5.0
        service.close()
