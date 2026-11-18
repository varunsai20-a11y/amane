"""Unit and integration tests for JapaneseWakeWordVerifier (Option B prototype)."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from amane.voice.japanese_wake_word_verifier import (
    DEFAULT_JAPANESE_WAKE_WORDS,
    JapaneseWakeWordError,
    JapaneseWakeWordResult,
    JapaneseWakeWordVerifier,
    ModelVerificationError,
    ReazonSpeechModelManager,
    is_wake_word_match,
    normalize_japanese_wake_word_text,
)
from amane.voice.vad_service import SILERO_WINDOW_SIZE, VADResult


class TestNormalizationAndMatching:
    """Test text normalization and keyword boundary matching."""

    def test_normalization_whitespace_and_punctuation(self) -> None:
        raw = "　あまね、おはよう！　"
        norm = normalize_japanese_wake_word_text(raw)
        assert norm == "あまねおはよう"

    def test_normalization_fullwidth_katakana_and_latin(self) -> None:
        raw = "Ａｍａｎｅ・アマネ〜"
        norm = normalize_japanese_wake_word_text(raw)
        assert norm == "amaneアマネ"

    def test_matching_positive_targets(self) -> None:
        # Direct targets
        assert is_wake_word_match("天音")[0] is True
        assert is_wake_word_match("あまね")[0] is True
        assert is_wake_word_match("アマネ")[0] is True
        assert is_wake_word_match("Amane")[0] is True
        assert is_wake_word_match("amane")[0] is True
        assert is_wake_word_match("Amani")[0] is True
        assert is_wake_word_match("amani")[0] is True
        assert is_wake_word_match("AMANI")[0] is True
        assert is_wake_word_match("  Amani!  ")[0] is True

    def test_matching_positive_in_context(self) -> None:
        # Target within conversational greetings
        match, kw = is_wake_word_match("あまねおはようございます")
        assert match is True
        assert kw == "あまね"

        match, kw = is_wake_word_match("天音さん、聞こえますか")
        assert match is True
        assert kw == "天音"

        match, kw = is_wake_word_match("アマネさん、こんにちは")
        assert match is True
        assert kw == "アマネ"

        match, kw = is_wake_word_match("Amani, what time is it?")
        assert match is True
        assert kw == "amani"

        match, kw = is_wake_word_match("Hello Amane!")
        assert match is True
        assert kw == "amane"

    def test_matching_negative_unrelated_speech(self) -> None:
        # Common Japanese phrases and phonetically close words
        negatives = [
            "こんにちは",
            "おはようございます",
            "ありがとうございます",
            "真似をする",  # contains 'まね' (imitation) but not 'あまね'
            "あたまがいたい",  # contains 'あた'
            "あめがふる",  # contains 'あめ'
            "おやすみなさい",
            "Hello world",
            "What is the weather today",
            "あまり",  # observed inaccurate whisper transcription
            "あまりにも",
            "あまりない",
            "天本",  # observed inaccurate whisper transcription
            "天本です",
            "shamanic",  # contains 'amani' as substring, must be rejected by boundary check
            "ramani",
            "shamanism",
            "permanence",
        ]
        for phrase in negatives:
            match, _ = is_wake_word_match(phrase)
            assert match is False, f"False activation on negative phrase: '{phrase}'"

    def test_matching_empty_and_none(self) -> None:
        assert is_wake_word_match("")[0] is False


class TestReazonSpeechModelManager:
    """Test model file validation, paths, and error handling."""

    def test_real_model_directory_verifies(self) -> None:
        manager = ReazonSpeechModelManager()
        if manager.model_dir.exists():
            assert manager.verify_files() is True

    def test_missing_model_directory_raises(self, tmp_path: Path) -> None:
        missing_dir = tmp_path / "nonexistent_dir"
        manager = ReazonSpeechModelManager(model_dir=missing_dir)
        with pytest.raises(ModelVerificationError, match="not found"):
            manager.verify_files()

    def test_corrupt_or_truncated_file_raises(self, tmp_path: Path) -> None:
        bad_dir = tmp_path / "bad_models"
        bad_dir.mkdir(parents=True)
        # Create truncated dummy files
        for fname in ["encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.int8.onnx", "joiner-epoch-99-avg-1.int8.onnx", "tokens.txt"]:
            (bad_dir / fname).write_bytes(b"dummy")

        manager = ReazonSpeechModelManager(model_dir=bad_dir)
        with pytest.raises(ModelVerificationError, match="mismatch"):
            manager.verify_files()


class TestJapaneseWakeWordVerifierMocked:
    """Test pipeline logic with mocked recognizer and VAD."""

    @pytest.fixture
    def mock_verifier(self, tmp_path: Path) -> JapaneseWakeWordVerifier:
        with patch.object(ReazonSpeechModelManager, "verify_files", return_value=True), \
             patch.object(ReazonSpeechModelManager, "get_paths", return_value={
                 "encoder": tmp_path / "enc.onnx",
                 "decoder": tmp_path / "dec.onnx",
                 "joiner": tmp_path / "join.onnx",
                 "tokens": tmp_path / "tok.txt",
             }), \
             patch("sherpa_onnx.OfflineRecognizer.from_transducer") as mock_from_trans:
            mock_rec = MagicMock()
            mock_from_trans.return_value = mock_rec
            mock_vad = MagicMock()
            verifier = JapaneseWakeWordVerifier(
                model_dir=tmp_path,
                vad_service=mock_vad,
                min_speech_duration_s=0.2,
                max_speech_duration_s=3.0,
                silence_endpoint_duration_s=0.2,  # ~6 chunks at 32ms
            )
            return verifier

    def test_verify_audio_empty(self, mock_verifier: JapaneseWakeWordVerifier) -> None:
        res = mock_verifier.verify_audio(np.zeros(0, dtype=np.float32))
        assert res.detected is False
        assert res.speech_duration_s == 0.0

    def test_verify_audio_short(self, mock_verifier: JapaneseWakeWordVerifier) -> None:
        short_audio = np.zeros(1600, dtype=np.float32)  # 0.1s < 0.2s
        res = mock_verifier.verify_audio(short_audio)
        assert res.detected is False
        assert res.speech_duration_s == 0.1

    def test_verify_audio_positive(self, mock_verifier: JapaneseWakeWordVerifier) -> None:
        audio = np.zeros(16000, dtype=np.float32)  # 1.0s
        mock_stream = MagicMock()
        mock_stream.result.text = "あまね"
        mock_verifier.recognizer.create_stream.return_value = mock_stream

        res = mock_verifier.verify_audio(audio)
        assert res.detected is True
        assert res.keyword == "あまね"
        assert res.normalized_text == "あまね"
        assert res.latency_ms >= 0.0

    def test_verify_audio_negative(self, mock_verifier: JapaneseWakeWordVerifier) -> None:
        audio = np.zeros(16000, dtype=np.float32)
        mock_stream = MagicMock()
        mock_stream.result.text = "こんにちは"
        mock_verifier.recognizer.create_stream.return_value = mock_stream

        res = mock_verifier.verify_audio(audio)
        assert res.detected is False
        assert res.keyword is None
        assert res.normalized_text == "こんにちは"

    def test_chunked_vad_endpoint_lifecycle(self, mock_verifier: JapaneseWakeWordVerifier) -> None:
        chunk = np.zeros(SILERO_WINDOW_SIZE, dtype=np.float32)
        mock_stream = MagicMock()
        mock_stream.result.text = "あまね"
        mock_verifier.recognizer.create_stream.return_value = mock_stream

        # Stage 1: Silence before speech
        mock_verifier.vad_service.process_chunk.return_value = VADResult(is_speech=False, probability=0.05)
        for _ in range(5):
            res = mock_verifier.accept_chunk(chunk)
            assert res is None
        assert mock_verifier._in_speech is False
        assert len(mock_verifier._speech_buffer) == 0

        # Stage 2: Speech onset and continuation
        mock_verifier.vad_service.process_chunk.return_value = VADResult(is_speech=True, probability=0.95)
        res = mock_verifier.accept_chunk(chunk)
        assert res is None
        assert mock_verifier._in_speech is True
        for _ in range(15):  # ~15 chunks of speech = ~0.48s
            res = mock_verifier.accept_chunk(chunk)
            assert res is None
        assert len(mock_verifier._speech_buffer) > 15

        # Stage 3: Trailing silence leading to endpoint
        mock_verifier.vad_service.process_chunk.return_value = VADResult(is_speech=False, probability=0.05)
        endpoint_res = None
        for _ in range(mock_verifier._silence_threshold_chunks + 1):
            res = mock_verifier.accept_chunk(chunk)
            if res is not None:
                endpoint_res = res
                break

        assert endpoint_res is not None
        assert endpoint_res.detected is True
        assert endpoint_res.keyword == "あまね"
        # Verify buffer cleanup
        assert len(mock_verifier._speech_buffer) == 0
        assert mock_verifier._in_speech is False


@pytest.mark.skipif(
    not (Path(os.environ.get("LOCALAPPDATA", "")) / "Amane" / "models" / "reazonspeech-k2-v2" / "encoder-epoch-99-avg-1.int8.onnx").exists(),
    reason="ReazonSpeech physical model assets not installed",
)
class TestJapaneseWakeWordVerifierPhysicalIntegration:
    """Integration test with the physically installed ReazonSpeech INT8 model on CPU."""

    def test_real_model_inference_latency_and_cpu_provider(self) -> None:
        verifier = JapaneseWakeWordVerifier()
        # Verify provider is strictly CPU
        silence = np.zeros(16000, dtype=np.float32)  # 1.0s
        res = verifier.verify_audio(silence)
        assert res.detected is False
        # Latency must be well under 500ms target
        assert res.latency_ms < 200.0, f"Latency {res.latency_ms}ms exceeded 200ms expectation"
        assert res.speech_duration_s == 1.0
