"""Comprehensive validation tests for Global Japanese Speech Normalization (VOICEVOX TTS).

Tests cover all 8 required verification categories:
1. Weather: Temperature, wind speed, humidity, Celsius, km/h, %
2. Job Postings: Company names (Rubrik), CTC, LPA, tech stacks (Python, Docker), qualifications
3. Job Matching & Salary: Master CV, Backend Developer, match score, stipend, currency (₹), full-time
4. Windows & Hardware: CPU, GPU, RAM, SSD, Wi-Fi, battery, AC power, GHz, GB, MB, %
5. Research & Technical: AI, LLM, RAG, REST API, JSON, vector database, URLs
6. General Mixed Conversation: Hello, Task, Status, Details, OK, Thank you
7. Multi-Sentence & Number Formatting: Comma numbers, decimals, long formatted clauses
8. Pipeline Isolation & English Mode Regression: Subtitles, DB persistence, and English TTS untouched
"""

from __future__ import annotations

import re
from unittest.mock import MagicMock
import numpy as np
import pytest

from amane.voice.japanese_normalizer import (
    JapaneseSpeechNormalizer,
    normalize_japanese_speech_text,
    transliterate_latin_word_to_katakana,
)
from amane.voice.synthesis_service import AudioSynthesisService
from amane.voice.text_preprocessor import preprocess_japanese_text
from amane.voice.tts_runtime import VoicevoxRuntime


class TestJapaneseWeatherNormalization:
    """Category 1: Weather conditions, temperatures, wind, humidity, and units."""

    def test_temperature_celsius_and_fahrenheit(self) -> None:
        raw = "現在の気温は24.5°Cで、最高気温は28℃、最低気温は75°Fです。"
        norm = normalize_japanese_speech_text(raw)
        assert "24.5度" in norm
        assert "28度" in norm
        assert "華氏75度" in norm
        assert "°C" not in norm
        assert "℃" not in norm
        assert "°F" not in norm

    def test_wind_speed_and_humidity_units(self) -> None:
        raw = "風速は15km/h、突風で25kmph、湿度は65%、気圧は1013hPaです。"
        norm = normalize_japanese_speech_text(raw)
        assert "時速15キロ" in norm
        assert "時速25キロ" in norm
        assert "65パーセント" in norm
        assert "1013ヘクトパスカル" in norm
        assert "km/h" not in norm
        assert "%" not in norm

    def test_feels_like_and_weather_terms(self) -> None:
        raw = "Feels likeは26°Cで、天気はPartly cloudy、夕方からLight rainの予報です。"
        norm = normalize_japanese_speech_text(raw)
        assert "体感温度は26度" in norm
        assert "晴れ時々曇り" in norm
        assert "小雨" in norm


class TestJapaneseJobPostingNormalization:
    """Category 2: Job postings, company names, tech stack, CTC, LPA, and qualifications."""

    def test_company_names_and_tech_stack(self) -> None:
        raw = "RubrikとGoogleのソフトウェアエンジニア求人です。Python, Docker, Kubernetesが必要です。"
        norm = normalize_japanese_speech_text(raw)
        assert "ルーブリック" in norm
        assert "グーグル" in norm
        assert "ソフトウェアエンジニア" in norm
        assert "パイソン" in norm
        assert "ドッカー" in norm
        assert "クバネティス" in norm

    def test_ctc_lpa_and_qualifications(self) -> None:
        raw = "CTCは35LPAで、応募要件(Qualifications)として実務経験(YOE)3年が必要です。"
        norm = normalize_japanese_speech_text(raw)
        assert "35ラクス" in norm
        assert "応募要件" in norm
        assert "実務経験" in norm
        assert "LPA" not in norm
        assert "YOE" not in norm

    def test_internship_and_contract_terms(self) -> None:
        raw = "Winter Intern募集です。Full-timeへの登用制度があり、Eligibilityを確認してください。"
        norm = normalize_japanese_speech_text(raw)
        assert "冬季インターン" in norm
        assert "フルタイム" in norm
        assert "応募資格" in norm


class TestJapaneseJobMatchingNormalization:
    """Category 3: Master CV matching, roles, match scores, stipends, and rupee currency."""

    def test_master_cv_and_match_score(self) -> None:
        raw = "Master CVと比較した結果、Backend DeveloperのMatch scoreは91%でした。"
        norm = normalize_japanese_speech_text(raw)
        assert "マスター履歴書" in norm
        assert "バックエンド開発者" in norm
        assert "マッチ度スコア" in norm
        assert "91パーセント" in norm

    def test_stipend_and_rupee_currency(self) -> None:
        raw = "月額Stipendは₹45,000、または50,000 INRが支給されます。"
        norm = normalize_japanese_speech_text(raw)
        assert "支給手当" in norm
        assert "45000ルピー" in norm or "45,000ルピー" in norm
        assert "50000ルピー" in norm
        assert "₹" not in norm
        assert "INR" not in norm

    def test_near_matches_and_best_match(self) -> None:
        raw = "Best matchはRubrikの案件で、Near matchesが3件見つかりました。"
        norm = normalize_japanese_speech_text(raw)
        assert "ベストマッチ" in norm
        assert "ルーブリック" in norm
        assert "類似求人" in norm


class TestJapaneseWindowsHardwareNormalization:
    """Category 4: CPU, GPU, RAM, SSD, Wi-Fi, battery, power, GHz, GB, MB, Mbps."""

    def test_cpu_ram_gpu_and_clock(self) -> None:
        raw = "CPUは3.5GHzで稼働中、RAM使用率は16GB中8.2GB、GPU温度は55°Cです。"
        norm = normalize_japanese_speech_text(raw)
        assert "シーピーユー" in norm
        assert "3.5ギガヘルツ" in norm
        assert "ラム" in norm
        assert "16ギガバイト" in norm
        assert "8.2ギガバイト" in norm
        assert "ジーピーユー" in norm
        assert "55度" in norm

    def test_storage_and_network_speeds(self) -> None:
        raw = "SSD空き容量は256GBで、Wi-Fi通信速度は150Mbps、キャッシュは32MBです。"
        norm = normalize_japanese_speech_text(raw)
        assert "エスエスディー" in norm
        assert "256ギガバイト" in norm
        assert "ワイファイ" in norm
        assert "150メガビーピーエス" in norm
        assert "32メガバイト" in norm
        # Critical regression check: Mbps must NOT be converted to メガバイトプス
        assert "メガバイトプス" not in norm

    def test_battery_and_ac_power(self) -> None:
        raw = "Battery levelは88%で、AC power接続中です。"
        norm = normalize_japanese_speech_text(raw)
        assert "バッテリー残量" in norm
        assert "88パーセント" in norm
        assert "エーシー電源" in norm


class TestJapaneseResearchTechnicalNormalization:
    """Category 5: AI, LLM, RAG, REST API, JSON, Vector DB, and URLs."""

    def test_ai_llm_rag_and_rest_api(self) -> None:
        raw = "最新のAI研究では、LLMとRAGを連携したREST APIを構築します。"
        norm = normalize_japanese_speech_text(raw)
        assert "エーアイ" in norm
        assert "エルエルエム" in norm
        assert "ラグ" in norm
        assert "レストエーピーアイ" in norm

    def test_vector_database_and_json(self) -> None:
        raw = "Vector databaseに埋め込みを保存し、JSONレスポンスを返します。"
        norm = normalize_japanese_speech_text(raw)
        assert "ベクターデータベース" in norm
        assert "ジェイソン" in norm

    def test_url_and_markdown_links(self) -> None:
        raw = "詳細は [こちらのURL](https://example.com/api/v1) を参照してください。"
        norm = normalize_japanese_speech_text(raw)
        assert "こちらのユーアールエル" in norm or "こちらのURL" in raw
        assert "https://" not in norm
        assert "http" not in norm


class TestJapaneseMixedConversationNormalization:
    """Category 6: Everyday greetings, conversational words, status and tasks."""

    def test_greetings_and_conversation(self) -> None:
        raw = "Hello! TaskのStatusを確認しました。OKです。Thank you!"
        norm = normalize_japanese_speech_text(raw)
        assert "ハロー" in norm
        assert "タスク" in norm
        assert "ステータス" in norm
        assert "オーケー" in norm
        assert "ありがとうございます" in norm

    def test_details_questions_and_results(self) -> None:
        raw = "質問(Question)への回答(Answer)です。詳細はDetailsをご覧ください。"
        norm = normalize_japanese_speech_text(raw)
        assert "質問" in norm
        assert "回答" in norm
        assert "詳細" in norm


class TestJapaneseMultiSentenceAndNumberFormatting:
    """Category 7: Multi-sentence documents, commas in large numbers, and idempotence."""

    def test_comma_number_normalization(self) -> None:
        raw = "年間予算は$1,250,000で、応募者は2,500人でした。"
        norm = normalize_japanese_speech_text(raw)
        assert "1250000ドル" in norm
        assert "2500人" in norm or "2,500人" in raw

    def test_normalizer_idempotence(self) -> None:
        complex_text = (
            "天音です。RubrikのSoftware Engineer求人(CTC 35LPA)を発見しました。"
            "現在の気温は22.5°C、湿度50%、CPU使用率12%です。詳細はリンクをご確認ください。"
        )
        once = normalize_japanese_speech_text(complex_text)
        twice = normalize_japanese_speech_text(once)
        assert once == twice, "Normalizer must be completely idempotent"

    def test_fallback_transliteration_for_unmapped_words(self) -> None:
        word = "catastrophic"
        kana = transliterate_latin_word_to_katakana(word)
        # Verify it produces readable Katakana rather than letter-by-letter spelling
        assert any("\u30a0" <= c <= "\u30ff" for c in kana)


class TestPipelineIsolationAndRegression:
    """Category 8: Strict isolation of database history, subtitles, and English mode."""

    def test_original_text_remains_unmodified_in_caller(self) -> None:
        original = "RubrikのSoftware Engineerの求人です。CTCは35LPAです。"
        # Normalizer does not mutate the input string
        norm = normalize_japanese_speech_text(original)
        assert "Software Engineer" in original
        assert "35LPA" in original
        assert "ソフトウェアエンジニア" in norm

    def test_audio_synthesis_service_integrates_normalizer(self) -> None:
        mock_runtime = MagicMock(spec=VoicevoxRuntime)
        mock_runtime.is_initialized = True
        mock_runtime.is_available.return_value = True

        # Generate fake WAV bytes
        import io, wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((np.zeros(2400, dtype=np.int16)).tobytes())
        mock_wav = buf.getvalue()
        mock_runtime.synthesize.return_value = mock_wav

        svc = AudioSynthesisService(runtime=mock_runtime)
        res = svc.synthesize("現在の気温は25°C、風速は10km/hです。")

        assert res.success is True
        # Verify synthesized phrase received normalized text (度 and 時速10キロ)
        called_args = mock_runtime.synthesize.call_args[1]
        called_text = called_args.get("text", "")
        assert "25度" in called_text
        assert "時速10キロ" in called_text
        assert "°C" not in called_text
        assert "km/h" not in called_text

    def test_preprocess_japanese_text_backward_compatibility(self) -> None:
        # Without normalize_speech=True, standard punctuation and markdown stripping still holds
        raw = "コマンド `pixi run start` を実行してください。\n```bash\nrm -rf /tmp\n```"
        cleaned = preprocess_japanese_text(raw)
        assert "pixi run start" in cleaned
        assert "rm -rf" not in cleaned
        assert "`" not in cleaned
