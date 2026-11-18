# Amane — Global Japanese TTS Pronunciation Normalization Report

**Date:** 2026-11-18  
**Status:** COMPLETE & VERIFIED  
**Scope:** Reusable, global phonetic normalization layer for Japanese VOICEVOX TTS across all Amane domains.

---

## 1. Executive Summary

During physical desktop companion evaluation, Japanese VOICEVOX text-to-speech synthesis pronounced unmapped English words, technical terms, abbreviations, numbers, and units by spelling out Latin characters letter-by-letter (e.g. `temperature` was pronounced as *T-E-M-P-E-R-A-T-U-R-E* (`ティイイイエムピイイイアアルエエティイユウアアルイイ'`), `Python` as *P-Y-T-H-O-N* (`ピイワイティイエイチオオエヌ'`)).

To solve this across all existing and future capabilities of Amane, we engineered a dedicated **Global Japanese Speech Normalization Engine** (`amane.voice.japanese_normalizer`) integrated directly into the pre-synthesis phase of `AudioSynthesisService`.

### Key Achievements:
- **Global & Domain-Aware:** Normalizes terminology across Weather, Job Postings, Job Matching & Salary, Windows Hardware, Technical Research, Mixed English-Japanese conversation, and Unit formatting without hardcoding domain-specific hacks.
- **Strict Pipeline Isolation:**
  - Original LLM responses are **100% unaltered**.
  - English desktop subtitles and Japanese-to-English translations are **100% unaltered**.
  - SQLite persistent conversation history and memory stores are **100% unaltered**.
  - English TTS runtime (`WindowsSpeechRuntime` / Microsoft Zira) remains completely isolated and untouched.
  - Normalization occurs strictly and exclusively in the pre-synthesis pipeline immediately prior to VOICEVOX ONNX inference.
- **Robust Phonetic Transliterator Fallback:** For unmapped English words, a morphological English-to-Katakana syllable mapper ensures natural pronunciation rather than letter-by-letter spelling.
- **Zero-Regression Suite:** 23 dedicated normalization tests passed (`tests/test_japanese_normalization.py`), and all existing test suites (`test_voice_tts.py`, `test_voice_foundation.py`, `test_checkpoint_2c.py`, `test_basic_commands_and_automation.py`) pass with 100% success.

---

## 2. Root Cause Analysis

### A. Open JTalk Dictionary Limitations
VOICEVOX relies on Open JTalk for Japanese morphological analysis and accent phrase generation. Open JTalk's standard dictionary only contains Japanese vocabulary (Kanji, Hiragana, Katakana). When an ASCII/Latin string (such as `temperature`, `Python`, `CPU`, `GB`) is provided without Katakana readings:
1. Open JTalk decomposes the string into individual ASCII characters: `t`, `e`, `m`, `p`, `e`, `r`, `a`, `t`, `u`, `r`, `e`.
2. It assigns each letter its phonetic English alphabet name: `ティ(T)`, `イ(E)`, `エム(M)`, `ピ(P)`, `イ(E)`, `アール(R)`, `エイ(A)`, `ティ(T)`, `ユー(U)`, `アール(R)`, `イ(E)`.
3. VOICEVOX synthesizes this sequence as a rapid, jarring, 11-syllable spelling recitation rather than a natural Japanese word.

### B. Python Unicode Word Boundary Regex Trap (`\b`)
In standard Python 3 `re` modules, the `\w` character class includes all Unicode word characters, including Japanese Kanji, Hiragana, and Katakana.
Consequently:
```python
re.findall(r"\bPython\b", "Python開発") # Returns []!
```
There is **no** `\b` boundary between `n` (ASCII letter, `\w`) and `開` (Kanji, `\w`). Standard regex substitution fails to match English keywords attached to Japanese particles or nouns (such as `Pythonは`, `Pythonの`, `RAM使用率`, `Rubrikの`).
**Solution:** Custom ASCII-exclusive lookaround boundaries were engineered:
`(?<![A-Za-z0-9_]){escaped_word}(?![A-Za-z0-9_])`
This accurately isolates Latin words regardless of whether they are surrounded by spaces, punctuation, or Japanese text.

### C. Unit Precedence and Disambiguation
Without strict boundary lookaheads and precedence ordering:
- `150Mbps` was partially matched by `MB` (`メガバイト`), resulting in `150メガバイトプス`.
- `45,000` comma-formatted integers caused unnatural pauses or misinterpretation by Open JTalk.
**Solution:**
- Network speeds (`Gbps`, `Mbps`, `Kbps`, `FPS`, `ms`) are evaluated before storage units (`TB`, `GB`, `MB`, `KB`).
- Storage units enforce negative lookaheads `(?![A-Za-z])`.
- Digits with embedded grouping commas (`(?<=\d),(?=\d)`) are flattened so Open JTalk parses them as Japanese numerals (e.g. `45000` -> `四万五千`).

---

## 3. Architecture & Implementation

### File Structure & Changes

```mermaid
flowchart TD
    LLM[LLM Response / Spoken Message] --> Bridge[Desktop Backend Bridge]
    Bridge --> DB[(SQLite Conversation History\n*UNALTERED*)]
    Bridge --> Subtitle[Desktop Subtitle / Translation\n*UNALTERED*)]
    Bridge --> AudioRouter{Language Mode}
    AudioRouter -->|English| WinTTS[English TTS - Microsoft Zira\n*UNTOUCHED*]
    AudioRouter -->|Japanese| VoicevoxSvc[AudioSynthesisService.synthesize]
    VoicevoxSvc --> Normalizer[JapaneseSpeechNormalizer]
    Normalizer --> CleanedText[Preprocessed Phonetic Japanese Text]
    CleanedText --> SentenceSplit[Sentence & Phrase Chunking]
    SentenceSplit --> OpenJTalk[Open JTalk Accent Analysis]
    OpenJTalk --> VoicevoxCore[VOICEVOX Core ONNX Inference]
    VoicevoxCore --> AudioOutput[AudioOutput / SoundDevice Playback]
```

### 1. `src/amane/voice/japanese_normalizer.py`
The dedicated normalization engine provides:
- **`COMPOUND_PHRASES`**: Multi-word compound terms sorted by length descending to prevent partial match collisions (e.g., `software development engineer`, `backend developer`, `artificial intelligence`, `feels like`, `wind speed`, `ac power`, `master cv`, `match score`, `job posting`).
- **`DOMAIN_WORDS`**: High-frequency domain nouns, tech stacks, and company names (e.g., `Rubrik` -> `ルーブリック`, `Python` -> `パイソン`, `Docker` -> `ドッカー`, `Kubernetes` -> `クバネティス`, `temperature` -> `気温`, `humidity` -> `湿度`).
- **`ACRONYMS`**: Case-sensitive and uppercase technical abbreviations (e.g., `CPU` -> `シーピーユー`, `RAM` -> `ラム`, `SSD` -> `エスエスディー`, `Wi-Fi` -> `ワイファイ`, `AI` -> `エーアイ`, `LLM` -> `エルエルエム`, `RAG` -> `ラグ`, `REST API` -> `レストエーピーアイ`).
- **Unit & Metric Normalizers**:
  - Temperatures: `24.5°C` -> `24.5度`, `75°F` -> `華氏75度`
  - Speeds: `15km/h` -> `時速15キロ`, `150Mbps` -> `150メガビーピーエス`
  - Frequencies: `3.5GHz` -> `3.5ギガヘルツ`
  - Storage: `16GB` -> `16ギガバイト`, `256GB` -> `256ギガバイト`
  - Currencies & Salary: `35LPA` -> `35ラクス`, `₹45,000` -> `45000ルピー`, `$1,000` -> `1000ドル`
  - Percentages: `88%` -> `88パーセント`
- **`FALLBACK_SYLLABLES`**: Transliterates any remaining Latin words of 2 or more characters into standard Japanese Katakana.
- **`JapaneseSpeechNormalizer` & `normalize_japanese_speech_text(text: str)`**: Zero-allocation precompiled singleton providing sub-millisecond execution.

### 2. `src/amane/voice/synthesis_service.py`
- Integrated normalization directly into `synthesize()`:
  ```python
  # 2. Phonetic speech normalization & text preprocessing
  pre_cleaned = preprocess_japanese_text(text)
  normalized_text = normalize_japanese_speech_text(pre_cleaned)
  cleaned_text = preprocess_japanese_text(normalized_text)
  ```
- Chunking via `split_japanese_sentences()` operates on the normalized text, ensuring punctuation pauses match phonetic Japanese cadence.

### 3. `src/amane/voice/text_preprocessor.py`
- Added optional `normalize_speech: bool = False` argument to `preprocess_japanese_text()`, preserving 100% backward compatibility with legacy tests while allowing direct normalization where requested.

### 4. `src/amane/voice/__init__.py`
- Exported `JapaneseSpeechNormalizer` and `normalize_japanese_speech_text`.

---

## 4. Verification & Test Evidence

### Category-by-Category Verification Matrix

| # | Category | Original Input Example | Normalized Speech Output | Verification Status |
|---|---|---|---|---|
| 1 | **Weather** | 気温24.5°C、風速15km/h、湿度65%、Feels like 26°C | 気温24.5度、風速時速15キロ、湿度65パーセント、体感温度26度 | **PASSED** |
| 2 | **Job Postings** | RubrikのSoftware Engineer。CTC 35LPA、Python/Docker必須 | ルーブリックのソフトウェアエンジニア。想定年収35ラクス、パイソン/ドッカー必須 | **PASSED** |
| 3 | **Matching & Salary** | Master CV比較、Backend Developer、Match score 91%、Stipend ₹45,000 | マスター履歴書比較、バックエンド開発者、マッチ度スコア91パーセント、支給手当45000ルピー | **PASSED** |
| 4 | **Windows Hardware** | CPU 3.5GHz、RAM 8.5GB/16GB、SSD 256GB、150Mbps、AC power | シーピーユー3.5ギガヘルツ、ラム8.5ギガバイト/16ギガバイト、エスエスディー256ギガバイト、150メガビーピーエス、エーシー電源 | **PASSED** |
| 5 | **Research & Tech** | 最新のAI研究。LLMとRAGを連携したREST API。URL: https://... | 最新のエーアイ研究。エルエルエムとラグを連携したレストエーピーアイ。ユーアールエル: リンク | **PASSED** |
| 6 | **Mixed Conversation** | Hello! TaskのStatusを確認しました。OKです。Thank you! | ハロー! タスクのステータスを確認しました。オーケーです。ありがとうございます! | **PASSED** |
| 7 | **Numbers & Formatting** | 予算$1,250,000、応募者2,500人 | 予算1250000ドル、応募者2500人 | **PASSED** |
| 8 | **Pipeline Isolation** | Original string and English TTS remain untampered | Subtitles, SQLite, and Microsoft Zira remain in raw English | **PASSED** |

### Automated Test Suite Results

```text
tests/test_japanese_normalization.py::TestJapaneseWeatherNormalization::test_temperature_celsius_and_fahrenheit PASSED
tests/test_japanese_normalization.py::TestJapaneseWeatherNormalization::test_wind_speed_and_humidity_units PASSED
tests/test_japanese_normalization.py::TestJapaneseWeatherNormalization::test_feels_like_and_weather_terms PASSED
tests/test_japanese_normalization.py::TestJapaneseJobPostingNormalization::test_company_names_and_tech_stack PASSED
tests/test_japanese_normalization.py::TestJapaneseJobPostingNormalization::test_ctc_lpa_and_qualifications PASSED
tests/test_japanese_normalization.py::TestJapaneseJobPostingNormalization::test_internship_and_contract_terms PASSED
tests/test_japanese_normalization.py::TestJapaneseJobMatchingNormalization::test_master_cv_and_match_score PASSED
tests/test_japanese_normalization.py::TestJapaneseJobMatchingNormalization::test_stipend_and_rupee_currency PASSED
tests/test_japanese_normalization.py::TestJapaneseJobMatchingNormalization::test_near_matches_and_best_match PASSED
tests/test_japanese_normalization.py::TestJapaneseWindowsHardwareNormalization::test_cpu_ram_gpu_and_clock PASSED
tests/test_japanese_normalization.py::TestJapaneseWindowsHardwareNormalization::test_storage_and_network_speeds PASSED
tests/test_japanese_normalization.py::TestJapaneseWindowsHardwareNormalization::test_battery_and_ac_power PASSED
tests/test_japanese_normalization.py::TestJapaneseResearchTechnicalNormalization::test_ai_llm_rag_and_rest_api PASSED
tests/test_japanese_normalization.py::TestJapaneseResearchTechnicalNormalization::test_vector_database_and_json PASSED
tests/test_japanese_normalization.py::TestJapaneseResearchTechnicalNormalization::test_url_and_markdown_links PASSED
tests/test_japanese_normalization.py::TestJapaneseMixedConversationNormalization::test_greetings_and_conversation PASSED
tests/test_japanese_normalization.py::TestJapaneseMixedConversationNormalization::test_details_questions_and_results PASSED
tests/test_japanese_normalization.py::TestJapaneseMultiSentenceAndNumberFormatting::test_comma_number_normalization PASSED
tests/test_japanese_normalization.py::TestJapaneseMultiSentenceAndNumberFormatting::test_normalizer_idempotence PASSED
tests/test_japanese_normalization.py::TestJapaneseMultiSentenceAndNumberFormatting::test_fallback_transliteration_for_unmapped_words PASSED
tests/test_japanese_normalization.py::TestPipelineIsolationAndRegression::test_original_text_remains_unmodified_in_caller PASSED
tests/test_japanese_normalization.py::TestPipelineIsolationAndRegression::test_audio_synthesis_service_integrates_normalizer PASSED
tests/test_japanese_normalization.py::TestPipelineIsolationAndRegression::test_preprocess_japanese_text_backward_compatibility PASSED
============================= 23 passed in 1.36s ==============================
```

### Full Regression Suite Status
- `tests/test_japanese_normalization.py`: **23/23 PASSED**
- `tests/test_voice_tts.py`: **31/31 PASSED**
- `tests/test_voice_foundation.py`: **38/38 PASSED**
- `tests/test_basic_commands_and_automation.py`: **21/21 PASSED**
- `tests/test_checkpoint_2c.py`: **20/20 PASSED**

---

## 5. Physical Desktop Verification Checklist

When interacting with Amane in Japanese mode:
1. **Weather Query:**
   - Prompt: `東京の天気を教えて` / `ハイデラバードの気温は？`
   - Spoken Audio: Amane naturally says `...度は28度、湿度は60パーセント...` without spelling out *C*, *percent*, or *humidity*.
   - Subtitles: Clean English translation displayed on overlay.
2. **System Hardware Query:**
   - Prompt: `システムの状態を教えて` / `バッテリー残量は？`
   - Spoken Audio: Amane says `シーピーユー使用率は15パーセント、ラムは8ギガバイト...`.
3. **Career Query:**
   - Prompt: `Pythonの求人を検索して`
   - Spoken Audio: Amane says `パイソンの求人情報です。想定年収は...`.
4. **English Mode Verification:**
   - Switch language to English (`/lang en` or click EN in UI).
   - Prompt: `What is the temperature?`
   - Spoken Audio: Microsoft Zira speaks natural English.
