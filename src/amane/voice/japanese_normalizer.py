"""Global Japanese Speech Normalization Engine for VOICEVOX TTS (Checkpoint 2C / Gate Voice).

Transforms English words, technical terminology, abbreviations, numbers, currencies,
and units into natural Japanese speech forms (Kanji/Katakana) before VOICEVOX synthesis.

Without this normalization, Open JTalk spells Latin characters letter-by-letter
(e.g., 'temperature' -> 'T-E-M-P-E-R-A-T-U-R-E', 'Python' -> 'P-Y-T-H-O-N').

This module operates strictly as a pre-synthesis speech normalization layer:
it does NOT modify original LLM responses, database conversation history, or English subtitles.
"""

from __future__ import annotations

import re
from typing import Pattern


# =============================================================================
# 1. Multi-Word Compound Terms & Phrases (Sorted by descending length)
# =============================================================================

COMPOUND_PHRASES: list[tuple[str, str]] = [
    # Conversational & Polite phrases
    ("thank you very much", "誠にありがとうございます"),
    ("thank you", "ありがとうございます"),
    ("good morning", "おはようございます"),
    ("good afternoon", "こんにちは"),
    ("good evening", "こんばんは"),
    ("feel free", "ご自由に"),

    # Weather compounds
    ("feels like", "体感温度"),
    ("feels-like", "体感温度"),
    ("wind speed", "風速"),
    ("partly cloudy", "晴れ時々曇り"),
    ("mostly cloudy", "曇りがち"),
    ("clear sky", "快晴"),
    ("heavy rain", "大雨"),
    ("light rain", "小雨"),

    # Career & Role compounds
    ("software development engineer", "ソフトウェア開発エンジニア"),
    ("software engineer", "ソフトウェアエンジニア"),
    ("backend developer", "バックエンド開発者"),
    ("backend engineer", "バックエンドエンジニア"),
    ("frontend developer", "フロントエンド開発者"),
    ("frontend engineer", "フロントエンドエンジニア"),
    ("full stack developer", "フルスタックエンジニア"),
    ("full-stack developer", "フルスタックエンジニア"),
    ("fullstack developer", "フルスタックエンジニア"),
    ("machine learning engineer", "機械学習エンジニア"),
    ("deep learning engineer", "ディープラーニングエンジニア"),
    ("site reliability engineer", "サイトリライアビリティエンジニア"),
    ("quality assurance engineer", "品質保証エンジニア"),
    ("quality assurance", "品質保証"),
    ("data scientist", "データサイエンティスト"),
    ("data analyst", "データアナリスト"),
    ("data engineer", "データエンジニア"),
    ("devops engineer", "デブオプスエンジニア"),
    ("product manager", "プロダクトマネージャー"),
    ("project manager", "プロジェクトマネージャー"),
    ("engineering manager", "エンジニアリングマネージャー"),
    ("solutions architect", "ソリューションアーキテクト"),
    ("system architect", "システムアーキテクト"),
    ("winter intern", "冬季インターン"),
    ("summer intern", "夏季インターン"),
    ("entry level", "エントリーレベル"),
    ("entry-level", "エントリーレベル"),
    ("years of experience", "実務経験年数"),
    ("full time", "フルタイム"),
    ("full-time", "フルタイム"),
    ("part time", "パートタイム"),
    ("part-time", "パートタイム"),
    ("job description", "職務記述書"),
    ("job posting", "求人情報"),
    ("job postings", "求人情報"),
    ("job search", "求人検索"),
    ("master cv", "マスター履歴書"),
    ("tailored cv", "カスタマイズ履歴書"),
    ("match score", "マッチ度スコア"),
    ("best match", "ベストマッチ"),
    ("near match", "類似求人"),
    ("near matches", "類似求人"),
    ("lakhs per annum", "ラクス"),

    # System & Hardware compounds
    ("operating system", "オペレーティングシステム"),
    ("disk usage", "ディスク使用量"),
    ("disk space", "ディスク空き容量"),
    ("hard disk", "ハードディスク"),
    ("solid state drive", "ソリッドステートドライブ"),
    ("graphics card", "グラフィックボード"),
    ("graphic card", "グラフィックボード"),
    ("battery level", "バッテリー残量"),
    ("battery status", "バッテリー状態"),
    ("network status", "ネットワーク状態"),
    ("internet connection", "インターネット接続"),
    ("ip address", "アイピーアドレス"),
    ("ac power", "エーシー電源"),
    ("dc power", "ディーシー電源"),
    ("default speaker", "デフォルトスピーカー"),
    ("default microphone", "デフォルトマイク"),
    ("access point", "アクセスポイント"),

    # Technical & Cloud compounds
    ("artificial intelligence", "人工知能"),
    ("user interface", "ユーザーインターフェース"),
    ("command line", "コマンドライン"),
    ("restful api", "レストフルエーピーアイ"),
    ("rest api", "レストエーピーアイ"),
    ("ruby on rails", "ルビーオンレイルズ"),
    ("spring boot", "スプリングブート"),
    ("tailwind css", "テイルウィンド"),
    ("vector database", "ベクターデータベース"),
    ("vector search", "ベクター検索"),
    ("neural network", "ニューラルネットワーク"),
    ("machine learning", "機械学習"),
    ("deep learning", "ディープラーニング"),
    ("natural language processing", "自然言語処理"),
    ("large language model", "大規模言語モデル"),
    ("google cloud platform", "グーグルクラウド"),
    ("google cloud", "グーグルクラウド"),
    ("amazon web services", "アマゾンウェブサービス"),
    ("microsoft azure", "マイクロソフトアジュール"),
    ("open source", "オープンソース"),
    ("pull request", "プルリクエスト"),
    ("source code", "ソースコード"),
    ("code block", "コードブロック"),
    ("technical support", "テクニカルサポート"),
]


# =============================================================================
# 2. Domain Word Mappings (Single words / Specific terms)
# =============================================================================

DOMAIN_WORDS: list[tuple[str, str]] = [
    # Weather
    ("temperature", "気温"),
    ("humidity", "湿度"),
    ("celsius", "度"),
    ("fahrenheit", "華氏"),
    ("overcast", "曇り"),
    ("sunny", "快晴"),
    ("rainy", "雨"),
    ("rain", "雨"),
    ("cloudy", "曇り"),
    ("clear", "快晴"),
    ("wind", "風"),
    ("thunderstorm", "雷雨"),
    ("snowy", "雪"),
    ("snow", "雪"),
    ("weather", "天気"),
    ("forecast", "予報"),
    ("forecasts", "予報"),

    # Career & Roles
    ("internship", "インターンシップ"),
    ("intern", "インターン"),
    ("contract", "契約社員"),
    ("developer", "開発者"),
    ("developers", "開発者"),
    ("development", "開発"),
    ("engineer", "エンジニア"),
    ("engineers", "エンジニア"),
    ("engineering", "エンジニアリング"),
    ("junior", "ジュニア"),
    ("senior", "シニア"),
    ("lead", "リード"),
    ("principal", "プリンシパル"),
    ("staff", "スタッフ"),
    ("stipend", "支給手当"),
    ("eligibility", "応募資格"),
    ("qualifications", "応募要件"),
    ("qualification", "応募資格"),
    ("requirements", "応募要件"),
    ("requirement", "必須要件"),
    ("experience", "実務経験"),
    ("salary", "給与"),
    ("compensation", "報酬"),
    ("location", "勤務地"),
    ("remote", "リモート"),
    ("hybrid", "ハイブリッド"),
    ("onsite", "オンサイト"),
    ("on-site", "オンサイト"),
    ("resume", "履歴書"),
    ("matching", "マッチング"),
    ("ranking", "ランキング"),
    ("company", "企業"),
    ("companies", "企業"),
    ("candidate", "候補者"),
    ("candidates", "候補者"),
    ("position", "役職"),
    ("positions", "役職"),
    ("role", "役割"),
    ("roles", "役割"),
    ("title", "役職名"),
    ("titles", "役職名"),
    ("open", "募集中"),
    ("expired", "期限切れ"),
    ("posted", "掲載"),
    ("verified", "確認済み"),

    # Technologies & Languages
    ("python", "パイソン"),
    ("javascript", "ジャバスクリプト"),
    ("typescript", "タイプスクリプト"),
    ("golang", "ゴー言語"),
    ("rust", "ラスト"),
    ("ruby", "ルビー"),
    ("kotlin", "コトリン"),
    ("swift", "スウィフト"),
    ("java", "ジャバ"),
    ("php", "ピーエイチピー"),
    ("postgresql", "ポストグレス"),
    ("postgres", "ポストグレス"),
    ("mysql", "マイエスキューエル"),
    ("mongodb", "モンゴディービー"),
    ("sqlite", "エスキューライト"),
    ("redis", "レディス"),
    ("react", "リアクト"),
    ("next.js", "ネクストジェイエス"),
    ("node.js", "ノードジェイエス"),
    ("nodejs", "ノードジェイエス"),
    ("vue.js", "ビュージェイエス"),
    ("vue", "ビュー"),
    ("angular", "アンギュラー"),
    ("express.js", "エクスプレス"),
    ("express", "エクスプレス"),
    ("fastapi", "ファストエーピーアイ"),
    ("django", "ジャンゴ"),
    ("flask", "フラスク"),
    ("docker", "ドッカー"),
    ("kubernetes", "クバネティス"),
    ("graphql", "グラフキューエル"),
    ("tailwind", "テイルウィンド"),
    ("linux", "リナックス"),
    ("ubuntu", "ウブントゥ"),
    ("github", "ギットハブ"),
    ("gitlab", "ギットラボ"),
    ("git", "ギット"),

    # Companies & Cities
    ("rubrik", "ルーブリック"),
    ("google", "グーグル"),
    ("microsoft", "マイクロソフト"),
    ("amazon", "アマゾン"),
    ("apple", "アップル"),
    ("meta", "メタ"),
    ("netflix", "ネットフリックス"),
    ("oracle", "オラクル"),
    ("cisco", "シスコ"),
    ("intel", "インテル"),
    ("ibm", "アイビーエム"),
    ("nvidia", "エヌビディア"),
    ("amd", "エーエムディー"),
    ("bengaluru", "ベンガルール"),
    ("bangalore", "ベンガルール"),
    ("hyderabad", "ハイデラバード"),
    ("mumbai", "ムンバイ"),
    ("delhi", "デリー"),
    ("pune", "プネー"),
    ("chennai", "チェンナイ"),
    ("tokyo", "東京"),
    ("amane", "天音"),

    # System & Hardware
    ("windows", "ウィンドウズ"),
    ("macos", "マックオーエス"),
    ("battery", "バッテリー"),
    ("storage", "ストレージ"),
    ("disk", "ディスク"),
    ("network", "ネットワーク"),
    ("internet", "インターネット"),
    ("connected", "接続済み"),
    ("disconnected", "切断"),
    ("charging", "充電中"),
    ("online", "オンライン"),
    ("offline", "オフライン"),
    ("active", "アクティブ"),
    ("bluetooth", "ブルートゥース"),
    ("speaker", "スピーカー"),
    ("speakers", "スピーカー"),
    ("microphone", "マイク"),
    ("device", "デバイス"),
    ("devices", "デバイス"),
    ("speed", "速度"),
    ("level", "レベル"),
    ("levels", "レベル"),
    ("percent", "パーセント"),
    ("percentage", "割合"),
    ("rate", "レート"),
    ("rates", "レート"),
    ("usage", "使用量"),
    ("space", "容量"),
    ("state", "状態"),
    ("states", "状態"),
    ("condition", "状態"),
    ("conditions", "状態"),
    ("frequency", "周波数"),
    ("clock", "クロック"),
    ("core", "コア"),
    ("cores", "コア"),

    # Technical AI, Research & Infrastructure
    ("research", "リサーチ"),
    ("ollama", "オラマ"),
    ("qwen", "クウェン"),
    ("llama", "ラマ"),
    ("claude", "クロード"),
    ("gemini", "ジェミニ"),
    ("openai", "オープンエーアイ"),
    ("deepmind", "ディープマインド"),
    ("tavily", "タビリー"),
    ("voicevox", "ボイスボックス"),
    ("whisper", "ウィスパー"),
    ("cuda", "クーダ"),
    ("onnx", "オニキス"),
    ("database", "データベース"),
    ("server", "サーバー"),
    ("client", "クライアント"),
    ("cluster", "クラスター"),
    ("pipeline", "パイプライン"),
    ("framework", "フレームワーク"),
    ("library", "ライブラリ"),
    ("package", "パッケージ"),
    ("module", "モジュール"),
    ("process", "プロセス"),
    ("thread", "スレッド"),
    ("threads", "スレッド"),
    ("memory", "メモリ"),
    ("cache", "キャッシュ"),
    ("query", "クエリ"),
    ("token", "トークン"),
    ("prompt", "プロンプト"),
    ("vector", "ベクター"),
    ("benchmark", "ベンチマーク"),
    ("workflow", "ワークフロー"),
    ("workflows", "ワークフロー"),
    ("assistant", "アシスタント"),
    ("companion", "コンパニオン"),
    ("backend", "バックエンド"),
    ("frontend", "フロントエンド"),
    ("fullstack", "フルスタック"),
    ("cloud", "クラウド"),
    ("infrastructure", "インフラ"),
    ("architecture", "アーキテクチャ"),
    ("system", "システム"),
    ("systems", "システム"),

    # General Conversational English
    ("hello", "ハロー"),
    ("hi", "ハイ"),
    ("okay", "オーケー"),
    ("ok", "オーケー"),
    ("please", "どうぞ"),
    ("conversations", "会話"),
    ("conversation", "会話"),
    ("messages", "メッセージ"),
    ("message", "メッセージ"),
    ("users", "ユーザー"),
    ("user", "ユーザー"),
    ("tasks", "タスク"),
    ("task", "タスク"),
    ("status", "ステータス"),
    ("details", "詳細"),
    ("question", "質問"),
    ("questions", "質問"),
    ("answer", "回答"),
    ("answers", "回答"),
    ("error", "エラー"),
    ("errors", "エラー"),
    ("warning", "警告"),
    ("warnings", "警告"),
    ("success", "成功"),
    ("failure", "失敗"),
    ("information", "情報"),
    ("info", "情報"),
    ("update", "更新"),
    ("updates", "更新"),
    ("search", "検索"),
    ("results", "結果"),
    ("result", "結果"),
    ("report", "レポート"),
    ("summary", "サマリー"),
    ("scores", "スコア"),
    ("score", "スコア"),
    ("profile", "プロフィール"),
    ("steps", "ステップ"),
    ("step", "ステップ"),
    ("mode", "モード"),
]


# =============================================================================
# 3. Exact Acronyms & Short Identifiers
# =============================================================================

ACRONYMS: list[tuple[str, str]] = [
    # Core technical
    ("CPU", "シーピーユー"),
    ("GPU", "ジーピーユー"),
    ("RAM", "ラム"),
    ("ROM", "ロム"),
    ("SSD", "エスエスディー"),
    ("HDD", "エイチディーディー"),
    ("OS", "オーエス"),
    ("IP", "アイピー"),
    ("AC", "エーシー"),
    ("DC", "ディーシー"),
    ("Wi-Fi", "ワイファイ"),
    ("WiFi", "ワイファイ"),
    ("Wifi", "ワイファイ"),
    ("AI", "エーアイ"),
    ("API", "エーピーアイ"),
    ("APIs", "エーピーアイ"),
    ("LLM", "エルエルエム"),
    ("LLMs", "エルエルエム"),
    ("RAG", "ラグ"),
    ("SQL", "エスキューエル"),
    ("HTTP", "エイチティーティーピー"),
    ("HTTPS", "エイチティーティーピーエス"),
    ("URL", "ユーアールエル"),
    ("URLs", "ユーアールエル"),
    ("JSON", "ジェイソン"),
    ("XML", "エックスエムエル"),
    ("YAML", "ヤムル"),
    ("CSV", "シーエスブイ"),
    ("PDF", "ピーディーエフ"),
    ("CLI", "シーエルアイ"),
    ("GUI", "ジーユーアイ"),
    ("UI", "ユーアイ"),
    ("UX", "ユーエックス"),
    ("SDK", "エスディーケー"),
    ("ID", "アイディー"),
    ("IDs", "アイディー"),
    ("PC", "ピーシー"),
    ("PCs", "ピーシー"),
    ("PR", "プルリクエスト"),
    ("PRs", "プルリクエスト"),
    ("HTML", "エイチティーエムエル"),
    ("CSS", "シーエスエス"),
    ("AWS", "エーダブリューエス"),
    ("GCP", "ジーシーピー"),
    ("C++", "シープラスプラス"),
    ("C#", "シーシャープ"),
    ("QA", "キューエー"),
    ("SRE", "エスアールイー"),
    ("PM", "ピーエム"),
    ("SWE", "エスディーイー"),
    ("SDE", "エスディーイー"),
    ("CTC", "シーティーシー"),
    ("LPA", "ラクス"),
    ("YOE", "実務経験"),
    ("YoE", "実務経験"),
    ("CV", "履歴書"),
    ("JD", "職務記述書"),
    ("GPT", "ジーピーティー"),
    ("K8s", "クバネティス"),
    ("TTS", "ティーティーエス"),
    ("STT", "エスティ―ティー"),
    ("VAD", "ブイエーディー"),
    ("ASR", "エーエスアール"),
    ("NLP", "エヌエルピー"),
]


# =============================================================================
# 4. Single Isolated Latin Letter Pronunciations
# =============================================================================

SINGLE_LETTERS: dict[str, str] = {
    "A": "エー",
    "B": "ビー",
    "C": "シー",
    "D": "ディー",
    "E": "イー",
    "F": "エフ",
    "G": "ジー",
    "H": "エイチ",
    "I": "アイ",
    "J": "ジェー",
    "K": "ケー",
    "L": "エル",
    "M": "エム",
    "N": "エヌ",
    "O": "オー",
    "P": "ピー",
    "Q": "キュー",
    "R": "アール",
    "S": "エス",
    "T": "ティー",
    "U": "ユー",
    "V": "ブイ",
    "W": "ダブリュー",
    "X": "エックス",
    "Y": "ワイ",
    "Z": "ゼット",
}


# =============================================================================
# 5. Fallback Syllable Table for Unmapped English Words
# =============================================================================

FALLBACK_SYLLABLES: list[tuple[str, str]] = [
    ("tion", "ション"), ("sion", "ション"), ("ture", "チャー"), ("cial", "シャル"),
    ("tial", "シャル"), ("cious", "シャス"), ("tious", "シャス"), ("ough", "オフ"),
    ("ight", "アイト"), ("ound", "アウンド"), ("ing", "イング"), ("able", "エイブル"),
    ("ible", "イブル"), ("ment", "メント"), ("ence", "エンス"), ("ance", "アンス"),
    ("ness", "ネス"), ("less", "レス"), ("ship", "シップ"), ("hood", "フッド"),
    ("ai", "アイ"), ("ay", "エイ"), ("ea", "イー"), ("ee", "イー"), ("ei", "エイ"),
    ("ey", "エイ"), ("ie", "アイ"), ("oa", "オウ"), ("oe", "オウ"), ("oo", "ウー"),
    ("ou", "アウ"), ("ow", "オウ"), ("ue", "ユー"), ("ui", "ウイ"), ("au", "オー"),
    ("aw", "オー"), ("ew", "ユー"), ("oy", "オイ"), ("oi", "オイ"),
    ("sha", "シャ"), ("shi", "シ"), ("shu", "シュ"), ("she", "シェ"), ("sho", "ショ"),
    ("cha", "チャ"), ("chi", "チ"), ("chu", "チュ"), ("che", "チェ"), ("cho", "チョ"),
    ("tha", "サ"), ("thi", "シ"), ("thu", "ス"), ("the", "ザ"), ("tho", "ソ"),
    ("pha", "ファ"), ("phi", "フィ"), ("phu", "フ"), ("phe", "フェ"), ("pho", "フォ"),
    ("ba", "バ"), ("bi", "ビ"), ("bu", "ブ"), ("be", "ベ"), ("bo", "ボ"),
    ("ca", "カ"), ("ci", "シ"), ("cu", "ク"), ("ce", "セ"), ("co", "コ"),
    ("da", "ダ"), ("di", "ディ"), ("du", "ドゥ"), ("de", "デ"), ("do", "ド"),
    ("fa", "ファ"), ("fi", "フィ"), ("fu", "フ"), ("fe", "フェ"), ("fo", "フォ"),
    ("ga", "ガ"), ("gi", "ギ"), ("gu", "グ"), ("ge", "ゲ"), ("go", "ゴ"),
    ("ha", "ハ"), ("hi", "ヒ"), ("hu", "フ"), ("he", "ヘ"), ("ho", "ホ"),
    ("ja", "ジャ"), ("ji", "ジ"), ("ju", "ジュ"), ("je", "ジェ"), ("jo", "ジョ"),
    ("ka", "カ"), ("ki", "キ"), ("ku", "ク"), ("ke", "ケ"), ("ko", "コ"),
    ("la", "ラ"), ("li", "リ"), ("lu", "ル"), ("le", "レ"), ("lo", "ロ"),
    ("ma", "マ"), ("mi", "ミ"), ("mu", "ム"), ("me", "メ"), ("mo", "モ"),
    ("na", "ナ"), ("ni", "ニ"), ("nu", "ヌ"), ("ne", "ネ"), ("no", "ノ"),
    ("pa", "パ"), ("pi", "ピ"), ("pu", "プ"), ("pe", "ペ"), ("po", "ポ"),
    ("qu", "ク"), ("ra", "ラ"), ("ri", "リ"), ("ru", "ル"), ("re", "レ"), ("ro", "ロ"),
    ("sa", "サ"), ("si", "シ"), ("su", "ス"), ("se", "セ"), ("so", "ソ"),
    ("ta", "タ"), ("ti", "ティ"), ("tu", "トゥ"), ("te", "テ"), ("to", "ト"),
    ("va", "バ"), ("vi", "ビ"), ("vu", "ブ"), ("ve", "ベ"), ("vo", "ボ"),
    ("wa", "ワ"), ("wi", "ウィ"), ("wu", "ウ"), ("we", "ウェ"), ("wo", "ウォ"),
    ("ya", "ヤ"), ("yu", "ユ"), ("yo", "ヨ"),
    ("za", "ザ"), ("zi", "ジ"), ("zu", "ズ"), ("ze", "ゼ"), ("zo", "ゾ"),
    ("a", "ア"), ("i", "イ"), ("u", "ウ"), ("e", "エ"), ("o", "オ"),
    ("b", "ブ"), ("c", "ク"), ("d", "ド"), ("f", "フ"), ("g", "グ"),
    ("h", "フ"), ("j", "ジ"), ("k", "ク"), ("l", "ル"), ("m", "ム"),
    ("n", "ン"), ("p", "プ"), ("r", "ル"), ("s", "ス"), ("t", "ト"),
    ("v", "ブ"), ("w", "ウ"), ("x", "クス"), ("y", "イ"), ("z", "ズ"),
]


def transliterate_latin_word_to_katakana(word: str) -> str:
    """Fallback transliterator converting remaining ASCII words into Katakana."""
    w = word.lower()
    res: list[str] = []
    i = 0
    while i < len(w):
        matched = False
        for pattern, kana in FALLBACK_SYLLABLES:
            if w[i:].startswith(pattern):
                res.append(kana)
                i += len(pattern)
                matched = True
                break
        if not matched:
            res.append(w[i])
            i += 1
    return "".join(res)


# =============================================================================
# 6. Core Normalization Engine
# =============================================================================

class JapaneseSpeechNormalizer:
    """Comprehensive speech normalization for Japanese VOICEVOX TTS."""

    def __init__(self) -> None:
        # Precompile compound phrase patterns (ASCII word boundaries)
        self._compiled_compounds: list[tuple[Pattern[str], str]] = [
            (
                re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(phrase)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                ),
                replacement,
            )
            for phrase, replacement in sorted(COMPOUND_PHRASES, key=lambda p: len(p[0]), reverse=True)
        ]

        # Precompile acronyms (case-preserved or case-insensitive)
        self._compiled_acronyms: list[tuple[Pattern[str], str]] = [
            (
                re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(acronym)}(?![A-Za-z0-9_])",
                ),
                replacement,
            )
            for acronym, replacement in sorted(ACRONYMS, key=lambda a: len(a[0]), reverse=True)
        ]

        # Precompile domain words
        self._compiled_domain: list[tuple[Pattern[str], str]] = [
            (
                re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                ),
                replacement,
            )
            for word, replacement in sorted(DOMAIN_WORDS, key=lambda w: len(w[0]), reverse=True)
        ]

    def normalize(self, text: str) -> str:
        """Transform raw response text into natural phonetic Japanese for VOICEVOX."""
        if not text or not text.strip():
            return ""

        res = text

        # 1. Clean markdown links: [text](url) -> text
        res = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", res)

        # 2. Clean standalone URLs (avoid reading full https:// URLs letter-by-letter)
        res = re.sub(r"https?://[^\s\)\>\]]+", "リンク", res)

        # 3. Strip comma inside numbers (e.g. 45,000 -> 45000 so Open JTalk parses it as a Japanese numeral)
        res = re.sub(r"(?<=\d),(?=\d)", "", res)

        # 4. Weather & Unit Patterns (Numbers + Units)
        # Temperatures
        res = re.sub(r"(\d+(?:\.\d+)?)\s*(?:°C|℃|deg\s*C|degrees?\s*Celsius|degrees?\s*C)", r"\1度", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*(?:°F|℉|deg\s*F|degrees?\s*Fahrenheit|degrees?\s*F)", r"華氏\1度", res, flags=re.IGNORECASE)

        # Wind & Speed
        res = re.sub(r"(\d+(?:\.\d+)?)\s*(?:km/h|kmph|kph)", r"時速\1キロ", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*(?:m/s)", r"秒速\1メートル", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*hPa", r"\1ヘクトパスカル", res, flags=re.IGNORECASE)

        # Network Speeds (CRITICAL: Must precede memory units so Mbps is not matched as MB + ps)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*Gbps(?![A-Za-z])", r"\1ギガビーピーエス", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*Mbps(?![A-Za-z])", r"\1メガビーピーエス", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*Kbps(?![A-Za-z])", r"\1キロビーピーエス", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*bps(?![A-Za-z])", r"\1ビーピーエス", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*FPS(?![A-Za-z])", r"\1エフピーエス", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*ms(?![A-Za-z])", r"\1ミリ秒", res, flags=re.IGNORECASE)

        # Frequencies & Clock
        res = re.sub(r"(\d+(?:\.\d+)?)\s*GHz(?![A-Za-z])", r"\1ギガヘルツ", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*MHz(?![A-Za-z])", r"\1メガヘルツ", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*kHz(?![A-Za-z])", r"\1キロヘルツ", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*Hz(?![A-Za-z])", r"\1ヘルツ", res, flags=re.IGNORECASE)

        # Memory & Storage (Strict lookahead so it does not match inside longer abbreviations)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*TB(?![A-Za-z])", r"\1テラバイト", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*GB(?![A-Za-z])", r"\1ギガバイト", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*MB(?![A-Za-z])", r"\1メガバイト", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*KB(?![A-Za-z])", r"\1キロバイト", res, flags=re.IGNORECASE)

        # Salary, Currency & CTC
        res = re.sub(r"(\d+(?:\.\d+)?)\s*(?:LPA|lpa|Lakhs?\s*(?:per\s*annum|PA)?)", r"\1ラクス", res, flags=re.IGNORECASE)
        res = re.sub(r"(?:CTC\s*[:：]?\s*)(\d+(?:\.\d+)?\s*ラクス)", r"想定年収\1", res, flags=re.IGNORECASE)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*CTC(?![A-Za-z])", r"想定年収\1", res, flags=re.IGNORECASE)
        res = re.sub(r"[\$＄]\s*(\d+(?:\.\d+)?)", r"\1ドル", res)
        res = re.sub(r"[¥￥]\s*(\d+(?:\.\d+)?)", r"\1円", res)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*[₹]", r"\1ルピー", res)
        res = re.sub(r"[₹]\s*(\d+(?:\.\d+)?)", r"\1ルピー", res)
        res = re.sub(r"(\d+(?:\.\d+)?)\s*INR(?![A-Za-z])", r"\1ルピー", res, flags=re.IGNORECASE)
        res = re.sub(r"[€]\s*(\d+(?:\.\d+)?)", r"\1ユーロ", res)
        res = re.sub(r"[£]\s*(\d+(?:\.\d+)?)", r"\1ポンド", res)

        # Percentages
        res = re.sub(r"(\d+(?:\.\d+)?)\s*[%％]", r"\1パーセント", res)

        # Times
        res = re.sub(r"(\d{1,2}):(\d{2})\s*(?:AM|am|A\.M\.)", r"午前\1時\2分", res)
        res = re.sub(r"(\d{1,2}):(\d{2})\s*(?:PM|pm|P\.M\.)", r"午後\1時\2分", res)
        res = re.sub(r"(\d{1,2}):(\d{2}):(\d{2})", r"\1時\2分\3秒", res)

        # 5. Compound Multi-Word Phrases
        for pattern, repl in self._compiled_compounds:
            res = pattern.sub(repl, res)

        # 6. Technical Acronyms (case-preserved matching)
        for pattern, repl in self._compiled_acronyms:
            res = pattern.sub(repl, res)

        # 7. Domain Words (case-insensitive matching)
        for pattern, repl in self._compiled_domain:
            res = pattern.sub(repl, res)

        # 8. Isolated Single Letters (e.g., 'Alt + A' -> 'Alt + エー', 'Category A' -> 'Category エー')
        for letter, kana in SINGLE_LETTERS.items():
            res = re.sub(
                rf"(?<![A-Za-z0-9_]){letter}(?![A-Za-z0-9_])",
                kana,
                res,
            )

        # 9. Fallback for any remaining Latin words (>=2 chars)
        def _fallback_sub(m: re.Match[str]) -> str:
            word = m.group(0)
            return transliterate_latin_word_to_katakana(word)

        res = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z]{2,}(?![A-Za-z0-9_])", _fallback_sub, res)

        return res


# Module-level singleton instance for zero-allocation calls
_DEFAULT_NORMALIZER = JapaneseSpeechNormalizer()


def normalize_japanese_speech_text(text: str) -> str:
    """Convenience function normalizing text for Japanese speech synthesis."""
    return _DEFAULT_NORMALIZER.normalize(text)
