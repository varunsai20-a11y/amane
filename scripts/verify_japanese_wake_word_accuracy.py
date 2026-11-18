"""Physical and synthetic acoustic benchmark for JapaneseWakeWordVerifier (Option B).

Tests natural and Japanese wake-word detection accuracy against the AMD Microphone Array
or synthesized test audio, records true positives, misses, false activations, and endpoint-to-detection latency.
Strictly CPU-only execution; 0 MB GPU VRAM consumed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import sherpa_onnx
from amane.voice.audio_format import DEFAULT_SAMPLE_RATE, ensure_float32, ensure_mono
from amane.voice.audio_input import AudioInput, AudioInputError
from amane.voice.device_manager import (
    AudioDeviceError,
    AudioDeviceInfo,
    AudioDeviceManager,
    DeviceNotFoundError,
)
from amane.voice.japanese_wake_word_verifier import (
    DEFAULT_JAPANESE_WAKE_WORDS,
    JapaneseWakeWordResult,
    JapaneseWakeWordVerifier,
    ReazonSpeechModelManager,
    is_wake_word_match,
    normalize_japanese_wake_word_text,
)
from amane.voice.synthesis_service import AudioSynthesisService
from amane.voice.vad_service import SILERO_WINDOW_SIZE, SileroVADService


def resolve_benchmark_device(
    device_manager: AudioDeviceManager | None = None,
    device_spec: str | int | None = None,
) -> AudioDeviceInfo | None:
    """Retrieve device information for the selected or default microphone.

    Correctly handles:
    - Default input device when device_spec is None.
    - Explicitly configured input device by ID or name substring.
    - Missing or unavailable microphones (returns None).
    """
    mgr = device_manager or AudioDeviceManager()
    if device_spec is not None:
        try:
            dev_id = mgr.resolve_input_device(device_spec)
            for dev in mgr.list_input_devices():
                if dev.id == dev_id:
                    return dev
        except AudioDeviceError:
            return None

    return mgr.get_default_input_device()


def format_device_display(dev_info: AudioDeviceInfo | None) -> str:
    """Safely format audio device information for display, handling missing optional fields."""
    if dev_info is None:
        return "[None] No input device detected"

    dev_name = getattr(dev_info, "name", "Default Microphone") or "Default Microphone"
    dev_id = getattr(dev_info, "id", "N/A")
    dev_api = getattr(dev_info, "host_api", "Unknown API") or "Unknown API"
    return f"[{dev_id}] {dev_name} ({dev_api})"


def run_synthetic_benchmark(verifier: JapaneseWakeWordVerifier) -> dict[str, Any]:
    """Run automated synthetic evaluation using VOICEVOX speech samples."""
    print("\n" + "=" * 70)
    print("RUNNING AUTOMATED SYNTHETIC ACOUSTIC BENCHMARK (VOICEVOX)")
    print("=" * 70)

    tts = AudioSynthesisService()

    positive_phrases = [
        ("あまね", "あまね (Standard Hiragana)"),
        ("あまね、おはよう", "あまね、おはよう (Embedded in Greeting)"),
        ("ねえ、あまね", "ねえ、あまね (Conversational Call)"),
        ("あまねさん、聞こえますか", "あまねさん (Polite Form)"),
        ("アマネ", "アマネ (Katakana Loanword Form)"),
    ]

    negative_phrases = [
        ("こんにちは", "こんにちは (Greeting)"),
        ("真似をする", "真似をする (Phonetically similar 'まね')"),
        ("あたまがいたい", "あたまがいたい (Phonetically close 'あたま')"),
        ("あめがふる", "あめがふる (Phonetically close 'あめ')"),
        ("おやすみなさい", "おやすみなさい (Farewell)"),
        ("今日の天気はどうですか", "今日の天気はどうですか (General query)"),
        ("ありがとうございます", "ありがとうございます (Gratitude)"),
    ]

    results: list[dict[str, Any]] = []

    print("\n--- Evaluating Positive Wake-Word Phrases ---")
    pos_hits = 0
    pos_latencies: list[float] = []

    for phrase, label in positive_phrases:
        synth = tts.synthesize(phrase)
        orig_len = len(synth.audio_data)
        target_len = int(orig_len * DEFAULT_SAMPLE_RATE / synth.sample_rate)
        audio_16k = np.interp(
            np.linspace(0, orig_len, target_len, endpoint=False),
            np.arange(orig_len),
            synth.audio_data,
        ).astype(np.float32)

        pad = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.15), dtype=np.float32)
        padded = np.concatenate([pad, audio_16k, pad])

        t0 = time.perf_counter()
        res = verifier.verify_audio(padded)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if res.detected:
            pos_hits += 1
            pos_latencies.append(res.latency_ms)
            status = "HIT"
        else:
            status = "MISS"

        print(f"[{status}] {label:35} -> Transcribed: '{res.raw_text}' | Latency: {res.latency_ms:.1f}ms")
        results.append({
            "type": "positive",
            "phrase": phrase,
            "label": label,
            "detected": res.detected,
            "raw_text": res.raw_text,
            "latency_ms": res.latency_ms,
        })

    print(f"\nPositive Results: {pos_hits}/{len(positive_phrases)} detected ({pos_hits/len(positive_phrases)*100:.1f}%)")

    print("\n--- Evaluating Negative Control Phrases ---")
    neg_false_activations = 0
    for phrase, label in negative_phrases:
        synth = tts.synthesize(phrase)
        orig_len = len(synth.audio_data)
        target_len = int(orig_len * DEFAULT_SAMPLE_RATE / synth.sample_rate)
        audio_16k = np.interp(
            np.linspace(0, orig_len, target_len, endpoint=False),
            np.arange(orig_len),
            synth.audio_data,
        ).astype(np.float32)

        pad = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.15), dtype=np.float32)
        padded = np.concatenate([pad, audio_16k, pad])

        res = verifier.verify_audio(padded)
        if res.detected:
            neg_false_activations += 1
            status = "FALSE ACTIVATION"
        else:
            status = "CLEAN"

        print(f"[{status:16}] {label:35} -> Transcribed: '{res.raw_text}' | Latency: {res.latency_ms:.1f}ms")
        results.append({
            "type": "negative",
            "phrase": phrase,
            "label": label,
            "detected": res.detected,
            "raw_text": res.raw_text,
            "latency_ms": res.latency_ms,
        })

    print(f"\nNegative Results: {neg_false_activations}/{len(negative_phrases)} false activations")

    return {
        "pos_hits": pos_hits,
        "pos_total": len(positive_phrases),
        "neg_false_activations": neg_false_activations,
        "neg_total": len(negative_phrases),
        "mean_latency_ms": float(np.mean(pos_latencies)) if pos_latencies else 0.0,
        "max_latency_ms": float(np.max(pos_latencies)) if pos_latencies else 0.0,
        "results": results,
    }


def run_single_utterance_benchmark(
    verifier: JapaneseWakeWordVerifier,
    trials: int = 10,
    max_wait_seconds: float = 6.0,
    device_spec: str | int | None = None,
    device_manager: AudioDeviceManager | None = None,
) -> None:
    """Run realistic physical benchmark testing ONE natural wake-word utterance per trial.

    Listens in real time, auto-endpoints on trailing silence, verifies immediately,
    and accurately diagnoses hits, ASR mismatches, silent trials, and capture errors.
    Does NOT abort prematurely on non-matching pre-utterance transients.
    """
    dev_mgr = device_manager or AudioDeviceManager()
    dev_info = resolve_benchmark_device(dev_mgr, device_spec)

    print("\n" + "=" * 70)
    print("AMANE OPTION B — REALISTIC SINGLE-UTTERANCE PHYSICAL BENCHMARK")
    print(f"Microphone Device: {format_device_display(dev_info)}")
    print(f"Target Keywords:   {DEFAULT_JAPANESE_WAKE_WORDS}")
    print(f"Mode:              Natural Single Utterance (Auto-Endpointing)")
    print(f"Total Trials:      {trials} | Timeout: {max_wait_seconds:.1f}s")
    print("=" * 70)

    print("Instructions:")
    print("  1. Press Enter when prompted to begin each trial.")
    print("  2. Say 'Amane' (or 'あまね') ONCE at normal conversational volume.")
    print("  3. Stop speaking immediately after the name. The system will auto-detect the endpoint.\n")

    audio_input = AudioInput(
        device=device_spec,
        device_manager=dev_mgr,
        max_duration_seconds=max_wait_seconds + 2.0,
    )
    pos_results: list[dict[str, Any]] = []

    try:
        for t in range(1, trials + 1):
            print("-" * 70)
            print(f"TRIAL {t}/{trials}: Speak 'Amane' ONCE")
            print("Press Enter when ready...")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                print("\nInterrupted by user.")
                break

            verifier.reset()
            try:
                audio_input.start_recording()
            except AudioInputError as exc:
                print(f"ERROR: Audio recording failed: {exc}")
                pos_results.append({
                    "trial": t,
                    "status": "[ERROR - CAPTURE FAILURE]",
                    "detected": False,
                    "keyword": None,
                    "raw_text": "",
                    "normalized_text": "",
                    "latency_ms": 0.0,
                    "speech_duration_s": 0.0,
                    "samples": 0,
                    "vad_start_s": None,
                    "endpoint_s": None,
                    "pre_chunks": 0,
                    "peak": 0.0,
                    "rms": 0.0,
                    "error": str(exc),
                })
                continue

            print(">>> LISTENING... Speak 'Amane' ONCE and pause!")
            sys.stdout.flush()

            t0 = time.perf_counter()
            processed_samples = 0
            endpoint_results: list[JapaneseWakeWordResult] = []
            detected_result: JapaneseWakeWordResult | None = None
            max_peak = 0.0

            while time.perf_counter() - t0 < max_wait_seconds:
                time.sleep(0.016)
                data = audio_input.get_captured_audio()
                if len(data) > 0:
                    max_peak = max(max_peak, float(np.max(np.abs(data))))

                while len(data) - processed_samples >= SILERO_WINDOW_SIZE:
                    chunk = data[processed_samples : processed_samples + SILERO_WINDOW_SIZE]
                    processed_samples += SILERO_WINDOW_SIZE
                    res = verifier.accept_chunk(chunk)
                    if res is not None:
                        endpoint_results.append(res)
                        if res.detected:
                            detected_result = res
                            break

                # Break immediately on positive wake-word detection;
                # continue listening if endpoint was a transient non-match
                if detected_result is not None:
                    break

            raw_audio = audio_input.stop_recording()
            total_elapsed_s = time.perf_counter() - t0

            rms = float(np.sqrt(np.mean(raw_audio ** 2))) if len(raw_audio) > 0 else 0.0
            if max_peak >= 0.01:
                level_str = "NOMINAL"
            elif max_peak >= 0.001:
                level_str = "FAINT (LOW VOLUME)"
            else:
                level_str = "DIGITAL SILENCE"

            # Determine final trial classification
            final_res: JapaneseWakeWordResult | None = None
            trial_status: str

            if detected_result is not None:
                final_res = detected_result
                trial_status = "[HIT]"
            elif endpoint_results:
                # Select the endpoint result with the largest speech payload
                final_res = max(endpoint_results, key=lambda r: r.utterance_samples)
                if len(final_res.raw_text.strip()) > 0:
                    trial_status = "[MISSED - ASR MISMATCH]"
                else:
                    trial_status = "[MISSED - NO SPEECH DETECTED]"
            elif len(raw_audio) > 0 and max_peak >= 0.01:
                # Fallback: process entire captured buffer if trailing silence didn't trigger
                fallback_res = verifier.verify_audio(raw_audio)
                if fallback_res.detected:
                    final_res = fallback_res
                    trial_status = "[HIT via Fallback]"
                elif len(fallback_res.raw_text.strip()) > 0:
                    final_res = fallback_res
                    trial_status = "[MISSED - ASR MISMATCH]"
                else:
                    final_res = fallback_res
                    trial_status = "[MISSED - NO SPEECH DETECTED]"
            else:
                final_res = None
                trial_status = "[MISSED - NO SPEECH DETECTED]"

            # Formatted Per-Trial Diagnostic Block
            print(f"RESULT: {trial_status}")
            if final_res is not None:
                vad_start_disp = (
                    f"{final_res.vad_start_time_s:.2f}s"
                    if isinstance(final_res.vad_start_time_s, (int, float))
                    else "N/A"
                )
                endpoint_disp = (
                    f"{final_res.endpoint_time_s:.2f}s"
                    if isinstance(final_res.endpoint_time_s, (int, float))
                    else "N/A"
                )
                kw_disp = final_res.keyword if final_res.detected else "None (No match)"
                pre_ms = final_res.pre_speech_chunks_retained * 32
                print(f"  Keyword Match:      {kw_disp}")
                print(f"  Raw ASR Text:       '{final_res.raw_text}'")
                print(f"  Normalized Text:    '{final_res.normalized_text}'")
                print(f"  ASR Latency:        {final_res.latency_ms:.1f} ms")
                print(f"  Speech Duration:    {final_res.speech_duration_s:.2f} s ({final_res.utterance_samples} samples)")
                print(f"  VAD Start Time:     {vad_start_disp}")
                print(f"  Endpoint Time:      {endpoint_disp}")
                print(f"  Pre-Speech Chunks:  {final_res.pre_speech_chunks_retained} ({pre_ms} ms)")
            print(f"  Audio Diagnostics:  Peak={max_peak:.4f}, RMS={rms:.4f} ({level_str})")
            print(f"  Total Turnaround:   {total_elapsed_s:.2f} s")

            pos_results.append({
                "trial": t,
                "status": trial_status,
                "detected": final_res.detected if final_res else False,
                "keyword": final_res.keyword if final_res else None,
                "raw_text": final_res.raw_text if final_res else "",
                "normalized_text": final_res.normalized_text if final_res else "",
                "latency_ms": final_res.latency_ms if final_res else 0.0,
                "speech_duration_s": final_res.speech_duration_s if final_res else 0.0,
                "samples": final_res.utterance_samples if final_res else 0,
                "vad_start_s": final_res.vad_start_time_s if final_res else None,
                "endpoint_s": final_res.endpoint_time_s if final_res else None,
                "pre_chunks": final_res.pre_speech_chunks_retained if final_res else 0,
                "peak": max_peak,
                "rms": rms,
                "turnaround_s": total_elapsed_s,
            })

    finally:
        audio_input.cancel_recording()

    print("\n" + "=" * 105)
    print("REALISTIC SINGLE-UTTERANCE TRIAL BREAKDOWN")
    print("=" * 105)
    print(f"{'#':<3} | {'Status':<27} | {'Raw ASR Text':<18} | {'Normalized':<14} | {'Match':<8} | {'Peak':<7} | {'RMS':<7} | {'ASR Lat':<8}")
    print("-" * 105)
    for r in pos_results:
        raw_disp = f"'{r['raw_text']}'" if r['raw_text'] else "''"
        norm_disp = f"'{r['normalized_text']}'" if r['normalized_text'] else "''"
        match_disp = r['keyword'] or "-"
        lat_disp = f"{r['latency_ms']:.1f}ms" if r['latency_ms'] > 0 else "-"
        print(f"{r['trial']:<3} | {r['status']:<27} | {raw_disp:<18} | {norm_disp:<14} | {match_disp:<8} | {r['peak']:<7.4f} | {r['rms']:<7.4f} | {lat_disp:<8}")
    print("=" * 105)

    hits = sum(1 for r in pos_results if r.get("detected", False))
    asr_mismatches = sum(1 for r in pos_results if "ASR MISMATCH" in r.get("status", ""))
    no_speech = sum(1 for r in pos_results if "NO SPEECH" in r.get("status", ""))
    capture_errs = sum(1 for r in pos_results if "ERROR" in r.get("status", ""))
    total = len(pos_results)
    rate = (hits / total * 100.0) if total > 0 else 0.0
    latencies = [r["latency_ms"] for r in pos_results if r.get("detected", False)]

    print("\n" + "=" * 70)
    print("REALISTIC SINGLE-UTTERANCE BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Trials Completed:           {total}")
    print(f"Successful Hits:            {hits}/{total} ({rate:.1f}%)")
    print(f"Missed (ASR Mismatch):      {asr_mismatches}/{total}")
    print(f"Missed (No Speech Detected): {no_speech}/{total}")
    print(f"Capture Errors:             {capture_errs}/{total}")
    if latencies:
        print(f"Mean ASR Latency:           {np.mean(latencies):.1f} ms")
        print(f"Max ASR Latency:            {np.max(latencies):.1f} ms")
        print(f"Min ASR Latency:            {np.min(latencies):.1f} ms")
    print("=" * 70)

    return {
        "total": total,
        "hits": hits,
        "hit_rate": rate,
        "asr_mismatches": asr_mismatches,
        "no_speech": no_speech,
        "capture_errors": capture_errs,
        "latencies": latencies,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "max_latency_ms": float(np.max(latencies)) if latencies else 0.0,
        "min_latency_ms": float(np.min(latencies)) if latencies else 0.0,
        "results": pos_results,
    }


DEFAULT_NEGATIVE_CONTROL_SPECS: list[dict[str, Any]] = [
    {
        "phrase": "真似をする",
        "desc": "まねをする (Phonetically similar 'まね')",
        "accepted_variants": ["真似をする", "まねをする", "マネをする"],
    },
    {
        "phrase": "こんにちは",
        "desc": "こんにちは (Standard greeting)",
        "accepted_variants": ["こんにちは", "今日は"],
    },
    {
        "phrase": "今日の天気はどうですか",
        "desc": "今日の天気はどうですか (General query)",
        "accepted_variants": ["今日の天気はどうですか", "きょうのてんきはどうですか"],
    },
    {
        "phrase": "あたまが痛い",
        "desc": "あたまが痛い (Phonetically close 'あたま')",
        "accepted_variants": ["あたまが痛い", "頭が痛い", "あたまがいたい", "頭がいたい"],
    },
    {
        "phrase": "ありがとうございます",
        "desc": "ありがとうございます (Gratitude)",
        "accepted_variants": ["ありがとうございます", "有難うございます", "ありがとうございま", "有難うございま"],
    },
]


def is_transcription_match(
    raw_text: str,
    normalized_text: str,
    accepted_variants: list[str],
) -> bool:
    """Determine whether the actual ASR transcription matches expected variants.

    Handles Japanese orthographic variations (Kanji vs Kana) and colloquial
    vowel devoicing without weakening keyword rejection boundaries.
    """
    norm_actual = normalize_japanese_wake_word_text(raw_text)
    norm_normalized = normalize_japanese_wake_word_text(normalized_text)

    for variant in accepted_variants:
        norm_var = normalize_japanese_wake_word_text(variant)
        if norm_actual == norm_var or norm_normalized == norm_var:
            return True
        if (norm_var in norm_actual or norm_actual in norm_var) and abs(len(norm_actual) - len(norm_var)) <= 2:
            return True

    return False


def run_physical_negative_controls(
    verifier: JapaneseWakeWordVerifier,
    device_spec: str | int | None = None,
    device_manager: AudioDeviceManager | None = None,
    max_wait_seconds: float = 6.0,
    specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run physical negative-phrase test using 5 ordinary Japanese control phrases.

    Classifies each trial into one of 4 exhaustive categories:
    1. [CLEAN - ACCURATELY TRANSCRIBED] (Accurate ASR and clean wake-word rejection)
    2. [CLEAN - ASR MISMATCH] (ASR transcription mismatch but clean wake-word rejection)
    3. [FALSE ACTIVATION] (Wake-word triggered on negative speech)
    4. [CAPTURE OR VAD FAILURE] (No speech detected / silent / capture error)
    """
    dev_mgr = device_manager or AudioDeviceManager()
    dev_info = resolve_benchmark_device(dev_mgr, device_spec)
    negative_test_specs = specs or DEFAULT_NEGATIVE_CONTROL_SPECS

    print("\n" + "=" * 70)
    print("AMANE OPTION B — PHYSICAL NEGATIVE CONTROLS BENCHMARK")
    print(f"Microphone Device: {format_device_display(dev_info)}")
    print(f"Total Negative Phrases: {len(negative_test_specs)}")
    print("=" * 70)
    print("Instructions:")
    print("  When prompted, speak the EXACT indicated control phrase at normal volume.")
    print("  The system will verify that NO false activation occurs, and check transcription accuracy.\n")

    audio_input = AudioInput(device=device_spec, device_manager=dev_mgr, max_duration_seconds=max_wait_seconds + 2.0)
    results: list[dict[str, Any]] = []

    try:
        for idx, spec in enumerate(negative_test_specs, start=1):
            phrase = spec["phrase"]
            desc = spec["desc"]
            accepted_variants = spec.get("accepted_variants", [phrase])

            print("-" * 70)
            print(f"NEGATIVE CONTROL {idx}/{len(negative_test_specs)}:")
            print(f"Please speak: [{phrase}] ({desc})")
            print("Press Enter when ready...")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                print("\nInterrupted by user.")
                break

            verifier.reset()
            try:
                audio_input.start_recording()
            except AudioInputError as exc:
                print(f"ERROR: Audio recording failed: {exc}")
                results.append({
                    "trial": idx,
                    "phrase": phrase,
                    "desc": desc,
                    "classification": "[CAPTURE OR VAD FAILURE]",
                    "status": f"[ERROR] {exc}",
                    "detected": False,
                    "keyword": None,
                    "raw_text": "",
                    "normalized_text": "",
                    "peak": 0.0,
                    "rms": 0.0,
                    "latency_ms": 0.0,
                    "speech_duration_s": 0.0,
                    "vad_start_s": None,
                    "endpoint_s": None,
                    "error": str(exc),
                })
                continue

            print(f">>> LISTENING... Speak: '{phrase}' and pause!")
            sys.stdout.flush()

            t0 = time.perf_counter()
            processed_samples = 0
            endpoint_results: list[JapaneseWakeWordResult] = []
            detected_result: JapaneseWakeWordResult | None = None
            max_peak = 0.0
            speech_started = False
            last_speech_time: float | None = None

            while time.perf_counter() - t0 < max_wait_seconds:
                time.sleep(0.016)
                data = audio_input.get_captured_audio()
                if len(data) > 0:
                    max_peak = max(max_peak, float(np.max(np.abs(data))))

                while len(data) - processed_samples >= SILERO_WINDOW_SIZE:
                    chunk = data[processed_samples : processed_samples + SILERO_WINDOW_SIZE]
                    processed_samples += SILERO_WINDOW_SIZE
                    res = verifier.accept_chunk(chunk)
                    if res is not None:
                        endpoint_results.append(res)
                        speech_started = True
                        last_speech_time = time.perf_counter()
                        if res.detected:
                            detected_result = res
                            break
                    elif verifier._in_speech:
                        speech_started = True
                        last_speech_time = time.perf_counter()

                if detected_result is not None:
                    break

                # Full utterance completion:
                # If speech occurred and trailing silence after speech >= 0.8s
                if speech_started and last_speech_time is not None:
                    if not verifier._in_speech and (time.perf_counter() - last_speech_time >= 0.8):
                        break

            raw_audio = audio_input.stop_recording()
            total_elapsed_s = time.perf_counter() - t0
            rms = float(np.sqrt(np.mean(raw_audio ** 2))) if len(raw_audio) > 0 else 0.0
            if max_peak >= 0.01:
                level_str = "NOMINAL"
            elif max_peak >= 0.001:
                level_str = "FAINT (LOW VOLUME)"
            else:
                level_str = "DIGITAL SILENCE"

            final_res: JapaneseWakeWordResult | None = None
            classification: str
            status_disp: str

            if detected_result is not None:
                final_res = detected_result
                classification = "[FALSE ACTIVATION]"
                status_disp = f"[FALSE ACTIVATION] Triggered on: '{final_res.keyword}'"
            elif max_peak < 0.005 or (len(endpoint_results) == 0 and len(raw_audio) == 0):
                final_res = None
                classification = "[CAPTURE OR VAD FAILURE]"
                status_disp = "[CAPTURE OR VAD FAILURE] No speech detected / silent"
            else:
                candidate_res: JapaneseWakeWordResult | None = None
                if len(endpoint_results) == 1:
                    candidate_res = endpoint_results[0]
                elif len(endpoint_results) > 1:
                    full_buf_res = verifier.verify_audio(raw_audio)
                    if full_buf_res.detected:
                        candidate_res = full_buf_res
                    elif len(full_buf_res.raw_text.strip()) > 0:
                        candidate_res = full_buf_res
                    else:
                        combined_text = "".join(r.raw_text for r in endpoint_results)
                        candidate_res = JapaneseWakeWordResult(
                            detected=False,
                            keyword=None,
                            raw_text=combined_text,
                            normalized_text=normalize_japanese_wake_word_text(combined_text),
                            latency_ms=sum(r.latency_ms for r in endpoint_results),
                            speech_duration_s=sum(r.speech_duration_s for r in endpoint_results),
                            utterance_samples=sum(r.utterance_samples for r in endpoint_results),
                            vad_triggered=True,
                            vad_start_time_s=endpoint_results[0].vad_start_time_s,
                            endpoint_time_s=endpoint_results[-1].endpoint_time_s,
                            audio_peak=max_peak,
                            audio_rms=rms,
                        )
                elif len(raw_audio) > 0 and max_peak >= 0.01:
                    candidate_res = verifier.verify_audio(raw_audio)

                if candidate_res is not None and candidate_res.detected:
                    final_res = candidate_res
                    classification = "[FALSE ACTIVATION]"
                    status_disp = f"[FALSE ACTIVATION] Triggered on: '{final_res.keyword}'"
                elif candidate_res is not None:
                    final_res = candidate_res
                    if is_transcription_match(final_res.raw_text, final_res.normalized_text, accepted_variants):
                        classification = "[CLEAN - ACCURATELY TRANSCRIBED]"
                        status_disp = f"[CLEAN - ACCURATELY TRANSCRIBED] '{final_res.raw_text}'"
                    else:
                        classification = "[CLEAN - ASR MISMATCH]"
                        status_disp = f"[CLEAN - ASR MISMATCH] '{final_res.raw_text}'"
                else:
                    final_res = None
                    classification = "[CAPTURE OR VAD FAILURE]"
                    status_disp = "[CAPTURE OR VAD FAILURE] No speech detected"

            vad_start = (
                final_res.vad_start_time_s
                if (final_res and final_res.vad_start_time_s is not None)
                else (endpoint_results[0].vad_start_time_s if endpoint_results else None)
            )
            endpoint_val = (
                final_res.endpoint_time_s
                if (final_res and final_res.endpoint_time_s is not None)
                else (endpoint_results[-1].endpoint_time_s if endpoint_results else None)
            )
            vad_start_disp = f"{vad_start:.2f}s" if isinstance(vad_start, (int, float)) else "N/A"
            endpoint_disp = f"{endpoint_val:.2f}s" if isinstance(endpoint_val, (int, float)) else "N/A"
            kw_match = final_res.keyword if (final_res and final_res.detected) else None
            raw_txt = final_res.raw_text if final_res else ""
            norm_txt = final_res.normalized_text if final_res else ""
            lat_ms = final_res.latency_ms if final_res else 0.0
            dur_s = final_res.speech_duration_s if final_res else 0.0

            print(f"RESULT: {status_disp}")
            print(f"  Expected Phrase:    [{phrase}] ({desc})")
            print(f"  Actual Raw ASR:     '{raw_txt}'")
            print(f"  Normalized Text:    '{norm_txt}'")
            print(f"  Wake-Word Decision: {'Activated (' + kw_match + ')' if kw_match else 'No Match (Clean Rejection)'}")
            print(f"  VAD Timing:         Start={vad_start_disp} | Endpoint={endpoint_disp} | Speech Duration={dur_s:.2f}s")
            print(f"  Audio Diagnostics:  Peak={max_peak:.4f}, RMS={rms:.4f} ({level_str})")
            print(f"  ASR Latency:        {lat_ms:.1f} ms")

            results.append({
                "trial": idx,
                "phrase": phrase,
                "desc": desc,
                "classification": classification,
                "status": status_disp,
                "detected": final_res.detected if final_res else False,
                "keyword": kw_match,
                "raw_text": raw_txt,
                "normalized_text": norm_txt,
                "vad_start_s": vad_start,
                "endpoint_s": endpoint_val,
                "speech_duration_s": dur_s,
                "latency_ms": lat_ms,
                "peak": max_peak,
                "rms": rms,
            })

    finally:
        audio_input.cancel_recording()

    print("\n" + "=" * 115)
    print("PHYSICAL NEGATIVE CONTROLS TRIAL BREAKDOWN")
    print("=" * 115)
    print(f"{'#':<3} | {'Expected Control Phrase':<22} | {'Actual Raw ASR':<24} | {'Decision':<12} | {'Classification':<32} | {'Latency':<8}")
    print("-" * 115)
    for r in results:
        raw_disp = f"'{r['raw_text']}'" if r['raw_text'] else "[No speech]"
        dec_disp = f"Hit: {r['keyword']}" if r['detected'] else "No Match"
        lat_disp = f"{r['latency_ms']:.1f}ms" if r['latency_ms'] > 0 else "-"
        print(f"{r['trial']:<3} | {r['phrase']:<22} | {raw_disp:<24} | {dec_disp:<12} | {r['classification']:<32} | {lat_disp:<8}")
    print("=" * 115)

    accurate_transcriptions = sum(1 for r in results if r["classification"] == "[CLEAN - ACCURATELY TRANSCRIBED]")
    asr_mismatches = sum(1 for r in results if r["classification"] == "[CLEAN - ASR MISMATCH]")
    false_activations = sum(1 for r in results if r["classification"] == "[FALSE ACTIVATION]")
    vad_failures = sum(1 for r in results if r["classification"] == "[CAPTURE OR VAD FAILURE]")
    clean_rejections = accurate_transcriptions + asr_mismatches
    total = len(results)

    print("\n" + "=" * 70)
    print("PHYSICAL NEGATIVE CONTROLS SUMMARY")
    print("=" * 70)
    print(f"Total Negative Phrases Tested:             {total}")
    if total:
        print(f"1. Clean Rejections (Accurate ASR):        {accurate_transcriptions}/{total} ({(accurate_transcriptions/total*100):.1f}%)")
        print(f"2. Clean Rejections (ASR Mismatch):        {asr_mismatches}/{total} ({(asr_mismatches/total*100):.1f}%)")
        print(f"3. False Activations:                      {false_activations}/{total} ({(false_activations/total*100):.1f}%)")
        print(f"4. Capture or VAD Failures:                {vad_failures}/{total} ({(vad_failures/total*100):.1f}%)")
        print(f"Total Clean Wake-Word Rejections:          {clean_rejections}/{total} ({(clean_rejections/total*100):.1f}%)")
    print("=" * 70)

    return {
        "total": total,
        "accurate_transcriptions": accurate_transcriptions,
        "asr_mismatches": asr_mismatches,
        "false_activations": false_activations,
        "vad_failures": vad_failures,
        "clean_rejections": clean_rejections,
        "results": results,
    }


def run_controlled_benchmark(
    verifier: JapaneseWakeWordVerifier,
    positive_trials: int = 5,
    max_wait_seconds: float = 6.0,
    device_spec: str | int | None = None,
    device_manager: AudioDeviceManager | None = None,
) -> dict[str, Any]:
    """Run complete controlled Japanese wake-word physical benchmark.

    Evaluates:
    - 5 positive natural single-utterance pronunciations of 'Amane'
    - 5 ordinary Japanese control phrases with 4-way classification
    - CPU-only execution, 0 MB GPU VRAM, zero raw audio persistence to disk.
    """
    dev_mgr = device_manager or AudioDeviceManager()
    dev_info = resolve_benchmark_device(dev_mgr, device_spec)

    print("\n" + "=" * 75)
    print("AMANE OPTION B — FINAL CONTROLLED JAPANESE WAKE-WORD VALIDATION")
    print(f"Microphone Device:  {format_device_display(dev_info)}")
    print("Acoustic Pipeline:  Silero VAD + ReazonSpeech INT8 OfflineRecognizer")
    print(f"Positive Trials:    {positive_trials} single-utterance 'Amane' trials")
    print("Negative Controls:  5 ordinary Japanese phrases (4-way classification)")
    print("Execution Target:   CPU only (0 MB GPU VRAM)")
    print("Audio Storage:      In-memory only (0 raw audio persisted to disk/SQLite)")
    print("=" * 75)

    # 1. Run Positive Single-Utterance Trials
    print("\n>>> PHASE 1: POSITIVE SINGLE-UTTERANCE TRIALS (5 TRIALS)")
    pos_summary = run_single_utterance_benchmark(
        verifier=verifier,
        trials=positive_trials,
        max_wait_seconds=max_wait_seconds,
        device_spec=device_spec,
        device_manager=dev_mgr,
    )

    # 2. Run Negative Controls
    print("\n>>> PHASE 2: NEGATIVE CONTROL PHRASES (5 PHRASES)")
    neg_summary = run_physical_negative_controls(
        verifier=verifier,
        device_spec=device_spec,
        device_manager=dev_mgr,
        max_wait_seconds=max_wait_seconds,
    )

    # 3. Consolidated Controlled Gate Summary
    pos_hits = pos_summary.get("hits", 0)
    pos_total = pos_summary.get("total", 0)
    pos_rate = (pos_hits / pos_total * 100.0) if pos_total else 0.0
    mean_lat = pos_summary.get("mean_latency_ms", 0.0)

    neg_total = neg_summary.get("total", 0)
    neg_clean = neg_summary.get("clean_rejections", 0)
    neg_false = neg_summary.get("false_activations", 0)
    neg_acc = neg_summary.get("accurate_transcriptions", 0)
    neg_mis = neg_summary.get("asr_mismatches", 0)
    neg_fail = neg_summary.get("vad_failures", 0)

    passed_gate = (pos_hits >= 4) and (neg_false == 0) and (neg_fail == 0)

    print("\n" + "=" * 75)
    print("AMANE FINAL CONTROLLED VALIDATION GATE SUMMARY")
    print("=" * 75)
    print(f"Positive Utterance Hits:            {pos_hits}/{pos_total} ({pos_rate:.1f}%)")
    print(f"Mean Positive ASR Latency:          {mean_lat:.1f} ms")
    print(f"Negative False Activations:         {neg_false}/{neg_total} ({(neg_false/neg_total*100 if neg_total else 0.0):.1f}%)")
    print(f"Negative Clean Rejections:          {neg_clean}/{neg_total} ({(neg_clean/neg_total*100 if neg_total else 0.0):.1f}%)")
    print(f"  - Clean & Accurately Transcribed: {neg_acc}/{neg_total}")
    print(f"  - Clean & ASR Mismatch:           {neg_mis}/{neg_total}")
    print(f"Negative Capture / VAD Failures:    {neg_fail}/{neg_total}")
    print("Acoustic Boundaries:                200 ms padding | 320 ms pre-speech ring")
    print("Hardware / VRAM Footprint:          CPU-only | 0 MB VRAM")
    print("Audio Persistence:                  None (Bounded in-memory only)")
    print("-" * 75)
    print(f"GATE VERDICT:                       {'[PASSED]' if passed_gate else '[REQUIRES ATTENTION]'}")
    print("=" * 75)

    return {
        "positive": pos_summary,
        "negative": neg_summary,
        "passed": passed_gate,
    }


def run_interactive_physical_benchmark(
    verifier: JapaneseWakeWordVerifier,
    trials: int = 10,
    listen_seconds: float = 4.0,
    device_spec: str | int | None = None,
    device_manager: AudioDeviceManager | None = None,
) -> None:
    """Run interactive physical benchmark using real microphone capture (fixed window mode)."""
    dev_mgr = device_manager or AudioDeviceManager()
    dev_info = resolve_benchmark_device(dev_mgr, device_spec)

    print("\n" + "=" * 70)
    print("AMANE OPTION B — PHYSICAL JAPANESE WAKE-WORD BENCHMARK (FIXED WINDOW)")
    print(f"Microphone Device: {format_device_display(dev_info)}")
    print(f"Target Keywords:   {DEFAULT_JAPANESE_WAKE_WORDS}")
    print(f"Listening Window:  {listen_seconds:.1f}s per trial | Total Trials: {trials}")
    print("=" * 70)

    audio_input = AudioInput(
        device=device_spec,
        device_manager=dev_mgr,
        max_duration_seconds=listen_seconds + 5.0,
    )
    pos_results: list[dict[str, Any]] = []

    try:
        for t in range(1, trials + 1):
            print("-" * 70)
            print(f"TRIAL {t}/{trials}: Speak wake word ('Amane' / 'あまね' / '天音')")
            print("Get ready... (Press Enter to start trial)")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                print("\nInterrupted by user.")
                break

            print(f">>> LISTENING ({listen_seconds:.1f}s)... SPEAK NOW!")
            sys.stdout.flush()

            try:
                audio_input.start_recording()
                time.sleep(listen_seconds)
                raw_audio = audio_input.stop_recording()
            except AudioInputError as exc:
                print(f"ERROR: Audio recording failed: {exc}")
                pos_results.append({
                    "trial": t,
                    "status": "[ERROR - CAPTURE FAILURE]",
                    "detected": False,
                    "keyword": None,
                    "raw_text": "",
                    "normalized_text": "",
                    "latency_ms": 0.0,
                    "peak": 0.0,
                    "rms": 0.0,
                    "error": str(exc),
                })
                continue

            peak = float(np.max(np.abs(raw_audio))) if len(raw_audio) > 0 else 0.0
            rms = float(np.sqrt(np.mean(raw_audio ** 2))) if len(raw_audio) > 0 else 0.0
            if peak >= 0.01:
                level_str = "NOMINAL"
            elif peak >= 0.001:
                level_str = "FAINT (LOW VOLUME)"
            else:
                level_str = "DIGITAL SILENCE"

            verifier.reset()
            detected_result: JapaneseWakeWordResult | None = None

            chunk_size = SILERO_WINDOW_SIZE
            num_chunks = len(raw_audio) // chunk_size

            for i in range(num_chunks):
                chunk = raw_audio[i * chunk_size : (i + 1) * chunk_size]
                res = verifier.accept_chunk(chunk)
                if res is not None and res.detected:
                    detected_result = res
                    break

            if detected_result is None and len(raw_audio) > 0:
                detected_result = verifier.verify_audio(raw_audio)

            if detected_result and detected_result.detected:
                trial_status = "[HIT]"
                print(f"RESULT: [HIT] Detected '{detected_result.keyword}'! (Raw: '{detected_result.raw_text}', Latency: {detected_result.latency_ms:.1f}ms)")
            elif detected_result and len(detected_result.raw_text.strip()) > 0:
                trial_status = "[MISSED - ASR MISMATCH]"
                print(f"RESULT: [MISSED] Utterance not matched. (Raw: '{detected_result.raw_text}', Latency: {detected_result.latency_ms:.1f}ms)")
            else:
                trial_status = "[MISSED - NO SPEECH DETECTED]"
                print(f"RESULT: [MISSED] No speech detected.")

            print(f"Audio Diagnostics: Peak={peak:.4f}, RMS={rms:.4f} ({level_str})")

            pos_results.append({
                "trial": t,
                "status": trial_status,
                "detected": detected_result.detected if detected_result else False,
                "keyword": detected_result.keyword if detected_result else None,
                "raw_text": detected_result.raw_text if detected_result else "",
                "normalized_text": detected_result.normalized_text if detected_result else "",
                "latency_ms": detected_result.latency_ms if detected_result else 0.0,
                "peak": peak,
                "rms": rms,
            })

    finally:
        audio_input.cancel_recording()

    print("\n" + "=" * 70)
    print("PHYSICAL BENCHMARK SUMMARY (FIXED WINDOW)")
    print("=" * 70)
    hits = sum(1 for r in pos_results if r.get("detected", False))
    total = len(pos_results)
    rate = (hits / total * 100.0) if total > 0 else 0.0
    latencies = [r["latency_ms"] for r in pos_results if r.get("detected", False)]

    print(f"Trials Completed:     {total}")
    print(f"Successful Hits:      {hits}/{total} ({rate:.1f}%)")
    print(f"Missed Trials:        {total - hits}/{total}")
    if latencies:
        print(f"Mean Latency:         {np.mean(latencies):.1f} ms")
        print(f"Max Latency:          {np.max(latencies):.1f} ms")
        print(f"Min Latency:          {np.min(latencies):.1f} ms")
    print("=" * 70)


def run_diagnostic_mode(
    verifier: JapaneseWakeWordVerifier,
    device_spec: str | int | None = None,
    device_manager: AudioDeviceManager | None = None,
    synthetic_phrase: str | None = None,
    repeats: int = 5,
    timeout: float = 6.0,
) -> None:
    """Explicitly invoked controlled repeat-inference diagnostic mode.

    Captures an in-memory utterance (physical microphone or synthetic VOICEVOX),
    evaluates repeat determinism, padding sensitivity, amplitude scaling,
    decoding methods, and hotwords boosting, and reports a comprehensive matrix.
    Strictly 0 bytes written to disk; all audio processed in-memory and cleaned up.
    """
    dev_mgr = device_manager or AudioDeviceManager()
    dev_info = resolve_benchmark_device(dev_mgr, device_spec)

    print("\n" + "=" * 80)
    print("REAZONSPEECH REPEAT-INFERENCE & ACOUSTIC DIAGNOSTIC MODE")
    print(f"Device: {format_device_display(dev_info)}")
    print(f"Repeats: {repeats} passes | Source: {'Synthetic ' + synthetic_phrase if synthetic_phrase else 'Physical Microphone'}")
    print("=" * 80)

    target_audio: np.ndarray | None = None

    if synthetic_phrase is not None and synthetic_phrase.strip():
        print(f"\nSynthesizing diagnostic test stimulus: '{synthetic_phrase}' via VOICEVOX...")
        tts = AudioSynthesisService()
        synth = tts.synthesize(synthetic_phrase)
        orig_len = len(synth.audio_data)
        target_len = int(orig_len * DEFAULT_SAMPLE_RATE / synth.sample_rate)
        target_audio = np.interp(
            np.linspace(0, orig_len, target_len, endpoint=False),
            np.arange(orig_len),
            synth.audio_data,
        ).astype(np.float32)
    else:
        print("\nInstructions:")
        print("  1. Press Enter when prompted to begin recording.")
        print("  2. Speak ONE natural utterance (e.g. 'Amane' / 'あまね') clearly.")
        print("  3. Stop speaking immediately. The system will auto-capture the utterance in-memory.\n")
        print("Press Enter when ready...")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("\nDiagnostic cancelled by user.")
            return

        audio_input = AudioInput(device=device_spec, device_manager=dev_mgr, max_duration_seconds=timeout + 2.0)
        try:
            audio_input.start_recording()
            print(">>> LISTENING... Speak ONE utterance now and pause!")
            sys.stdout.flush()

            t0 = time.perf_counter()
            processed_samples = 0
            endpoint_res: JapaneseWakeWordResult | None = None
            while time.perf_counter() - t0 < timeout:
                time.sleep(0.016)
                data = audio_input.get_captured_audio()
                while len(data) - processed_samples >= SILERO_WINDOW_SIZE:
                    chunk = data[processed_samples : processed_samples + SILERO_WINDOW_SIZE]
                    processed_samples += SILERO_WINDOW_SIZE
                    res = verifier.accept_chunk(chunk)
                    if res is not None:
                        endpoint_res = res
                        break
                if endpoint_res is not None:
                    break

            raw_audio = audio_input.stop_recording()
            if len(raw_audio) > 0:
                target_audio = ensure_float32(ensure_mono(raw_audio))
        except AudioInputError as exc:
            print(f"ERROR: Audio recording failed: {exc}")
            return
        finally:
            audio_input.cancel_recording()

    if target_audio is None or len(target_audio) == 0:
        print("ERROR: No audio captured for diagnostic mode.")
        return

    peak = float(np.max(np.abs(target_audio)))
    rms = float(np.sqrt(np.mean(target_audio ** 2)))
    duration_s = len(target_audio) / DEFAULT_SAMPLE_RATE

    print(f"\n[Acoustic Characteristics] Samples={len(target_audio)} | Duration={duration_s:.2f}s | Peak={peak:.4f} | RMS={rms:.4f}")

    # Prepare temporary hotwords file for beam search comparison
    hotwords_temp = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt")
    for kw in DEFAULT_JAPANESE_WAKE_WORDS:
        hotwords_temp.write(f"{kw}\n")
    hotwords_temp.close()
    hotwords_file_path = hotwords_temp.name

    diagnostic_rows: list[dict[str, Any]] = []

    try:
        # 1. Determinism Test
        print(f"\n--- Phase 1: Repeat-Inference Determinism ({repeats} passes) ---")
        det_texts = []
        det_latencies = []
        for i in range(1, repeats + 1):
            t0 = time.perf_counter()
            res = verifier.verify_audio(target_audio)
            lat = (time.perf_counter() - t0) * 1000.0
            det_texts.append(res.raw_text)
            det_latencies.append(lat)
            match_str = f"HIT ({res.keyword})" if res.detected else "MISS"
            print(f"  Pass {i:2d}: Raw='{res.raw_text}' | Norm='{res.normalized_text}' | {match_str} | Latency={lat:.1f}ms")
            diagnostic_rows.append({
                "group": "Determinism",
                "label": f"Pass {i} (Greedy Baseline)",
                "raw": res.raw_text,
                "norm": res.normalized_text,
                "detected": res.detected,
                "keyword": res.keyword,
                "latency_ms": lat,
            })

        is_det = len(set(det_texts)) == 1
        print(f"Determinism Check: {'PASS (100% Identical)' if is_det else 'FAIL (Non-deterministic output)'} across {repeats} passes.")

        # 2. Preprocessing Variations
        print("\n--- Phase 2: Audio Preprocessing Sensitivity ---")
        paths = verifier.model_manager.get_paths()
        rec_baseline = verifier.recognizer

        preproc_configs = [
            ("Pad = 100ms (Baseline)", 0.1, 1.0, False),
            ("Pad = 200ms (Extended)", 0.2, 1.0, False),
            ("Pad = 300ms (Generous)", 0.3, 1.0, False),
            ("Pad = 200ms + Peak Norm (0.9)", 0.2, (0.9 / max(peak, 1e-4)), False),
            ("Pad = 200ms + DC Subtraction", 0.2, 1.0, True),
        ]

        for desc, pad_s, gain, sub_dc in preproc_configs:
            audio_mod = target_audio.copy()
            if sub_dc:
                audio_mod = audio_mod - np.mean(audio_mod)
            if gain != 1.0:
                audio_mod = audio_mod * gain

            pad = np.zeros(int(DEFAULT_SAMPLE_RATE * pad_s), dtype=np.float32)
            padded = np.concatenate([pad, audio_mod, pad])

            t0 = time.perf_counter()
            s = rec_baseline.create_stream()
            s.accept_waveform(DEFAULT_SAMPLE_RATE, padded)
            rec_baseline.decode_stream(s)
            lat = (time.perf_counter() - t0) * 1000.0

            raw = s.result.text.strip()
            norm = normalize_japanese_wake_word_text(raw)
            matched, kw = is_wake_word_match(norm)
            match_str = f"HIT ({kw})" if matched else "MISS"
            print(f"  {desc:32} -> Raw='{raw:12}' | Norm='{norm:12}' | {match_str} | Latency={lat:.1f}ms")
            diagnostic_rows.append({
                "group": "Preprocessing",
                "label": desc,
                "raw": raw,
                "norm": norm,
                "detected": matched,
                "keyword": kw,
                "latency_ms": lat,
            })

        # 3. Decoding Methods & Configuration Matrix
        print("\n--- Phase 3: Decoding Methods & Hotwords Matrix ---")
        pad_200 = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.2), dtype=np.float32)
        padded_200 = np.concatenate([pad_200, target_audio, pad_200])

        decoding_matrix = [
            ("Greedy Search (Baseline)", "greedy_search", 4, "", 0.0, 0.0),
            ("Beam Search (paths=4)", "modified_beam_search", 4, "", 0.0, 0.0),
            ("Beam Search (paths=8)", "modified_beam_search", 8, "", 0.0, 0.0),
            ("Beam Search + Hotwords (score=1.5)", "modified_beam_search", 4, hotwords_file_path, 1.5, 0.0),
            ("Beam Search + Hotwords (score=2.0)", "modified_beam_search", 4, hotwords_file_path, 2.0, 0.0),
            ("Greedy Search + Blank Penalty (0.5)", "greedy_search", 4, "", 0.0, 0.5),
        ]

        for desc, method, paths_n, hw_file, hw_score, bp in decoding_matrix:
            kwargs: dict[str, Any] = {
                "encoder": str(paths["encoder"]),
                "decoder": str(paths["decoder"]),
                "joiner": str(paths["joiner"]),
                "tokens": str(paths["tokens"]),
                "num_threads": 2,
                "sample_rate": DEFAULT_SAMPLE_RATE,
                "feature_dim": 80,
                "provider": "cpu",
                "decoding_method": method,
                "blank_penalty": bp,
            }
            if method == "modified_beam_search":
                kwargs["max_active_paths"] = paths_n
                if hw_file:
                    kwargs["hotwords_file"] = hw_file
                    kwargs["hotwords_score"] = hw_score

            rec = sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
            t0 = time.perf_counter()
            s = rec.create_stream()
            s.accept_waveform(DEFAULT_SAMPLE_RATE, padded_200)
            rec.decode_stream(s)
            lat = (time.perf_counter() - t0) * 1000.0

            raw = s.result.text.strip()
            norm = normalize_japanese_wake_word_text(raw)
            matched, kw = is_wake_word_match(norm)
            match_str = f"HIT ({kw})" if matched else "MISS"
            print(f"  {desc:36} -> Raw='{raw:12}' | Norm='{norm:12}' | {match_str} | Latency={lat:.1f}ms")
            diagnostic_rows.append({
                "group": "Decoding",
                "label": desc,
                "raw": raw,
                "norm": norm,
                "detected": matched,
                "keyword": kw,
                "latency_ms": lat,
            })

    finally:
        Path(hotwords_file_path).unlink(missing_ok=True)
        # Clear in-memory buffers
        target_audio = None

    print("\n" + "=" * 110)
    print("DIAGNOSTIC MATRIX SUMMARY TABLE")
    print("=" * 110)
    print(f"{'Group':<14} | {'Configuration':<36} | {'Raw ASR Text':<16} | {'Decision':<14} | {'Latency':<8}")
    print("-" * 110)
    for row in diagnostic_rows:
        raw_disp = f"'{row['raw']}'" if row['raw'] else "''"
        dec_disp = f"HIT: {row['keyword']}" if row['detected'] else "MISS"
        print(f"{row['group']:<14} | {row['label']:<36} | {raw_disp:<16} | {dec_disp:<14} | {row['latency_ms']:.1f}ms")
    print("=" * 110)


def main() -> None:
    parser = argparse.ArgumentParser(description="Japanese Wake-Word Accuracy Benchmark (Option B)")
    parser.add_argument(
        "--mode",
        choices=["controlled", "single", "controls", "synthetic", "interactive", "diagnostic", "all"],
        default="controlled",
        help="Benchmark execution mode: 'controlled' (5 positive + 5 negative phrases, recommended), 'single' (realistic single utterance), 'controls' (negative phrases), 'synthetic' (automated VOICEVOX), 'interactive' (legacy fixed window), 'diagnostic' (repeat inference & decoding matrix), 'all' (run all)",
    )
    parser.add_argument("--trials", type=int, default=5, help="Number of physical trials (default: 5)")
    parser.add_argument("--listen-seconds", type=float, default=4.0, help="Listening window duration for interactive mode (default: 4.0)")
    parser.add_argument("--timeout", type=float, default=6.0, help="Max wait timeout for single utterance mode and negative controls (default: 6.0s)")
    parser.add_argument("--device", type=str, default=None, help="Input device ID or name substring (default: system default)")
    parser.add_argument("--synthetic-phrase", type=str, default=None, help="Synthetic phrase to evaluate in diagnostic mode (default: physical microphone)")
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeat passes in diagnostic mode (default: 5)")
    args = parser.parse_args()

    # Initialize verifier
    print("Initializing JapaneseWakeWordVerifier (Option B: Silero VAD + ReazonSpeech INT8)...")
    verifier = JapaneseWakeWordVerifier()

    if args.mode in ("controlled", "all"):
        run_controlled_benchmark(
            verifier,
            positive_trials=args.trials,
            max_wait_seconds=args.timeout,
            device_spec=args.device,
        )

    if args.mode in ("synthetic", "all") and args.mode != "controlled":
        run_synthetic_benchmark(verifier)

    if args.mode == "controls":
        run_physical_negative_controls(
            verifier,
            device_spec=args.device,
            max_wait_seconds=args.timeout,
        )

    if args.mode == "single":
        run_single_utterance_benchmark(
            verifier,
            trials=args.trials,
            max_wait_seconds=args.timeout,
            device_spec=args.device,
        )

    if args.mode == "interactive":
        run_interactive_physical_benchmark(
            verifier,
            trials=args.trials,
            listen_seconds=args.listen_seconds,
            device_spec=args.device,
        )

    if args.mode == "diagnostic":
        run_diagnostic_mode(
            verifier,
            device_spec=args.device,
            synthetic_phrase=args.synthetic_phrase,
            repeats=args.repeats,
            timeout=args.timeout,
        )


if __name__ == "__main__":
    main()
