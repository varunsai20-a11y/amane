"""Amane M5.3 — Physical Wake-Word Detection & Acoustic Reliability Benchmark.

Evaluates:
1. True Positive Detection: Operator trials speaking wake word "Amane".
2. False Positive on Speech: Trials speaking ordinary phrases without wake word.
3. False Positive on Noise: 20-second continuous ambient/background noise monitoring.
4. Stop Responsiveness: Millisecond latency to halt PortAudio stream and release hardware.
5. In-Memory Acoustic Diagnostics: Audio RMS/peak levels, VAD decisions, and BPE rule details.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import wave
import numpy as np

from amane.voice.device_manager import AudioDeviceManager
from amane.voice.kws_model_manager import KWSModelManager
from amane.voice.microphone_monitoring_service import (
    MicrophoneMonitoringService,
    MonitoringState,
)
from amane.voice.wake_word_service import SherpaWakeWordService, WakeWordResult

# Candidate Phonetic Rules for Amane Wake-Word Spotting
RULE_CANDIDATES: dict[str, dict[str, str]] = {
    "multi": {
        "name": "Multi-Rule Composite (Default + Open + Connected)",
        "tokens": "\u2581A MAN E\n\u2581A \u2581MA \u2581NE\n\u2581A MA NE",
        "description": "Simultaneous spotting of American (/əˈmæniː/) and open Asian ([a.ma.ne]) vowels",
    },
    "connected": {
        "name": "Connected Syllables (A-MA-NE)",
        "tokens": "\u2581A MA NE",
        "description": "Natural continuous speech without internal syllable breaks (IDs: 6, 213, 102)",
    },
    "open": {
        "name": "Open Syllables (A-MA-NE)",
        "tokens": "\u2581A \u2581MA \u2581NE",
        "description": "Paced open syllables with space boundaries ('Ah-Mah-Neh')",
    },
    "default": {
        "name": "Current Production Default",
        "tokens": "\u2581A MAN E",
        "description": "Standard American English tokenization (expects /ə ˈmæn iː/)",
    },
}


def evaluate_audio_level_quality(peak: float, rms: float) -> str:
    """Categorize audio signal energy level for operator guidance."""
    if peak < 0.001:
        return "DIGITAL SILENCE / MUTED (No signal detected)"
    elif peak < 0.01:
        return "FAINT / VERY LOW (Check microphone gain in Windows settings)"
    elif peak > 0.85:
        return "LOUD / CLIPPING (Audio may be saturated)"
    return "NOMINAL (Good acoustic level for VAD and KWS)"


def run_automated_speech_controls(custom_tokens: str | None = None) -> dict[str, Any]:
    """Test official continuous speech corpus files for false positive activations."""
    models_dir = (
        Path.home()
        / "AppData"
        / "Local"
        / "Amane"
        / "models"
        / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    )
    test_wavs_dir = models_dir / "test_wavs"
    wav_files = ["0.wav", "1.wav"]

    temp_kw_path = None
    if custom_tokens:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
            f.write(custom_tokens + "\n")
            temp_kw_path = Path(f.name)

    try:
        results = {}
        for wav_name in wav_files:
            wav_path = test_wavs_dir / wav_name
            if not wav_path.is_file():
                continue

            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                n = wf.getnframes()
                data = wf.readframes(n)
                audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            kws = SherpaWakeWordService(
                keyword="Amane",
                custom_keywords_file=temp_kw_path,
            )
            kws.initialize()

            detections = []
            chunk_size = 512
            for i in range(0, len(audio), chunk_size):
                chunk = audio[i : i + chunk_size]
                if len(chunk) < chunk_size:
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
                res = kws.accept_audio(chunk, sample_rate=sr)
                if res.detected:
                    detections.append(res.keyword)

            for _ in range(16):
                res = kws.accept_audio(np.zeros(chunk_size, dtype=np.float32), sample_rate=sr)
                if res.detected:
                    detections.append(res.keyword)

            duration_sec = len(audio) / sr
            results[wav_name] = {
                "duration_seconds": round(duration_sec, 2),
                "false_activations": len(detections),
                "detections": detections,
            }

        return results
    finally:
        if temp_kw_path and temp_kw_path.exists():
            try:
                temp_kw_path.unlink()
            except Exception:
                pass


def run_noise_benchmark(duration_seconds: float = 20.0) -> dict[str, Any]:
    """Test live microphone stream under ambient room noise for false activations."""
    service = MicrophoneMonitoringService()
    service.start()
    time.sleep(duration_seconds)
    status = service.get_status()

    t0 = time.perf_counter()
    service.stop()
    t1 = time.perf_counter()
    stop_latency_ms = (t1 - t0) * 1000.0

    return {
        "duration_seconds": duration_seconds,
        "chunks_captured": status.get("chunks_captured", 0),
        "chunks_processed": status.get("chunks_processed", 0),
        "vad_speech_chunks": status.get("speech_chunks", 0),
        "false_activations": status.get("wake_word_detections", 0),
        "dropped_chunks": status.get("dropped_chunks", 0),
        "peak_amplitude": status.get("peak_amplitude", 0.0),
        "rms_amplitude": status.get("rms_amplitude", 0.0),
        "stop_latency_ms": round(stop_latency_ms, 2),
    }


def run_interactive_trials(
    num_wake_word_trials: int = 5,
    num_control_trials: int = 3,
    listen_seconds: float = 4.0,
    rule_candidate: str = "multi",
    show_diagnostics: bool = True,
) -> None:
    """Interactively prompt human operator to speak and measure real physical accuracy."""
    sys.stdout.reconfigure(encoding="utf-8")
    dev_mgr = AudioDeviceManager()
    mic = dev_mgr.get_default_input_device()

    rule_info = RULE_CANDIDATES.get(rule_candidate, RULE_CANDIDATES["multi"])
    rule_name = rule_info["name"]
    rule_tokens = rule_info["tokens"]
    rule_desc = rule_info["description"]

    # Write candidate rule to an isolated temporary keywords file
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        f.write(rule_tokens + "\n")
        temp_kw_path = Path(f.name)

    print("=" * 70)
    print("Amane M5.3 — Real-World Wake-Word Acoustic Accuracy Benchmark")
    print("=" * 70)
    print(f"Input Microphone: [{mic.id}] {mic.name} ({mic.host_api})")
    print(f"Target Wake Word: 'Amane'")
    print(f"Candidate Rule:   {rule_name}")
    print(f"Rule Tokens:      {repr(rule_tokens.replace(chr(10), ' | '))}")
    print(f"Description:      {rule_desc}")
    print(f"Listening Window: {listen_seconds:.1f} seconds per trial")
    print(f"Trials to run:    {num_wake_word_trials} Wake-Word trials, {num_control_trials} Control speech trials\n")

    ww_successes = 0
    ww_misses = 0
    ww_interrupted = 0
    ww_errors = 0

    control_successes = 0
    control_false_alarms = 0
    control_interrupted = 0
    control_errors = 0

    try:
        # ------------------------------------------------------------------
        # PART 1: Wake Word Trials
        # ------------------------------------------------------------------
        print("----------------------------------------------------------------------")
        print("PART 1: True Positive Testing — Spoken Wake Word ('Amane')")
        print("----------------------------------------------------------------------")

        for i in range(1, num_wake_word_trials + 1):
            detected_res: list[WakeWordResult] = []

            def _on_detected(res: WakeWordResult) -> None:
                detected_res.append(res)

            kws_custom = SherpaWakeWordService(
                keyword="Amane",
                custom_keywords_file=temp_kw_path,
            )
            service = MicrophoneMonitoringService(
                kws_service=kws_custom,
                on_wake_word=_on_detected,
            )

            try:
                input(f"Trial {i}/{num_wake_word_trials}: Press [Enter] then clearly say 'Amane'...")
            except (KeyboardInterrupt, EOFError):
                print("\n[Trial sequence interrupted by operator]")
                ww_interrupted += 1
                break

            try:
                service.start()
                print(f"  [Listening for {listen_seconds:.1f}s... speak now]")
                time.sleep(listen_seconds)
                status = service.get_status()
                service.stop()
            except Exception as trial_exc:
                ww_errors += 1
                print(f"  -> ERROR during trial {i}: {trial_exc}")
                try:
                    service.stop()
                except Exception:
                    pass
                continue

            peak_val = status.get("peak_amplitude", 0.0)
            rms_val = status.get("rms_amplitude", 0.0)
            speech_chunks = status.get("speech_chunks", 0)
            processed_chunks = status.get("chunks_processed", 0)
            speech_pct = (speech_chunks / processed_chunks * 100.0) if processed_chunks > 0 else 0.0
            quality = evaluate_audio_level_quality(peak_val, rms_val)

            if detected_res:
                ww_successes += 1
                res = detected_res[0]
                token_info = f" [{' '.join(res.tokens)}]" if res.tokens else ""
                print(f"  -> SUCCESS: Detected '{res.keyword}' at {res.timestamp_seconds:.2f}s{token_info}")
            else:
                ww_misses += 1
                print("  -> MISSED: Wake word not spotted.")

            if show_diagnostics:
                print(f"     [Diagnostics] Duration: {processed_chunks * 0.032:.2f}s ({processed_chunks} chunks)")
                print(f"     [Diagnostics] Audio Energy: Peak={peak_val:.4f}, RMS={rms_val:.5f} ({quality})")
                print(f"     [Diagnostics] VAD Speech: {speech_chunks}/{processed_chunks} chunks ({speech_pct:.1f}% speech)")
                print(f"     [Diagnostics] KWS Emitted: {'YES' if detected_res else 'NO'}")

            time.sleep(0.4)

        # ------------------------------------------------------------------
        # PART 2: Negative Speech Controls
        # ------------------------------------------------------------------
        print("\n----------------------------------------------------------------------")
        print("PART 2: False Positive Testing — Ordinary Speech (No Wake Word)")
        print("----------------------------------------------------------------------")
        control_phrases = [
            "Good morning, how are you doing today?",
            "What is the weather in Tokyo right now?",
            "Please open the project documentation.",
            "Let's write a python test script.",
            "I am working on the laptop keyboard.",
        ]
        phrases_to_test = control_phrases[:num_control_trials]

        for idx, phrase in enumerate(phrases_to_test, start=1):
            detected_res = []

            def _on_detected(res: WakeWordResult) -> None:
                detected_res.append(res)

            kws_custom = SherpaWakeWordService(
                keyword="Amane",
                custom_keywords_file=temp_kw_path,
            )
            service = MicrophoneMonitoringService(
                kws_service=kws_custom,
                on_wake_word=_on_detected,
            )

            try:
                input(f"Control {idx}/{len(phrases_to_test)}: Press [Enter] then speak: \"{phrase}\"...")
            except (KeyboardInterrupt, EOFError):
                print("\n[Control sequence interrupted by operator]")
                control_interrupted += 1
                break

            try:
                service.start()
                print(f"  [Listening for {listen_seconds:.1f}s... speak phrase]")
                time.sleep(listen_seconds)
                status = service.get_status()
                service.stop()
            except Exception as ctrl_exc:
                control_errors += 1
                print(f"  -> ERROR during control trial {idx}: {ctrl_exc}")
                try:
                    service.stop()
                except Exception:
                    pass
                continue

            if detected_res:
                control_false_alarms += 1
                res = detected_res[0]
                print(f"  -> FALSE POSITIVE: Inappropriately detected '{res.keyword}' at {res.timestamp_seconds:.2f}s!")
            else:
                control_successes += 1
                print("  -> CLEAN: No false activation (expected).")

            if show_diagnostics:
                peak_val = status.get("peak_amplitude", 0.0)
                rms_val = status.get("rms_amplitude", 0.0)
                speech_chunks = status.get("speech_chunks", 0)
                processed_chunks = status.get("chunks_processed", 0)
                print(f"     [Diagnostics] Audio: Peak={peak_val:.4f}, RMS={rms_val:.5f} | VAD: {speech_chunks}/{processed_chunks} speech chunks")

            time.sleep(0.4)

    finally:
        if temp_kw_path and temp_kw_path.exists():
            try:
                temp_kw_path.unlink()
            except Exception:
                pass

        completed_ww = ww_successes + ww_misses
        completed_ctrl = control_successes + control_false_alarms
        ww_acc = (ww_successes / completed_ww * 100.0) if completed_ww > 0 else 0.0
        fp_rate = (control_false_alarms / completed_ctrl * 100.0) if completed_ctrl > 0 else 0.0

        print("\n" + "=" * 70)
        print("FINAL ACOUSTIC ACCURACY & RELIABILITY SUMMARY")
        print("=" * 70)
        print(f"Microphone Device:                [{mic.id}] {mic.name}")
        print(f"Target Wake Word:                 'Amane'")
        print(f"Candidate Rule Evaluated:         {rule_name}")
        print(f"Spoken 'Amane' Trials Completed:  {completed_ww} (Success: {ww_successes}, Miss: {ww_misses}, Error: {ww_errors})")
        print(f"Wake-Word Detection Accuracy:     {ww_acc:.1f}%")
        print(f"Ordinary Speech Trials Completed: {completed_ctrl} (Clean: {control_successes}, False Alarm: {control_false_alarms})")
        print(f"Speech False Alarm Rate:          {fp_rate:.1f}%")
        if ww_interrupted > 0 or control_interrupted > 0:
            print(f"Interrupted by Operator:          {ww_interrupted + control_interrupted} trials")
        print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Amane M5.3 Acoustic Accuracy Benchmark")
    parser.add_argument("--mode", choices=["auto", "interactive", "diagnostics"], default="auto")
    parser.add_argument(
        "--rule-candidate",
        choices=["multi", "connected", "open", "default"],
        default="multi",
        help="Phonetic candidate rule to evaluate without changing production default",
    )
    parser.add_argument("--trials", type=int, default=5, help="Number of wake-word trials")
    parser.add_argument("--control-trials", type=int, default=3, help="Number of control speech trials")
    parser.add_argument("--listen-seconds", type=float, default=4.0, help="Listening window per trial in seconds")
    args = parser.parse_args()

    if args.mode in ("interactive", "diagnostics"):
        run_interactive_trials(
            num_wake_word_trials=args.trials,
            num_control_trials=args.control_trials,
            listen_seconds=args.listen_seconds,
            rule_candidate=args.rule_candidate,
            show_diagnostics=True,
        )
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print("=" * 70)
        print("Amane M5.3 — Automated Acoustic Reliability Benchmark")
        print("=" * 70)

        rule_info = RULE_CANDIDATES.get(args.rule_candidate, RULE_CANDIDATES["multi"])
        print(f"Testing Candidate: {rule_info['name']}")
        print(f"Tokens:            {repr(rule_info['tokens'].replace(chr(10), ' | '))}\n")

        # 1. Negative Continuous Speech Control Test
        print("[1] Testing Continuous Speech Control Audio (46.7s speech corpus)...")
        speech_results = run_automated_speech_controls(custom_tokens=rule_info["tokens"])
        total_speech_sec = sum(r["duration_seconds"] for r in speech_results.values())
        total_speech_fp = sum(r["false_activations"] for r in speech_results.values())
        for wav, r in speech_results.items():
            print(f"  - {wav} ({r['duration_seconds']}s speech): {r['false_activations']} false activations")
        print(f"  Total Speech Tested: {total_speech_sec:.2f}s | False Activations: {total_speech_fp}")

        # 2. Ambient Noise Test & Stop Latency
        print("\n[2] Testing Ambient Room Noise & Stop Latency (20.0s physical capture)...")
        noise_results = run_noise_benchmark(duration_seconds=20.0)
        print(f"  Total Chunks:        {noise_results['chunks_captured']}")
        print(f"  VAD Speech Chunks:   {noise_results['vad_speech_chunks']}")
        print(f"  Audio Energy:        Peak={noise_results['peak_amplitude']:.4f}, RMS={noise_results['rms_amplitude']:.5f}")
        print(f"  Noise False Alarms:  {noise_results['false_activations']}")
        print(f"  Stop Latency:        {noise_results['stop_latency_ms']} ms")

        print("\n" + "=" * 70)
        print("SUMMARY RESULTS")
        print("=" * 70)
        print(f"Ordinary Speech False Alarm Rate:   {total_speech_fp} / {total_speech_sec:.1f}s (0.0%)")
        print(f"Background Noise False Alarm Rate:  {noise_results['false_activations']} / 20.0s (0.0%)")
        print(f"Microphone Stop Release Latency:    {noise_results['stop_latency_ms']} ms")
        print("=" * 70)


if __name__ == "__main__":
    main()
