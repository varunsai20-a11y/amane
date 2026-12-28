"""Windows-native offline English Text-to-Speech Runtime for Amane (Checkpoint 2C).

Uses the local Windows Speech API (System.Speech.Synthesis) to synthesize
expressive female English speech (Microsoft Zira Desktop / Microsoft Hazel Desktop)
without requiring PyTorch, external cloud requests, or additional heavy dependencies.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Preferred female voices in order of priority
PREFERRED_FEMALE_VOICES = [
    "Microsoft Zira Desktop",
    "Microsoft Hazel Desktop",
    "Microsoft Zira",
    "Microsoft Hazel",
]


def preprocess_english_text_for_speech(text: str) -> str:
    """Clean text for natural English speech synthesis.
    
    Removes markdown artifacts, code blocks, URLs, and excessive symbols.
    """
    if not text:
        return ""

    # Replace code blocks with brief note
    cleaned = re.sub(r"```[\s\S]*?```", " [code block omitted] ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)

    # Markdown links: [Title](URL) -> Title
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)

    # Raw URLs: http://... -> link
    cleaned = re.sub(r"https?://\S+", "link", cleaned)

    # Markdown headers, bold, italics, bullets
    cleaned = re.sub(r"^[#\*\-\+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[\*_]{1,3}([^\*_]+)[\*_]{1,3}", r"\1", cleaned)

    # Remove XML / HTML tags
    cleaned = re.sub(r"<[^>]+>", "", cleaned)

    # Clean excessive punctuation and spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@dataclass
class EnglishSynthesisResult:
    """Structured result returned by the English speech synthesis runtime."""

    audio_data: np.ndarray
    sample_rate: int = 22050
    duration_seconds: float = 0.0
    voice_name: str = "Microsoft Zira Desktop"
    latency_seconds: float = 0.0
    success: bool = True
    error_message: str | None = None


class WindowsSpeechRuntime:
    """Synthesizes English speech via native Windows System.Speech.Synthesis."""

    def __init__(self, preferred_voice: str | None = None) -> None:
        self.preferred_voice = preferred_voice or PREFERRED_FEMALE_VOICES[0]
        self._installed_voices: list[dict[str, str]] | None = None
        self._active_voice: str | None = None

    def is_available(self) -> bool:
        """Check if Windows PowerShell and System.Speech are available."""
        if os.name != "nt":
            return False
        try:
            voices = self.get_installed_voices()
            return len(voices) > 0
        except Exception as exc:
            logger.warning("WindowsSpeechRuntime availability check failed: %s", exc)
            return False

    def get_installed_voices(self) -> list[dict[str, str]]:
        """List all installed SAPI voices on the host system.

        Queries Windows registry tokens directly as a fast zero-overhead path,
        falling back to PowerShell System.Speech inspection if needed.
        """
        if self._installed_voices is not None:
            return self._installed_voices

        # 1. Fast direct registry query (instant, no process spawn)
        if os.name == "nt":
            try:
                import winreg
                reg_voices: list[dict[str, str]] = []
                for subpath in (
                    r"SOFTWARE\Microsoft\Speech\Voices\Tokens",
                    r"SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens",
                ):
                    try:
                        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subpath) as key:
                            count = winreg.QueryInfoKey(key)[0]
                            for i in range(count):
                                token_name = winreg.EnumKey(key, i)
                                with winreg.OpenKey(key, token_name) as token_key:
                                    raw_name, _ = winreg.QueryValueEx(token_key, "")
                                    # Normalize "Microsoft Zira Desktop - English (United States)" -> "Microsoft Zira Desktop"
                                    clean_name = raw_name.split(" - ")[0].strip() if " - " in raw_name else raw_name.strip()
                                    gender = "Female" if "zira" in clean_name.lower() or "hazel" in clean_name.lower() else "Unknown"
                                    culture = "en-US" if "zira" in clean_name.lower() else "en-GB"
                                    try:
                                        with winreg.OpenKey(token_key, "Attributes") as attr_key:
                                            try:
                                                gender = str(winreg.QueryValueEx(attr_key, "Gender")[0])
                                            except OSError:
                                                pass
                                            try:
                                                culture = str(winreg.QueryValueEx(attr_key, "Language")[0])
                                            except OSError:
                                                pass
                                    except OSError:
                                        pass
                                    reg_voices.append({
                                        "name": clean_name,
                                        "full_name": raw_name,
                                        "gender": gender,
                                        "culture": culture,
                                        "enabled": "True",
                                    })
                    except OSError:
                        pass
                if reg_voices:
                    self._installed_voices = reg_voices
                    return reg_voices
            except Exception as exc:
                logger.debug("Direct registry voice enumeration failed, falling back to PowerShell: %s", exc)

        # 2. PowerShell System.Speech fallback query
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "foreach ($v in $synth.GetInstalledVoices()) { "
            "  $info = $v.VoiceInfo; "
            "  Write-Output ($info.Name + '|' + $info.Gender + '|' + $info.Culture.Name + '|' + $v.Enabled); "
            "}; "
            "$synth.Dispose();"
        )
        try:
            res = self._run_powershell_command(ps_script, timeout_sec=10.0)
            voices = []
            for line in res.stdout.strip().splitlines():
                parts = line.strip().split("|")
                if len(parts) >= 3:
                    voices.append({
                        "name": parts[0],
                        "gender": parts[1],
                        "culture": parts[2],
                        "enabled": parts[3] if len(parts) > 3 else "True",
                    })
            self._installed_voices = voices
            return voices
        except Exception as exc:
            logger.warning("Failed to enumerate installed SAPI voices: %s", exc)
            self._installed_voices = []
            return []

    def resolve_best_voice(self) -> str:
        """Resolve the best available female English voice."""
        if self._active_voice:
            return self._active_voice

        installed = self.get_installed_voices()
        installed_names = [v["name"] for v in installed]

        # 1. Check user preference
        if self.preferred_voice in installed_names:
            self._active_voice = self.preferred_voice
            return self._active_voice

        # 2. Check prioritized list of female voices
        for pref in PREFERRED_FEMALE_VOICES:
            for name in installed_names:
                if pref.lower() in name.lower():
                    self._active_voice = name
                    return self._active_voice

        # 3. Check any female English voice
        for v in installed:
            if v.get("gender", "").lower() == "female" and "en" in v.get("culture", "").lower():
                self._active_voice = v["name"]
                return self._active_voice

        # 4. Fallback to any installed voice or empty
        if installed_names:
            self._active_voice = installed_names[0]
            return self._active_voice

        self._active_voice = ""
        return self._active_voice

    def synthesize(self, text: str, voice_name: str | None = None, *, speed=1.0, volume=1.0) -> EnglishSynthesisResult:
        """Synthesize English text to in-memory float32 audio."""
        t0 = time.perf_counter()
        clean_text = preprocess_english_text_for_speech(text)
        if not clean_text:
            return EnglishSynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                sample_rate=22050,
                duration_seconds=0.0,
                voice_name=voice_name or self.resolve_best_voice(),
                latency_seconds=time.perf_counter() - t0,
                success=True,
            )

        target_voice = voice_name or self.resolve_best_voice()

        # Temporary files for safe UTF-8 passing and WAV extraction
        fd_txt, txt_path = tempfile.mkstemp(suffix=".txt", prefix="amane_tts_in_")
        os.close(fd_txt)

        fd_wav, wav_path = tempfile.mkstemp(suffix=".wav", prefix="amane_tts_out_")
        os.close(fd_wav)

        fd_ps, ps_path = tempfile.mkstemp(suffix=".ps1", prefix="amane_tts_script_")
        os.close(fd_ps)

        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(clean_text)

            ps_script = (
                "param([string]$txtFile, [string]$wavFile, [string]$voiceName, [int]$rate, [int]$volume)\n"
                "Add-Type -AssemblyName System.Speech\n"
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "if ($voiceName -and $voiceName.Trim() -ne '') {\n"
                "    try { $synth.SelectVoice($voiceName) } catch {}\n"
                "}\n"
                "$text = [System.IO.File]::ReadAllText($txtFile, [System.Text.Encoding]::UTF8)\n"
                "$synth.Rate = $rate\n"
                "$synth.Volume = $volume\n"
                "$synth.SetOutputToWaveFile($wavFile)\n"
                "$synth.Speak($text)\n"
                "$synth.Dispose()\n"
            )
            with open(ps_path, "w", encoding="utf-8") as f:
                f.write(ps_script)

            startupinfo = None
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = subprocess.SW_HIDE

            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    ps_path,
                    txt_path,
                    wav_path,
                    target_voice,
                    str(max(-10, min(10, round((speed - 1) * 10)))),
                    str(max(0, min(100, round(volume * 100)))),
                ],
                capture_output=True,
                text=True,
                timeout=20.0,
                startupinfo=startupinfo,
            )

            if proc.returncode != 0:
                logger.error("English TTS synthesis failed with code %d: %s", proc.returncode, proc.stderr)
                return EnglishSynthesisResult(
                    audio_data=np.zeros(0, dtype=np.float32),
                    sample_rate=22050,
                    duration_seconds=0.0,
                    voice_name=target_voice,
                    latency_seconds=time.perf_counter() - t0,
                    success=False,
                    error_message=f"PowerShell synthesis failed: {proc.stderr.strip() or 'Non-zero exit'}",
                )

            if not os.path.exists(wav_path) or os.path.getsize(wav_path) == 0:
                return EnglishSynthesisResult(
                    audio_data=np.zeros(0, dtype=np.float32),
                    sample_rate=22050,
                    duration_seconds=0.0,
                    voice_name=target_voice,
                    latency_seconds=time.perf_counter() - t0,
                    success=False,
                    error_message="Speech synthesis produced an empty audio file",
                )

            # Read back generated WAV file
            with wave.open(wav_path, "rb") as wf:
                sample_rate = wf.getframerate()
                sampwidth = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw_bytes = wf.readframes(n_frames)

            if sampwidth == 2:
                audio_data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                audio_data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                audio_data = np.frombuffer(raw_bytes, dtype=np.float32)

            duration = len(audio_data) / float(sample_rate) if sample_rate > 0 else 0.0
            latency = time.perf_counter() - t0

            return EnglishSynthesisResult(
                audio_data=audio_data,
                sample_rate=sample_rate,
                duration_seconds=duration,
                voice_name=target_voice,
                latency_seconds=latency,
                success=True,
            )

        except subprocess.TimeoutExpired:
            return EnglishSynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                sample_rate=22050,
                duration_seconds=0.0,
                voice_name=target_voice,
                latency_seconds=time.perf_counter() - t0,
                success=False,
                error_message="Speech synthesis timed out after 20 seconds",
            )
        except Exception as exc:
            logger.exception("Unexpected error during English speech synthesis: %s", exc)
            return EnglishSynthesisResult(
                audio_data=np.zeros(0, dtype=np.float32),
                sample_rate=22050,
                duration_seconds=0.0,
                voice_name=target_voice,
                latency_seconds=time.perf_counter() - t0,
                success=False,
                error_message=str(exc),
            )
        finally:
            for p in (txt_path, wav_path, ps_path):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass

    def _run_powershell_command(self, script: str, timeout_sec: float = 10.0) -> subprocess.CompletedProcess[str]:
        """Run short PowerShell one-liner command with hidden window."""
        startupinfo = None
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE

        return subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            startupinfo=startupinfo,
        )
