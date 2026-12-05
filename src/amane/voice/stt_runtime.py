"""Speech-to-Text runtime integration using whisper.cpp for Amane.

Provides CPU-only execution of whisper.cpp via whisper-cli without shell=True,
bounded timeouts, safe temporary file paths, and structured JSON result parsing.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


class STTRuntimeError(Exception):
    """Base exception for whisper.cpp runtime errors."""


class RuntimeNotFoundError(STTRuntimeError):
    """Raised when the whisper-cli executable cannot be located."""


class RuntimeExecutionError(STTRuntimeError):
    """Raised when whisper-cli exits with a non-zero exit code or fatal error."""


class RuntimeTimeoutError(STTRuntimeError):
    """Raised when whisper-cli exceeds the configured execution timeout."""


class WhisperCppRuntime:
    """Manages execution of whisper.cpp's whisper-cli command-line binary."""

    def __init__(self, executable_path: Path | str | None = None) -> None:
        self._custom_executable_path = Path(executable_path) if executable_path else None

    def get_executable_path(self) -> Path:
        """Resolve the path to the whisper-cli executable.

        Search order:
        1. Explicit executable_path passed to constructor.
        2. Active Python environment Library/bin (Pixi conda on Windows).
        3. System PATH via shutil.which.
        4. Workspace .pixi/envs/default/Library/bin/whisper-cli.exe.

        Raises:
            RuntimeNotFoundError: If whisper-cli cannot be found.
        """
        if self._custom_executable_path is not None:
            if self._custom_executable_path.is_file():
                return self._custom_executable_path.resolve()
            raise RuntimeNotFoundError(
                f"Configured whisper-cli executable does not exist: {self._custom_executable_path}"
            )

        # 2. Check sys.prefix (Pixi active environment)
        prefix = Path(sys.prefix)
        candidates = [
            prefix / "Library" / "bin" / "whisper-cli.exe",
            prefix / "Library" / "bin" / "whisper-cli",
            prefix / "bin" / "whisper-cli.exe",
            prefix / "bin" / "whisper-cli",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

        # 3. Check PATH
        which_path = shutil.which("whisper-cli") or shutil.which("whisper-cli.exe")
        if which_path:
            return Path(which_path).resolve()

        # 4. Check workspace .pixi fallback
        workspace_fallback = (
            Path(__file__).parents[3]
            / ".pixi"
            / "envs"
            / "default"
            / "Library"
            / "bin"
            / "whisper-cli.exe"
        )
        if workspace_fallback.is_file():
            return workspace_fallback.resolve()

        raise RuntimeNotFoundError(
            "whisper-cli executable not found. Ensure whisper.cpp is installed in the Pixi environment."
        )

    def is_available(self) -> bool:
        """Return True if the whisper-cli executable is installed and accessible."""
        try:
            self.get_executable_path()
            return True
        except RuntimeNotFoundError:
            return False

    def get_version(self, timeout_seconds: float = 5.0) -> str | None:
        """Query whisper-cli for its version string."""
        try:
            exe = self.get_executable_path()
            res = subprocess.run(
                [str(exe), "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                shell=False,
                check=False,
            )
            out = (res.stdout or res.stderr).strip()
            return out if out else None
        except Exception:
            return None

    def transcribe(
        self,
        audio_path: Path | str | bytes,
        model_path: Path | str,
        language: str = "auto",
        prompt: str | None = None,
        cpu_threads: int = 6,
        threads: int | None = None,
        timeout_seconds: float = 45.0,
        output_stem: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute CPU-only transcription of a WAV file using whisper-cli.

        Args:
            audio_path: Path to a mono WAV file, or WAV bytes piped to stdin.
            model_path: Path to the ggml whisper model file.
            language: Spoken language code ('auto' for detection, 'en', 'ja', etc.).
            prompt: Optional initial prompt to bias decoding toward specific vocabulary/domain.
            cpu_threads: Number of CPU threads to allocate (legacy parameter name).
            threads: Number of CPU threads to allocate (takes precedence if provided).
            timeout_seconds: Maximum allowed execution time in seconds.
            output_stem: Optional output file stem for JSON results.

        Returns:
            Dictionary containing:
            - text: Consolidated transcription text.
            - language: Detected or configured language.
            - segments: List of segment objects with timestamps and text.
            - raw_stdout: Unprocessed stdout output.

        Raises:
            RuntimeNotFoundError: If whisper-cli is missing.
            RuntimeTimeoutError: If execution exceeds timeout_seconds.
            RuntimeExecutionError: If whisper-cli returns non-zero exit code.
        """
        exe = self.get_executable_path()
        raw_wav = audio_path if isinstance(audio_path, bytes) else None
        audio = None if raw_wav is not None else Path(audio_path).resolve()
        model = Path(model_path).resolve()

        if audio is not None and not audio.is_file():
            raise FileNotFoundError(f"Input audio file not found: {audio}")
        if not model.is_file():
            raise FileNotFoundError(f"Model file not found: {model}")

        if output_stem is None:
            if audio is None:
                raise ValueError("An output stem in a private directory is required for in-memory WAV input.")
            stem = audio.with_suffix("")
        else:
            stem = Path(output_stem)

        json_out = stem.with_suffix(".json")
        effective_threads = threads if threads is not None else cpu_threads
        thread_count = max(1, int(effective_threads))
        lang_arg = str(language).strip() or "auto"

        cmd = [
            str(exe),
            "-m",
            str(model),
            "-f",
            str(audio) if audio is not None else "-",
            "-t",
            str(thread_count),
            "-l",
            lang_arg,
            "--no-gpu",  # Strictly CPU-only inference
            "-oj",  # Output JSON file
            "-of",
            str(stem),  # Target output stem
            "-np",  # No progress text on stdout
        ]

        if prompt and str(prompt).strip():
            cmd.extend(["--prompt", str(prompt).strip()])

        try:
            stream_options = {"input": raw_wav} if raw_wav is not None else {
                "text": True, "encoding": "utf-8", "errors": "replace",
            }
            proc = subprocess.run(
                cmd, capture_output=True, timeout=timeout_seconds, shell=False, check=False, **stream_options
            )
            stdout = proc.stdout.decode("utf-8", errors="replace") if isinstance(proc.stdout, bytes) else proc.stdout
            stderr = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else proc.stderr
        except subprocess.TimeoutExpired as exc:
            self._cleanup_generated_files(stem)
            raise RuntimeTimeoutError(
                f"whisper-cli execution timed out after {timeout_seconds}s"
            ) from exc
        except Exception as exc:
            self._cleanup_generated_files(stem)
            raise STTRuntimeError(f"Failed to launch whisper-cli: {exc}") from exc

        if proc.returncode != 0:
            err_msg = (stderr or stdout or "").strip()
            self._cleanup_generated_files(stem)
            raise RuntimeExecutionError(
                f"whisper-cli failed with exit code {proc.returncode}: {err_msg}"
            )

        # Parse generated JSON output
        result_text = ""
        detected_language = lang_arg
        segments: list[dict[str, Any]] = []

        try:
            if json_out.is_file():
                with open(json_out, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Extract detected language
                res_meta = data.get("result", {})
                params_meta = data.get("params", {})
                detected_language = res_meta.get("language") or params_meta.get("language") or lang_arg

                # Extract segments and concatenated text
                raw_segments = data.get("transcription", [])
                text_parts: list[str] = []
                for seg in raw_segments:
                    seg_text = seg.get("text", "")
                    clean_seg_text = self._clean_transcript_text(seg_text)
                    if clean_seg_text:
                        text_parts.append(clean_seg_text)
                        segments.append(
                            {
                                "from": seg.get("timestamps", {}).get("from", ""),
                                "to": seg.get("timestamps", {}).get("to", ""),
                                "text": clean_seg_text,
                            }
                        )
                result_text = " ".join(text_parts).strip()
            else:
                # Fallback: parse plain text output from stdout
                result_text, segments, detected_language = self._parse_stdout_fallback(
                    stdout, lang_arg
                )
        finally:
            self._cleanup_generated_files(stem)

        return {
            "text": result_text,
            "language": detected_language,
            "segments": segments,
            "raw_stdout": stdout,
        }

    def _cleanup_generated_files(self, stem: Path) -> None:
        """Remove any output files generated by whisper-cli (e.g. .json, .txt)."""
        for ext in (".json", ".txt", ".vtt", ".srt", ".csv"):
            candidate = stem.with_suffix(ext)
            try:
                if candidate.is_file():
                    candidate.unlink(missing_ok=True)
            except Exception:
                pass

    @staticmethod
    def _clean_transcript_text(raw_text: str) -> str:
        """Strip Whisper artifact tags and excessive whitespace."""
        if not isinstance(raw_text, str):
            raw_text = str(raw_text) if raw_text is not None else ""
        text = re.sub(r"\[_TT_\d+\]", "", raw_text)
        text = re.sub(r"<\|.*?\|>", "", text)
        # Strip common whisper hallucination / non-speech tokens
        text = re.sub(
            r"\[(BLANK_AUDIO|music|applause|laughter|cheers|bell|cough|sigh)\]",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\((music|applause|laughter|cheers|bell|cough|sigh)\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

    @classmethod
    def _parse_stdout_fallback(
        cls, stdout_text: str, default_lang: str
    ) -> tuple[str, list[dict[str, Any]], str]:
        """Extract transcription lines and timestamps from stdout if JSON output is absent."""
        segments: list[dict[str, Any]] = []
        text_lines: list[str] = []
        lang = default_lang

        for line in stdout_text.splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            # Look for timestamp format: [00:00:00.000 --> 00:00:02.000] text
            match = re.match(
                r"\[(\d{2}:\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[\.,]\d{3})\]\s*(.*)",
                line_str,
            )
            if match:
                t_from, t_to, text = match.groups()
                clean_text = cls._clean_transcript_text(text)
                if clean_text:
                    segments.append({"from": t_from, "to": t_to, "text": clean_text})
                    text_lines.append(clean_text)
            elif not line_str.startswith(("whisper_", "system_info", "main:", "read_audio")):
                clean_text = cls._clean_transcript_text(line_str)
                if clean_text:
                    text_lines.append(clean_text)

        return " ".join(text_lines).strip(), segments, lang
