"""Continuous Microphone Monitoring Service for Amane.

Connects the M1 Audio Foundation (InputStream capture), M5.1 Silero VAD (speech/silence gate),
and M5.2 sherpa-onnx KWS / ReazonSpeech Japanese wake-word verification.
Runs strictly opt-in, CPU-only, bounded in memory, with thread-safe queueing
and zero raw-audio disk persistence.
"""

from __future__ import annotations

from collections import deque
from enum import Enum
import logging
import queue
import threading
import time
from typing import Any, Callable
import numpy as np
import sounddevice as sd

from amane.voice.audio_format import (
    DEFAULT_CHANNELS,
    DEFAULT_DTYPE,
    DEFAULT_SAMPLE_RATE,
    ensure_float32,
    ensure_mono,
    validate_channels,
    validate_sample_rate,
)
from amane.voice.device_manager import AudioDeviceError, AudioDeviceManager
from amane.voice.vad_service import SileroVADService, VADResult
from amane.voice.wake_word_service import SherpaWakeWordService, WakeWordResult

logger = logging.getLogger(__name__)

DEFAULT_MONITORING_SAMPLE_RATE = 16000
DEFAULT_MONITORING_CHUNK_SIZE = 512  # 32 ms at 16 kHz
DEFAULT_MONITORING_QUEUE_SIZE = 100  # Max ~3.2 seconds buffered in memory
DEFAULT_PRE_SPEECH_CHUNKS = 3  # ~96 ms pre-speech buffer
DEFAULT_HANGOVER_CHUNKS = 12  # ~384 ms trailing speech hangover


class MonitoringState(str, Enum):
    """Explicit lifecycle states for continuous microphone monitoring."""

    STOPPED = "STOPPED"
    STARTING = "STARTING"
    LISTENING = "LISTENING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


class MonitoringError(Exception):
    """Base exception for continuous microphone monitoring failures."""


class MonitoringAlreadyActiveError(MonitoringError):
    """Raised when start() is called while monitoring is already active or starting."""


class MonitoringDeviceError(MonitoringError):
    """Raised when input device cannot be resolved or is disconnected."""


class MicrophoneMonitoringService:
    """Manages continuous microphone audio capture, VAD gating, and wake-word spotting."""

    def __init__(
        self,
        vad_service: SileroVADService | None = None,
        kws_service: SherpaWakeWordService | None = None,
        device_manager: AudioDeviceManager | None = None,
        device: str | int | None = None,
        sample_rate: int = DEFAULT_MONITORING_SAMPLE_RATE,
        chunk_size: int = DEFAULT_MONITORING_CHUNK_SIZE,
        queue_size: int = DEFAULT_MONITORING_QUEUE_SIZE,
        enable_vad_gate: bool = True,
        pre_speech_chunks: int = DEFAULT_PRE_SPEECH_CHUNKS,
        hangover_chunks: int = DEFAULT_HANGOVER_CHUNKS,
        on_wake_word: Callable[[Any], None] | None = None,
        on_state_change: Callable[[MonitoringState], None] | None = None,
        sd_module: Any = sd,
        japanese_verifier: Any | None = None,
        wake_word_engine: str | None = None,
    ) -> None:
        """Initialize continuous monitoring service.

        Args:
            vad_service: SileroVADService instance for speech presence detection.
            kws_service: SherpaWakeWordService instance for sherpa wake-word spotting.
            device_manager: AudioDeviceManager for hardware device resolution.
            device: Optional specific device name or index. Defaults to system input.
            sample_rate: Audio sampling rate (expected 16000 Hz).
            chunk_size: Number of samples per chunk (expected 512 = 32 ms).
            queue_size: Maximum audio chunks retained in memory queue.
            enable_vad_gate: If True, uses VAD to gate KWS inference on silence.
            pre_speech_chunks: Chunks of pre-speech audio retained to preserve word onsets.
            hangover_chunks: Chunks of post-speech audio retained to preserve word endings.
            on_wake_word: Optional callback invoked on successful wake-word detection.
            on_state_change: Optional callback invoked on lifecycle state changes.
            sd_module: sounddevice module reference (injected for testing).
            japanese_verifier: Optional JapaneseWakeWordVerifier instance for Option B engine.
            wake_word_engine: "sherpa" or "reazonspeech". Defaults to "reazonspeech" if
                japanese_verifier is provided, else "sherpa".
        """
        validate_sample_rate(sample_rate)
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.queue_size = queue_size
        self.device = device
        self.enable_vad_gate = enable_vad_gate
        self.pre_speech_chunks = max(0, int(pre_speech_chunks))
        self.hangover_chunks = max(0, int(hangover_chunks))
        self.on_wake_word = on_wake_word
        self.on_state_change = on_state_change
        self._sd = sd_module
        self.japanese_verifier = japanese_verifier
        self.wake_word_engine = (
            wake_word_engine
            if wake_word_engine is not None
            else ("reazonspeech" if japanese_verifier is not None else "sherpa")
        )

        self._device_manager = device_manager or AudioDeviceManager(sd_module=self._sd)
        self.vad_service = vad_service or SileroVADService()
        self.kws_service = kws_service or SherpaWakeWordService(vad_service=self.vad_service)

        # State and synchronization
        self._state = MonitoringState.STOPPED
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._stream: Any | None = None
        self._worker_thread: threading.Thread | None = None
        self._handling_wake_word = False

        # Bounded in-memory queues (no raw audio persistence)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self.queue_size)
        self._pre_speech_buffer: deque[np.ndarray] = deque(maxlen=self.pre_speech_chunks)

        # Operational metrics
        self._total_chunks_captured = 0
        self._total_chunks_processed = 0
        self._speech_chunks_count = 0
        self._wake_word_count = 0
        self._dropped_chunks = 0
        self._peak_queue_size = 0
        self._hangover_remaining = 0
        self._last_error_message: str | None = None
        self._latencies_ms: deque[float] = deque(maxlen=100)
        self._peak_amplitude: float = 0.0
        self._sum_squares: float = 0.0
        self._total_audio_samples: int = 0

    @property
    def state(self) -> MonitoringState:
        """Current monitoring lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_listening(self) -> bool:
        """True if the microphone stream and background processing are actively running."""
        with self._lock:
            return self._state == MonitoringState.LISTENING

    @property
    def is_paused(self) -> bool:
        """True if continuous monitoring is temporarily paused (stream released)."""
        with self._lock:
            return self._state == MonitoringState.PAUSED

    def _set_state(self, new_state: MonitoringState) -> None:
        """Transition lifecycle state and notify listener if configured."""
        with self._lock:
            old_state = self._state
            self._state = new_state

        if old_state != new_state and self.on_state_change:
            try:
                self.on_state_change(new_state)
            except Exception as exc:
                logger.error("Error in on_state_change callback: %s", exc)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Audio stream callback running on PortAudio worker thread.

        Non-blocking: copies the chunk and enqueues without locks or I/O.
        """
        if status:
            pass  # Non-fatal callback status flags

        # Ensure 1D float32
        if indata.ndim > 1:
            chunk = indata[:, 0].copy()
        else:
            chunk = indata.copy()

        self._total_chunks_captured += 1
        try:
            self._queue.put_nowait(chunk)
            q_len = self._queue.qsize()
            if q_len > self._peak_queue_size:
                self._peak_queue_size = q_len
        except queue.Full:
            self._dropped_chunks += 1

    def start(self) -> None:
        """Explicitly start continuous microphone monitoring.

        Initializes VAD and KWS/verifier models, opens the PortAudio input stream,
        and launches the background processing worker thread.

        Raises:
            MonitoringAlreadyActiveError: If monitoring is already starting or active.
            MonitoringDeviceError: If input audio hardware cannot be resolved or accessed.
            MonitoringError: If model initialization or stream creation fails.
        """
        with self._lock:
            if self._state in (MonitoringState.LISTENING, MonitoringState.STARTING):
                raise MonitoringAlreadyActiveError(
                    f"Microphone monitoring is already in {self._state.value} state."
                )

            self._set_state(MonitoringState.STARTING)
            self._last_error_message = None
            self._stop_event.clear()

            # 1. Initialize models if not ready
            try:
                if hasattr(self.vad_service, "initialize") and not getattr(self.vad_service, "is_initialized", True):
                    self.vad_service.initialize()
                if self.wake_word_engine == "sherpa":
                    if hasattr(self.kws_service, "initialize") and not getattr(self.kws_service, "is_initialized", True):
                        self.kws_service.initialize()
                elif self.wake_word_engine == "reazonspeech":
                    if self.japanese_verifier is not None and hasattr(self.japanese_verifier, "initialize") and not getattr(self.japanese_verifier, "is_initialized", True):
                        self.japanese_verifier.initialize()
            except Exception as exc:
                self._set_state(MonitoringState.ERROR)
                self._last_error_message = f"Model initialization failed: {exc}"
                raise MonitoringError(self._last_error_message) from exc

            # 2. Resolve input device
            try:
                device_idx = self._device_manager.resolve_input_device(self.device)
            except AudioDeviceError as exc:
                self._set_state(MonitoringState.ERROR)
                self._last_error_message = f"Failed to resolve input device: {exc}"
                raise MonitoringDeviceError(self._last_error_message) from exc

            # 3. Clear buffers and counters
            self._clear_queue()
            self._pre_speech_buffer.clear()
            self._total_chunks_captured = 0
            self._total_chunks_processed = 0
            self._speech_chunks_count = 0
            self._wake_word_count = 0
            self._dropped_chunks = 0
            self._peak_queue_size = 0
            self._hangover_remaining = 0
            self._latencies_ms.clear()
            self._peak_amplitude = 0.0
            self._sum_squares = 0.0
            self._total_audio_samples = 0
            self._handling_wake_word = False

            # 4. Start worker processing thread
            self._worker_thread = threading.Thread(
                target=self._processing_loop,
                name="AmaneMicMonitoringWorker",
                daemon=True,
            )
            self._worker_thread.start()

            # 5. Open and start audio stream
            try:
                self._stream = self._sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=DEFAULT_CHANNELS,
                    dtype=DEFAULT_DTYPE,
                    blocksize=self.chunk_size,
                    device=device_idx,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self._set_state(MonitoringState.LISTENING)
                logger.info(
                    "MicrophoneMonitoringService: started listening (device=%s, chunk=%d, engine=%s)",
                    device_idx,
                    self.chunk_size,
                    self.wake_word_engine,
                )
            except Exception as exc:
                self._set_state(MonitoringState.ERROR)
                self._last_error_message = f"Failed to open microphone stream: {exc}"
                self._cleanup_resources_locked()
                raise MonitoringDeviceError(self._last_error_message) from exc

    def pause_listening(self) -> None:
        """Temporarily pause microphone capture and release the PortAudio input stream.

        Leaves the background worker thread alive, but stops PortAudio input to prevent
        hardware contention during conversation turns or speech output.
        """
        with self._lock:
            if self._state != MonitoringState.LISTENING:
                logger.debug(
                    "MicrophoneMonitoringService: pause_listening called while in state %s (ignored)",
                    self._state.value,
                )
                return

            # Stop and close the audio stream to release hardware
            if self._stream is not None:
                try:
                    self._stream.stop()
                except Exception:
                    pass
                try:
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None

            # Clear in-memory audio buffers
            self._clear_queue()
            self._pre_speech_buffer.clear()

            # Reset VAD, KWS, and Japanese verifier states
            try:
                if hasattr(self.vad_service, "reset_state"):
                    self.vad_service.reset_state()
                if hasattr(self.kws_service, "reset"):
                    self.kws_service.reset()
                if self.japanese_verifier is not None and hasattr(self.japanese_verifier, "reset"):
                    self.japanese_verifier.reset()
            except Exception:
                pass

            self._set_state(MonitoringState.PAUSED)
            logger.info("MicrophoneMonitoringService: paused listening, stream released.")

    def resume_listening(self) -> None:
        """Resume continuous microphone capture after a pause.

        Re-opens the PortAudio input stream and transitions back to LISTENING.
        """
        with self._lock:
            if self._state != MonitoringState.PAUSED:
                logger.debug(
                    "MicrophoneMonitoringService: resume_listening called while in state %s (ignored)",
                    self._state.value,
                )
                return

            self._set_state(MonitoringState.STARTING)

            try:
                device_idx = self._device_manager.resolve_input_device(self.device)
            except AudioDeviceError as exc:
                self._set_state(MonitoringState.ERROR)
                self._last_error_message = f"Failed to resolve input device on resume: {exc}"
                raise MonitoringDeviceError(self._last_error_message) from exc

            try:
                self._stream = self._sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=DEFAULT_CHANNELS,
                    dtype=DEFAULT_DTYPE,
                    blocksize=self.chunk_size,
                    device=device_idx,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self._set_state(MonitoringState.LISTENING)
                logger.info("MicrophoneMonitoringService: resumed listening.")
            except Exception as exc:
                self._set_state(MonitoringState.ERROR)
                self._last_error_message = f"Failed to re-open microphone stream on resume: {exc}"
                self._cleanup_resources_locked()
                raise MonitoringDeviceError(self._last_error_message) from exc

    def stop(self) -> None:
        """Immediately stop continuous microphone monitoring and release hardware."""
        with self._lock:
            if self._state == MonitoringState.STOPPED:
                return

            self._set_state(MonitoringState.STOPPING)
            self._cleanup_resources_locked()
            self._set_state(MonitoringState.STOPPED)
            logger.info("MicrophoneMonitoringService: stopped and microphone released.")

    def cancel(self) -> None:
        """Alias for stop() for emergency cancellation."""
        self.stop()

    def _cleanup_resources_locked(self) -> None:
        """Internal teardown releasing stream, thread, and buffers under lock."""
        # Stop and close audio stream first to halt new chunk ingestion
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        # Signal worker thread that stream stopped; worker drains remaining queue
        self._stop_event.set()

        # Wait for worker thread to exit
        if self._worker_thread is not None:
            if self._worker_thread.is_alive() and self._worker_thread != threading.current_thread():
                self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        # Clear in-memory buffers
        self._clear_queue()
        self._pre_speech_buffer.clear()

        # Reset VAD, KWS, and Japanese verifier states
        try:
            if hasattr(self.vad_service, "reset_state"):
                self.vad_service.reset_state()
            if hasattr(self.kws_service, "reset"):
                self.kws_service.reset()
            if self.japanese_verifier is not None and hasattr(self.japanese_verifier, "reset"):
                self.japanese_verifier.reset()
        except Exception:
            pass

    def _clear_queue(self) -> None:
        """Drain and discard any pending audio chunks in queue."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except (queue.Empty, ValueError):
                break

    def _processing_loop(self) -> None:
        """Dedicated background audio processing loop on worker thread."""
        logger.debug("MicrophoneMonitoringService: worker thread started.")
        while not (self._stop_event.is_set() and self._queue.empty()):
            try:
                chunk = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            t0 = time.perf_counter()
            try:
                self._process_single_chunk(chunk)
                t1 = time.perf_counter()
                self._latencies_ms.append((t1 - t0) * 1000)
            except Exception as exc:
                logger.error("Error processing audio chunk in monitoring loop: %s", exc)
                with self._lock:
                    self._last_error_message = str(exc)
            finally:
                self._queue.task_done()

        logger.debug("MicrophoneMonitoringService: worker thread exited.")

    def _process_single_chunk(self, chunk: np.ndarray) -> None:
        """Process a single 512-sample chunk through VAD and KWS / Japanese Verifier."""
        self._total_chunks_processed += 1

        # Track audio energy metrics in memory (zero persistence)
        if chunk.size > 0:
            pk = float(np.max(np.abs(chunk)))
            if pk > self._peak_amplitude:
                self._peak_amplitude = pk
            self._sum_squares += float(np.sum(chunk.astype(np.float64) ** 2))
            self._total_audio_samples += chunk.size

        # Path A: ReazonSpeech Japanese wake-word verification engine
        if self.wake_word_engine == "reazonspeech" and self.japanese_verifier is not None:
            try:
                jp_res = self.japanese_verifier.accept_chunk(chunk)
                if jp_res is not None and jp_res.detected:
                    if self._handling_wake_word:
                        logger.debug("Duplicate Japanese wake-word activation suppressed.")
                        return
                    self._handling_wake_word = True
                    self._wake_word_count += 1
                    logger.info(
                        "Japanese wake word detected: '%s' (raw='%s', latency=%.1fms)",
                        jp_res.keyword,
                        jp_res.raw_text,
                        jp_res.latency_ms,
                    )
                    if self.on_wake_word:
                        try:
                            self.on_wake_word(jp_res)
                        except Exception as cb_exc:
                            logger.error("Error in on_wake_word callback: %s", cb_exc)
                        finally:
                            self._handling_wake_word = False
                    else:
                        self._handling_wake_word = False
            except Exception as exc:
                logger.error("Error in Japanese wake-word verification: %s", exc)
                with self._lock:
                    self._last_error_message = str(exc)
            return

        # Path B: Default Sherpa-ONNX KWS + Silero VAD gating
        vad_speech = True
        if self.enable_vad_gate and self.vad_service is not None:
            try:
                vad_res = self.vad_service.process_chunk(chunk, sample_rate=self.sample_rate)
                vad_speech = vad_res.is_speech
            except Exception as exc:
                logger.warning("VAD evaluation error: %s", exc)
                vad_speech = True  # Fail-open to avoid losing wake words

        # State tracking & Hangover Window
        should_feed_kws = False
        if vad_speech:
            self._speech_chunks_count += 1
            self._hangover_remaining = self.hangover_chunks
            should_feed_kws = True
        elif self._hangover_remaining > 0:
            self._hangover_remaining -= 1
            should_feed_kws = True
        else:
            # Silence: retain chunk in pre-speech buffer
            self._pre_speech_buffer.append(chunk)

        # Feed to KWS
        if should_feed_kws and self.kws_service is not None:
            # If entering speech from silence, flush pre-speech buffer first
            while self._pre_speech_buffer:
                pre_chunk = self._pre_speech_buffer.popleft()
                self.kws_service.accept_audio(pre_chunk, sample_rate=self.sample_rate)

            # Accept current chunk
            kws_res = self.kws_service.accept_audio(chunk, sample_rate=self.sample_rate)
            if kws_res.detected:
                if self._handling_wake_word:
                    logger.debug("Duplicate Sherpa wake-word activation suppressed.")
                    return
                self._handling_wake_word = True
                self._wake_word_count += 1
                logger.info(
                    "Wake word detected: '%s' at %.3fs",
                    kws_res.keyword,
                    kws_res.timestamp_seconds,
                )
                if self.on_wake_word:
                    try:
                        self.on_wake_word(kws_res)
                    except Exception as cb_exc:
                        logger.error("Error in on_wake_word callback: %s", cb_exc)
                    finally:
                        self._handling_wake_word = False
                else:
                    self._handling_wake_word = False

    def get_status(self) -> dict[str, Any]:
        """Return diagnostic status and operational metrics."""
        with self._lock:
            state = self._state
            current_q = self._queue.qsize()
            peak_q = self._peak_queue_size
            captured = self._total_chunks_captured
            processed = self._total_chunks_processed
            speech_chunks = self._speech_chunks_count
            wake_words = self._wake_word_count
            dropped = self._dropped_chunks
            last_err = self._last_error_message
            avg_lat = (
                round(sum(self._latencies_ms) / len(self._latencies_ms), 3)
                if self._latencies_ms
                else 0.0
            )
            peak_amp = round(self._peak_amplitude, 6)
            rms_amp = (
                round(float(np.sqrt(self._sum_squares / self._total_audio_samples)), 6)
                if self._total_audio_samples > 0
                else 0.0
            )

        return {
            "state": state.value,
            "is_listening": state == MonitoringState.LISTENING,
            "is_paused": state == MonitoringState.PAUSED,
            "engine": self.wake_word_engine,
            "device": self.device or "Default",
            "sample_rate": self.sample_rate,
            "chunk_size": self.chunk_size,
            "vad_enabled": self.enable_vad_gate,
            "queue_current": current_q,
            "queue_peak": peak_q,
            "queue_max": self.queue_size,
            "chunks_captured": captured,
            "chunks_processed": processed,
            "speech_chunks": speech_chunks,
            "wake_word_detections": wake_words,
            "dropped_chunks": dropped,
            "avg_chunk_latency_ms": avg_lat,
            "peak_amplitude": peak_amp,
            "rms_amplitude": rms_amp,
            "last_error": last_err,
        }
