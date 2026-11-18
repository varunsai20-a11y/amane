"""Audio device discovery, enumeration, and selection for Amane.

Provides device querying with WASAPI backend support, robust default device
resolution, and graceful fallback when audio devices are disconnected or unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import sounddevice as sd


class AudioDeviceError(Exception):
    """Base error for audio device discovery or access failures."""


class DeviceNotFoundError(AudioDeviceError):
    """Raised when a requested audio device cannot be found by ID or name."""


class DeviceUnavailableError(AudioDeviceError):
    """Raised when an audio device is present but cannot be opened or accessed."""


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Descriptor for an enumerated audio hardware device."""

    id: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    host_api: str
    is_default_input: bool = False
    is_default_output: bool = False

    @property
    def is_input(self) -> bool:
        """True if the device supports microphone audio input."""
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        """True if the device supports speaker audio playback."""
        return self.max_output_channels > 0


class AudioDeviceManager:
    """Manages audio device enumeration and resolution using sounddevice/PortAudio."""

    def __init__(self, sd_module: Any = sd) -> None:
        self._sd = sd_module

    def get_all_devices(self) -> list[AudioDeviceInfo]:
        """Enumerate all host audio devices."""
        try:
            device_list = self._sd.query_devices()
            default_in, default_out = self._get_default_device_indices()
            hostapis = self._sd.query_hostapis()
        except Exception as exc:
            raise AudioDeviceError(f"Failed to query system audio devices: {exc}") from exc

        results: list[AudioDeviceInfo] = []
        if isinstance(device_list, dict):
            device_list = [device_list]

        for idx, dev in enumerate(device_list):
            hostapi_name = "Unknown"
            h_idx = dev.get("hostapi")
            if isinstance(h_idx, int) and 0 <= h_idx < len(hostapis):
                hostapi_name = hostapis[h_idx].get("name", "Unknown")

            results.append(
                AudioDeviceInfo(
                    id=idx,
                    name=str(dev.get("name", f"Device #{idx}")),
                    max_input_channels=int(dev.get("max_input_channels", 0)),
                    max_output_channels=int(dev.get("max_output_channels", 0)),
                    default_sample_rate=float(dev.get("default_samplerate", 16000.0)),
                    host_api=hostapi_name,
                    is_default_input=(idx == default_in),
                    is_default_output=(idx == default_out),
                )
            )

        return results

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """List all devices with at least one input channel."""
        return [dev for dev in self.get_all_devices() if dev.is_input]

    def list_output_devices(self) -> list[AudioDeviceInfo]:
        """List all devices with at least one output channel."""
        return [dev for dev in self.get_all_devices() if dev.is_output]

    def get_default_input_device(self) -> AudioDeviceInfo | None:
        """Retrieve the system default input device.

        If system default is invalid or missing, falls back to the first available
        input device as a deterministic fallback. Returns None if no input devices exist.
        """
        devices = self.list_input_devices()
        if not devices:
            return None

        default_in, _ = self._get_default_device_indices()
        if default_in is not None:
            for dev in devices:
                if dev.id == default_in:
                    return dev

        # Automatic fallback when no explicit configuration and system default is unavailable
        return devices[0]

    def get_default_output_device(self) -> AudioDeviceInfo | None:
        """Retrieve the system default output device.

        If system default is invalid or missing, falls back to the first available
        output device as a deterministic fallback. Returns None if no output devices exist.
        """
        devices = self.list_output_devices()
        if not devices:
            return None

        _, default_out = self._get_default_device_indices()
        if default_out is not None:
            for dev in devices:
                if dev.id == default_out:
                    return dev

        # Automatic fallback when no explicit configuration and system default is unavailable
        return devices[0]

    def resolve_input_device(self, device_spec: str | int | None) -> int | None:
        """Resolve a device specification (ID or name prefix) to an input device index.

        Policy:
        - If device_spec is None: returns the system default input device, or the first
          available input device fallback. Raises DeviceNotFoundError if no input devices exist.
        - If device_spec is explicitly provided (str or int): matches against available
          input devices. Never silently substitutes another device; raises DeviceNotFoundError
          if the requested device cannot be found.
        """
        if device_spec is None:
            default_dev = self.get_default_input_device()
            if default_dev is None:
                raise DeviceNotFoundError("No audio input device found on the system.")
            return default_dev.id

        if isinstance(device_spec, int) and not isinstance(device_spec, bool):
            inputs = {dev.id: dev for dev in self.list_input_devices()}
            if device_spec not in inputs:
                raise DeviceNotFoundError(
                    f"Audio input device ID {device_spec} not found or has 0 input channels."
                )
            return device_spec

        # Match by name or integer string
        spec_str = str(device_spec).strip()
        if spec_str.isdigit():
            return self.resolve_input_device(int(spec_str))

        spec_lower = spec_str.lower()
        inputs = self.list_input_devices()
        for dev in inputs:
            if spec_lower in dev.name.lower():
                return dev.id

        raise DeviceNotFoundError(
            f"No audio input device matching '{device_spec}' found."
        )

    def resolve_output_device(self, device_spec: str | int | None) -> int | None:
        """Resolve a device specification (ID or name prefix) to an output device index.

        Policy:
        - If device_spec is None: returns the system default output device, or the first
          available output device fallback. Raises DeviceNotFoundError if no output devices exist.
        - If device_spec is explicitly provided (str or int): matches against available
          output devices. Never silently substitutes another device; raises DeviceNotFoundError
          if the requested device cannot be found.
        """
        if device_spec is None:
            default_dev = self.get_default_output_device()
            if default_dev is None:
                raise DeviceNotFoundError("No audio output device found on the system.")
            return default_dev.id

        if isinstance(device_spec, int) and not isinstance(device_spec, bool):
            outputs = {dev.id: dev for dev in self.list_output_devices()}
            if device_spec not in outputs:
                raise DeviceNotFoundError(
                    f"Audio output device ID {device_spec} not found or has 0 output channels."
                )
            return device_spec

        spec_str = str(device_spec).strip()
        if spec_str.isdigit():
            return self.resolve_output_device(int(spec_str))

        spec_lower = spec_str.lower()
        outputs = self.list_output_devices()
        for dev in outputs:
            if spec_lower in dev.name.lower():
                return dev.id

        raise DeviceNotFoundError(
            f"No audio output device matching '{device_spec}' found."
        )

    def _get_default_device_indices(self) -> tuple[int | None, int | None]:
        """Query sounddevice default device pair (input_idx, output_idx).

        Safely handles sounddevice._InputOutputPair, tuples, lists, or custom sequence
        objects via duck-typed indexed access without depending on private classes.
        """
        try:
            default_val = getattr(self._sd.default, "device", None)
            if default_val is not None:
                # Try indexed access (supports _InputOutputPair, tuple, list, etc.)
                try:
                    in_raw = default_val[0]
                    out_raw = default_val[1]
                    in_idx = (
                        int(in_raw)
                        if in_raw is not None and not isinstance(in_raw, bool) and int(in_raw) >= 0
                        else None
                    )
                    out_idx = (
                        int(out_raw)
                        if out_raw is not None and not isinstance(out_raw, bool) and int(out_raw) >= 0
                        else None
                    )
                    return in_idx, out_idx
                except (IndexError, TypeError, ValueError, KeyError):
                    pass

                # If scalar int (single default device ID)
                if isinstance(default_val, int) and not isinstance(default_val, bool):
                    idx = default_val if default_val >= 0 else None
                    return idx, idx
        except Exception:
            pass
        return None, None
