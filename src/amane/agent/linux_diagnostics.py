"""Bounded, on-demand Linux sensor and graphics readings."""

import csv
from itertools import islice
from pathlib import Path
import subprocess
from typing import Any


HARDWARE_DIAGNOSTIC_PHRASES = (
    "hardware diagnostics", "laptop diagnostics", "cpu temperature", "gpu temperature",
    "gpu usage", "gpu utilization", "vram usage", "swap usage",
)


def collect_linux_hardware_diagnostics() -> dict[str, Any]:
    import psutil

    readings: dict[str, Any] = {}
    swap = psutil.swap_memory()
    readings["swap"] = f"{swap.used / 1024**3:.2f} GiB used / {swap.total / 1024**3:.2f} GiB total"

    try:
        sensors = psutil.sensors_temperatures()
    except OSError:
        sensors = {}
    temperatures = (
        f"{driver}/{entry.label or index}: {entry.current:.1f} °C"
        for driver, entries in sensors.items()
        for index, entry in enumerate(entries, 1)
        if entry.current is not None
    )
    readings["temperatures"] = ", ".join(islice(temperatures, 16)) or "No readable temperature sensors"

    nvidia_smi = Path("/usr/bin/nvidia-smi")
    gpus = []
    if nvidia_smi.is_file():
        try:
            response = subprocess.run(
                [str(nvidia_smi), "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, errors="replace", timeout=2, check=True,
            )
            for row in islice(csv.reader(response.stdout.splitlines(), skipinitialspace=True), 8):
                if len(row) == 5:
                    name, usage, used, total, temperature = row
                    temp = f"{temperature} °C" if temperature.replace(".", "", 1).isdecimal() else temperature
                    gpus.append(f"{name}: {usage} GPU, {used} / {total} VRAM, {temp}")
        except (OSError, subprocess.SubprocessError):
            pass
    readings["nvidia_graphics"] = "; ".join(gpus) or "NVIDIA telemetry unavailable"
    return readings
