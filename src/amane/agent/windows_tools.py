"""Windows Environment and System Tools for Amane Agent (Milestones 6.2 & Checkpoints 2B.4–2B.7).

Provides controlled, safe Windows capabilities:
- Application discovery (Start Menu / Registry / Common App paths)
- Process awareness (Listing running tasks safely via win32 APIs)
- File search and directory inspection
- Windows environment and path inspection
- Controlled application launching (Category B: Reversible local action)
- Clipboard inspection and placement (Category A/B)
- Safe file deletion (Category C: Strictly consequential, requires confirmation)
- Host system clock, date, day of week, and timezone
- Battery, charging state, and AC power status
- Drive storage capacity and free disk space
- Default audio playback device, microphone, and subsystem status
- Host network connectivity, adapter inspection, DNS, and local IP status
- Live weather retrieval
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import string
import subprocess
import sys
import time
from typing import Any

import httpx

from amane.agent.permissions import ToolCategory
from amane.agent.tools import BaseTool, FileTool, ToolError, ToolValidationError


def sanitize_app_filter(filter_q: str | None) -> str | None:
    """Sanitize filter_query for app_discovery tool.

    Ensures generic discovery wording, directory names, and source terms
    ('start menu', 'installed applications', etc.) are not treated as application names.
    Preserves legitimate application names (e.g. 'Chrome', 'Visual Studio Code', 'Code').
    """
    if not filter_q:
        return None

    q = str(filter_q).strip(" \t\n\r.'\",;?!")
    if not q:
        return None

    # Exact matches for generic discovery / source terminology (case-insensitive)
    generic_exact = {
        "start menu",
        "start menu applications",
        "start menu apps",
        "start menu shortcuts",
        "start menu programs",
        "installed applications",
        "installed application",
        "installed apps",
        "installed app",
        "installed software",
        "installed programs",
        "installed program",
        "installed",
        "applications",
        "application",
        "apps",
        "app",
        "software",
        "programs",
        "program",
        "shortcuts",
        "shortcut",
        "windows applications",
        "windows application",
        "windows apps",
        "windows app",
        "windows software",
        "windows shortcuts",
        "windows",
        "computer",
        "my computer",
        "pc",
        "my pc",
        "on my computer",
        "on my pc",
        "all",
        "all applications",
        "all apps",
        "all programs",
        "all software",
        "all shortcuts",
        "list",
        "list applications",
        "show applications",
        "find applications",
    }
    if q.lower() in generic_exact:
        return None

    # Strip conversational / query boilerplate:
    # "find Chrome" -> "Chrome"
    # "applications containing Code" -> "Code"
    cleaned = re.sub(
        r"^(?:find|search|show|list|get)\s+(?:me\s+)?(?:the\s+)?",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip()

    # Strip prefixes like "applications containing", "apps named", "shortcuts called"
    cleaned = re.sub(
        r"^(?:applications?|apps?|programs?|software|shortcuts?)\s+(?:containing|named|called|with|matching)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    # Strip trailing source location phrases: "in the start menu", "on my computer", "on windows"
    cleaned = re.sub(
        r"\s+(?:in|on|from)\s+(?:the\s+)?(?:start\s+menu|my\s+(?:windows\s+)?computer|windows(?:\s+computer)?|pc)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    if not cleaned or cleaned.lower() in generic_exact:
        return None

    return cleaned


class ProcessListTool(BaseTool):
    """Inspect active Windows processes."""

    name = "process_list"
    description = "Lists active host processes with process IDs, names, and memory status."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "name_filter": {"type": "string", "description": "Optional substring filter for process name."},
            "max_count": {"type": "integer", "description": "Maximum number of processes to return (default: 50)."},
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        name_filter = arguments.get("name_filter", "").lower()
        max_count = arguments.get("max_count", 50)
        processes: list[dict[str, Any]] = []

        if sys.platform == "linux":
            import psutil

            for process in psutil.process_iter(["pid", "name", "memory_info"]):
                info = process.info
                name = info["name"] or ""
                if name_filter not in name.lower():
                    continue
                memory = info["memory_info"]
                processes.append({"pid": info["pid"], "name": name,
                                  "memory": f"{memory.rss // 1024:,} K" if memory else "Unavailable"})
                if len(processes) >= max_count:
                    break
            return processes
        if sys.platform != "win32":
            raise ToolError("Process inspection is unavailable on this platform.")

        try:
            # Query tasklist using Windows tasklist.exe without spawning interactive shell
            output = subprocess.check_output(
                ["tasklist", "/FO", "CSV", "/NH"],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            for line in output.strip().splitlines():
                parts = [p.strip(' "') for p in line.split('","')]
                if len(parts) >= 5:
                    p_name, p_pid, _, _, p_mem = parts[0], parts[1], parts[2], parts[3], parts[4]
                    if not name_filter or name_filter in p_name.lower():
                        processes.append({
                            "name": p_name,
                            "pid": int(p_pid) if p_pid.isdigit() else 0,
                            "memory": p_mem,
                        })
                        if len(processes) >= max_count:
                            break
        except Exception as exc:
            raise ToolError(f"Failed to list processes: {exc}") from exc

        return processes


class AppDiscoveryTool(BaseTool):
    """Discover installed applications on Windows."""

    name = "app_discovery"
    description = "Discovers applications installed on the host desktop."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "filter_query": {
                "type": "string",
                "description": (
                    "Optional application-name search term. Use only when the user explicitly requests "
                    "applications matching a specific application name, product name, or keyword. "
                    "Do not use directory names, Start Menu, Windows, installed applications, or general discovery wording as filters."
                ),
            },
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        raw_filter = arguments.get("filter_query")
        sanitized_filter = sanitize_app_filter(raw_filter)
        filter_q = sanitized_filter.lower() if sanitized_filter else ""
        if sanitized_filter:
            arguments["filter_query"] = sanitized_filter
        elif "filter_query" in arguments:
            arguments["filter_query"] = None

        if sys.platform == "linux":
            from amane.agent.linux_apps import desktop_entries

            return desktop_entries(filter_q)

        apps: list[dict[str, Any]] = []

        search_dirs = [
            Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", r"C:\Users\Default\AppData\Roaming")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]

        seen_names: set[str] = set()
        for s_dir in search_dirs:
            if not s_dir.exists():
                continue
            for item in s_dir.rglob("*.lnk"):
                name = item.stem
                if name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                if not filter_q or filter_q in name.lower():
                    apps.append({"name": name, "shortcut_path": str(item)})
                if len(apps) >= 100:
                    break

        return apps


class FileSearchTool(FileTool):
    """Search files by pattern within a directory."""

    name = "file_search"
    description = "Searches for files matching a glob pattern within an allowed directory."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern to search (e.g. '*.py', '*.txt')."},
            "directory": {"type": "string", "description": "Root directory to search (defaults to current dir)."},
            "max_results": {"type": "integer", "description": "Maximum results to return (default: 20)."},
        },
        "required": ["pattern"],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        return self.file_access.listing(
            arguments.get("directory", "."), arguments["pattern"], arguments.get("max_results", 20)
        )


class LaunchApplicationTool(BaseTool):
    """Launch an approved local Windows application (Category B: Reversible Local)."""

    name = "launch_application"
    description = "Launches an approved local desktop application (e.g., notepad, calc) without an interactive shell."
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "app_name": {"type": "string", "description": "Name or executable of approved application (e.g. 'notepad', 'calc')."},
            "arguments": {"type": "string", "description": "Optional command-line arguments to pass to the app."},
        },
        "required": ["app_name"],
    }

    APPROVED_APPS = {"notepad", "notepad.exe", "calc", "calc.exe", "mspaint", "mspaint.exe", "explorer", "explorer.exe"}

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        app_name = arguments["app_name"].strip().lower()
        if sys.platform == "linux":
            from amane.agent.linux_apps import APP_COMMANDS

            candidates = APP_COMMANDS.get(app_name)
            if not candidates or arguments.get("arguments"):
                raise ToolValidationError("Use an approved app name without command-line arguments.")
            # On Cinnamon prefer its native tools; on KDE use KDE's equivalents.
            desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
            if "kde" not in desktop and len(candidates) > 1:
                candidates = tuple(reversed(candidates))
            for app in candidates:
                executable = shutil.which(app, path="/usr/bin:/bin")
                if executable:
                    proc = subprocess.Popen([executable], start_new_session=True, close_fds=True)
                    return {"status": "SUCCESS", "app": app, "pid": proc.pid}
            raise ToolError(f"No approved application is available for '{app_name}'.")

        if app_name not in self.APPROVED_APPS:
            raise ToolValidationError(
                f"Application '{app_name}' is not in the approved application whitelist: {sorted(self.APPROVED_APPS)}"
            )

        cmd = [app_name]
        extra_args = arguments.get("arguments")
        if extra_args:
            cmd.append(str(extra_args))

        try:
            proc = subprocess.Popen(
                cmd,
                creationflags=subprocess.DETACHED_PROCESS if sys.platform == "win32" else 0,
                close_fds=True,
            )
            return {"status": "SUCCESS", "app": app_name, "pid": proc.pid}
        except Exception as exc:
            raise ToolError(f"Failed to launch application '{app_name}': {exc}") from exc


class DeleteFileTool(FileTool):
    """Safely delete a file (Category C: Strictly Consequential)."""

    name = "delete_file"
    description = "Deletes a specified file from the filesystem. Strictly requires interactive user authorization."
    category = ToolCategory.CATEGORY_C_CONSEQUENTIAL
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path of file to delete."},
        },
        "required": ["file_path"],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.file_access.delete(arguments["file_path"])


class GetSystemTimeTool(BaseTool):
    """Retrieve current Windows host system time, date, day of week, and timezone."""

    name = "get_system_time"
    description = "Retrieves current host date, time, day of the week, timezone, and UTC offset from the system clock."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        now_local = datetime.now().astimezone()
        now_utc = datetime.now(timezone.utc)
        tz_name = now_local.tzname() or (time.tzname[time.daylight] if hasattr(time, "tzname") else "Local")
        offset = now_local.utcoffset()
        offset_seconds = offset.total_seconds() if offset else 0
        offset_hours = int(offset_seconds // 3600)
        offset_mins = int((abs(offset_seconds) % 3600) // 60)
        sign = "+" if offset_seconds >= 0 else "-"
        formatted_offset = f"{sign}{abs(offset_hours):02d}:{offset_mins:02d}"

        return {
            "local_iso": now_local.isoformat(),
            "utc_iso": now_utc.isoformat(),
            "local_date": now_local.strftime("%Y-%m-%d"),
            "formatted_date": now_local.strftime("%A, %B %d, %Y"),
            "local_time": now_local.strftime("%H:%M:%S"),
            "formatted_time": now_local.strftime("%I:%M:%S %p"),
            "day_of_week": now_local.strftime("%A"),
            "timezone_name": tz_name,
            "utc_offset": formatted_offset,
        }


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


class GetBatteryStatusTool(BaseTool):
    """Retrieve Windows host battery, charging, and power status."""

    name = "get_battery_status"
    description = "Retrieves battery percentage, charging state, AC power connection, and estimated battery lifetime."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if sys.platform != "win32":
            import psutil

            battery = psutil.sensors_battery()
            if battery is None:
                return {"has_battery": False, "status_summary": "No battery detected."}
            percent = round(battery.percent)
            plugged = battery.power_plugged
            remaining = battery.secsleft if battery.secsleft >= 0 else None
            return {
                "has_battery": True, "ac_connected": plugged, "power_plugged": plugged,
                "charging": bool(plugged) and percent < 100, "battery_percent": percent,
                "percent": percent, "remaining_minutes": remaining // 60 if remaining is not None else None,
                "secs_left": remaining, "status_summary": f"Battery {percent}%",
            }

        sps = _SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            return {
                "has_battery": False,
                "ac_connected": True,
                "charging": False,
                "battery_percent": None,
                "percent": None,
                "power_plugged": True,
                "remaining_minutes": None,
                "status_summary": "Could not query power status via Win32 API.",
            }

        ac_online = sps.ACLineStatus == 1
        no_battery = (sps.BatteryFlag & 128) != 0 or sps.BatteryLifePercent == 255
        is_charging = (sps.BatteryFlag & 8) != 0
        percent = int(sps.BatteryLifePercent) if not no_battery else None
        life_seconds = int(sps.BatteryLifeTime) if sps.BatteryLifeTime != 0xFFFFFFFF else None
        life_minutes = round(life_seconds / 60, 1) if life_seconds is not None else None

        if no_battery:
            summary = "No system battery detected (Running on AC power / Desktop)."
        elif is_charging:
            summary = f"Battery at {percent}%, charging (AC connected)."
        elif ac_online:
            summary = f"Battery at {percent}%, fully charged or idle on AC power."
        else:
            time_str = f" (~{life_minutes} mins remaining)" if life_minutes is not None else ""
            summary = f"Battery at {percent}%, discharging on battery power{time_str}."

        return {
            "has_battery": not no_battery,
            "ac_connected": ac_online,
            "charging": is_charging,
            "battery_percent": percent,
            "percent": percent,
            "power_plugged": ac_online,
            "remaining_minutes": life_minutes,
            "secs_left": life_seconds,
            "status_summary": summary,
        }


class GetDiskInfoTool(BaseTool):
    """Retrieve storage capacity and free disk space for host drives."""

    name = "get_disk_info"
    description = "Retrieves drive storage details including total capacity, used space, free space, and usage percentage."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "drive_path": {"type": "string", "description": "Optional drive letter or directory to inspect (e.g. 'C:', '.')."}
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        target_path = arguments.get("drive_path")
        drives_to_check: list[str] = []
        if target_path:
            drives_to_check.append(str(target_path))
        elif sys.platform == "win32":
            for letter in string.ascii_uppercase:
                root = f"{letter}:\\"
                if os.path.exists(root):
                    drives_to_check.append(root)
        else:
            drives_to_check.append("/")

        if not drives_to_check:
            drives_to_check = ["."]

        results: list[dict[str, Any]] = []
        for d in drives_to_check:
            try:
                usage = shutil.disk_usage(d)
                total_gb = round(usage.total / (1024 ** 3), 2)
                used_gb = round(usage.used / (1024 ** 3), 2)
                free_gb = round(usage.free / (1024 ** 3), 2)
                pct_used = round((usage.used / usage.total) * 100, 1) if usage.total > 0 else 0.0
                results.append({
                    "drive": d.rstrip("\\"),
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "free_gb": free_gb,
                    "percent_used": pct_used,
                })
            except Exception:
                pass

        return results


class GetAudioStatusTool(BaseTool):
    """Retrieve Windows host audio device availability, default mic, default speaker, and device lists."""

    name = "get_audio_status"
    description = "Retrieves information about default audio playback devices, microphones, and audio subsystem status without interrupting active audio."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            default_in_idx = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
            default_out_idx = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else None

            in_dev_name = None
            if default_in_idx is not None and 0 <= default_in_idx < len(devices):
                in_dev_name = devices[default_in_idx].get("name", "Unknown Input Device")
            elif len(devices) > 0:
                try:
                    in_dev = sd.query_devices(kind="input")
                    if isinstance(in_dev, dict):
                        in_dev_name = in_dev.get("name")
                except Exception:
                    pass

            out_dev_name = None
            if default_out_idx is not None and 0 <= default_out_idx < len(devices):
                out_dev_name = devices[default_out_idx].get("name", "Unknown Output Device")
            elif len(devices) > 0:
                try:
                    out_dev = sd.query_devices(kind="output")
                    if isinstance(out_dev, dict):
                        out_dev_name = out_dev.get("name")
                except Exception:
                    pass

            inputs: list[str] = []
            outputs: list[str] = []
            for d in devices:
                if isinstance(d, dict):
                    name = str(d.get("name", "")).strip()
                    if d.get("max_input_channels", 0) > 0 and name and name not in inputs:
                        inputs.append(name)
                    if d.get("max_output_channels", 0) > 0 and name and name not in outputs:
                        outputs.append(name)

            channels = 2
            samplerate = 44100.0
            if default_out_idx is not None and 0 <= default_out_idx < len(devices):
                d = devices[default_out_idx]
                if isinstance(d, dict):
                    channels = d.get("max_output_channels", 2)
                    samplerate = d.get("default_samplerate", 44100.0)

            return {
                "available": True,
                "default_input_device": in_dev_name or "Microphone unavailable",
                "default_output_device": out_dev_name or "Speaker unavailable",
                "default_microphone": in_dev_name or "Microphone unavailable",
                "default_speaker": out_dev_name or "Speaker unavailable",
                "device_name": out_dev_name or "Unknown Output Device",
                "channels": channels,
                "default_sample_rate": samplerate,
                "total_devices_detected": len(devices),
                "input_devices": inputs[:5],
                "output_devices": outputs[:5],
            }
        except Exception as exc:
            return {
                "available": False,
                "error": str(exc),
                "default_input_device": "Audio subsystem unavailable",
                "default_output_device": "Audio subsystem unavailable",
                "default_microphone": "Audio subsystem unavailable",
                "default_speaker": "Audio subsystem unavailable",
                "device_name": "Audio subsystem unavailable",
                "total_devices_detected": 0,
                "input_devices": [],
                "output_devices": [],
            }


class GetNetworkStatusTool(BaseTool):
    """Retrieve host network connectivity, adapters, hostname, DNS, and local IP."""

    name = "get_network_status"
    description = "Retrieves network adapter connectivity, hostname, local IP address, DNS status, and Internet reachability status (never collects Wi-Fi credentials or passwords)."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        hostname = platform.node() or socket.gethostname()
        local_ip = "127.0.0.1"

        adapters: list[dict[str, Any]] = []
        if sys.platform == "win32":
            try:
                # Query network interfaces via Windows netsh (safe read-only)
                output = subprocess.check_output(
                    ["netsh", "interface", "show", "interface"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                lines = [line.strip() for line in output.splitlines() if line.strip()]
                parsing = False
                for line in lines:
                    if line.startswith("---"):
                        parsing = True
                        continue
                    if parsing:
                        parts = line.split(None, 3)
                        if len(parts) >= 4:
                            admin_state, state, if_type, if_name = parts[0], parts[1], parts[2], parts[3]
                            adapters.append({
                                "name": if_name,
                                "state": state,
                                "admin_state": admin_state,
                                "type": if_type,
                                "is_connected": state.lower() == "connected",
                            })
            except Exception:
                pass

        if sys.platform == "linux":
            import psutil

            adapters = [
                {"name": name, "state": "Connected" if status.isup else "Disconnected",
                 "is_connected": status.isup}
                for name, status in psutil.net_if_stats().items()
                if name != "lo"
            ]

        try:
            addr_infos = socket.getaddrinfo(hostname, None, socket.AF_INET)
            for _, _, _, _, sockaddr in addr_infos:
                ip = sockaddr[0]
                if not ip.startswith("127."):
                    local_ip = ip
                    break
        except Exception:
            try:
                local_ip = socket.gethostbyname(hostname)
            except Exception:
                pass

        # 1. Test direct IP connectivity to known public anycast DNS (UDP socket, 1.5s timeout)
        ip_online = False
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(1.5)
            s.connect(("1.1.1.1", 53))
            ip_online = True
            sock_ip = s.getsockname()[0]
            if sock_ip and not sock_ip.startswith("127."):
                local_ip = sock_ip
            s.close()
        except Exception:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1.5)
                s.connect(("8.8.8.8", 53))
                ip_online = True
                sock_ip = s.getsockname()[0]
                if sock_ip and not sock_ip.startswith("127."):
                    local_ip = sock_ip
                s.close()
            except Exception:
                ip_online = False

        # 2. Test DNS resolution (name resolution check)
        dns_online = False
        if ip_online:
            try:
                socket.gethostbyname("dns.google")
                dns_online = True
            except Exception:
                try:
                    socket.gethostbyname("one.one.one.one")
                    dns_online = True
                except Exception:
                    dns_online = False

        # Classify network status
        has_adapter = bool(adapters)
        has_connected_adapter = any(a.get("is_connected", False) for a in adapters)

        if has_adapter and not has_connected_adapter:
            classification = "NO_ADAPTER_CONNECTED"
            status = "Disconnected (No network adapter is connected)"
            is_connected = False
        elif not ip_online:
            classification = "INTERNET_UNAVAILABLE"
            status = "Local Only (Connected to adapter, but no route to public Internet)"
            is_connected = False
        elif not dns_online:
            classification = "DNS_FAILURE"
            status = "Limited Connectivity (IP routing active, but DNS resolution failed)"
            is_connected = False
        else:
            classification = "CONNECTED"
            status = "Online (Internet Reachable)"
            is_connected = True

        # Attach local IP to connected adapter if found
        connected_adapters = [a for a in adapters if a.get("is_connected")]
        if len(connected_adapters) == 1 and local_ip:
            connected_adapters[0]["ip_address"] = local_ip

        return {
            "hostname": hostname,
            "local_ip": local_ip,
            "is_connected": is_connected,
            "internet_accessible": is_connected,
            "status": status,
            "classification": classification,
            "dns_working": dns_online,
            "adapters": adapters,
            "active_adapters_count": len(connected_adapters),
        }


def _weather_location_key(value: str) -> str:
    import unicodedata
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(c for c in normalized if c.isalnum() and not unicodedata.combining(c))


def _weather_open_meteo(location: str) -> dict[str, Any]:
    """Resolve a named place independently and use its coordinates for weather."""
    parts = [part.strip() for part in location.split(",") if part.strip()]
    name = parts[0] if parts else ""
    if not name:
        raise ToolError("Enter a city name for weather lookup.")
    response = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": name, "count": 10, "language": "en", "format": "json"},
                         timeout=5.0)
    response.raise_for_status()
    choices = response.json().get("results", [])
    matches = [item for item in choices if _weather_location_key(str(item.get("name", ""))) == _weather_location_key(name)]
    if len(parts) > 1:
        wanted = _weather_location_key(parts[-1])
        matches = [item for item in matches if wanted in {
            _weather_location_key(str(item.get("country", ""))),
            _weather_location_key(str(item.get("country_code", ""))),
            _weather_location_key(str(item.get("admin1", ""))) }]
    if not matches:
        raise ToolError(f"Could not verify weather location '{location}'. Specify a city and country.")
    place = matches[0]
    response = httpx.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min", "forecast_days": 1, "timezone": "auto",
    }, timeout=5.0)
    response.raise_for_status()
    body = response.json()
    current, daily = body["current"], body.get("daily", {})
    codes = {0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog",
             51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
             71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers", 81: "Rain showers", 82: "Heavy showers",
             95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail"}
    temp, feels = current["temperature_2m"], current["apparent_temperature"]
    forecast = None
    if daily.get("time") and daily.get("temperature_2m_max") and daily.get("temperature_2m_min"):
        forecast = {"date": daily["time"][0], "max_temp_c": daily["temperature_2m_max"][0],
                    "min_temp_c": daily["temperature_2m_min"][0]}
    return {"location": ", ".join(str(x) for x in (place.get("name"), place.get("admin1"), place.get("country")) if x),
            "temperature_c": temp, "temperature_f": round(temp * 9 / 5 + 32, 1),
            "feels_like_c": feels, "feels_like_f": round(feels * 9 / 5 + 32, 1),
            "condition": codes.get(current.get("weather_code"), "Weather code " + str(current.get("weather_code", "unknown"))),
            "humidity_percent": current.get("relative_humidity_2m"), "wind_kmph": current.get("wind_speed_10m"),
            "wind_speed_kmh": current.get("wind_speed_10m"), "forecast": forecast, "source": "Open-Meteo",
            "requested_location": location}


class WeatherTool(BaseTool):
    """Retrieve live weather conditions and forecast for a specified city or location."""

    name = "get_weather"
    description = "Retrieves live weather data (temperature, condition, humidity, wind) for a location via public meteorological services."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "City or location name (e.g. 'Bengaluru', 'Tokyo', 'London'). If empty, auto-detects current location."},
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_loc = arguments.get("location")
        loc = str(raw_loc or "").strip(" ?!.,;'\"")
        if loc.lower() in ("", "today", "current", "here", "local", "my location"):
            url = "https://wttr.in/?format=j1"
            query_loc = "Local Area"
        else:
            from urllib.parse import quote
            encoded_loc = quote(loc, safe="")
            url = f"https://wttr.in/{encoded_loc}?format=j1"
            query_loc = loc

        try:
            resp = httpx.get(url, timeout=5.0, headers={"User-Agent": "Amane/0.1.0 (Windows)"})
            if resp.status_code != 200:
                raise ToolError(f"Weather provider (wttr.in) returned HTTP {resp.status_code}")
            data = resp.json()
            curr = data.get("current_condition", [{}])[0]
            nearest = data.get("nearest_area", [{}])[0]
            area_name = nearest.get("areaName", [{}])[0].get("value", query_loc)
            country = nearest.get("country", [{}])[0].get("value", "")
            if query_loc != "Local Area":
                requested = [part.strip() for part in loc.split(",") if part.strip()]
                expected = _weather_location_key(requested[0]) if requested else ""
                resolved = _weather_location_key(str(area_name))
                equivalent = {"bangalore", "bengaluru"}
                name_matches = expected == resolved or {expected, resolved} <= equivalent
                country_matches = len(requested) < 2 or _weather_location_key(requested[-1]) == _weather_location_key(str(country))
                if not name_matches or not country_matches:
                    return _weather_open_meteo(loc)

            temp_c = curr.get("temp_C", "N/A")
            temp_f = curr.get("temp_F", "N/A")
            feels_like_c = curr.get("FeelsLikeC", "N/A")
            feels_like_f = curr.get("FeelsLikeF", "N/A")
            desc = curr.get("weatherDesc", [{}])[0].get("value", "Fair")
            humidity = curr.get("humidity", "N/A")
            wind_kmph = curr.get("windspeedKmph", "N/A")

            forecast_info = None
            weather_list = data.get("weather", [])
            if weather_list and isinstance(weather_list, list):
                today_w = weather_list[0]
                if isinstance(today_w, dict):
                    forecast_info = {
                        "date": today_w.get("date"),
                        "max_temp_c": today_w.get("maxtempC"),
                        "min_temp_c": today_w.get("mintempC"),
                    }

            return {
                "location": f"{area_name}, {country}".strip(", "),
                "temperature_c": temp_c,
                "temperature_f": temp_f,
                "feels_like_c": feels_like_c,
                "feels_like_f": feels_like_f,
                "condition": desc,
                "humidity_percent": humidity,
                "wind_kmph": wind_kmph,
                "wind_speed_kmh": wind_kmph,
                "forecast": forecast_info,
                "source": "wttr.in",
            }
        except httpx.TimeoutException:
            raise ToolError(f"Weather service timed out while querying '{query_loc}'. The weather provider did not respond within 5 seconds.")
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"Could not retrieve weather for '{query_loc}': {exc}")


def register_windows_tools(registry: Any) -> None:
    """Register all Windows platform tools into a ToolRegistry."""
    registry.register(ProcessListTool())
    registry.register(AppDiscoveryTool())
    registry.register(FileSearchTool())
    registry.register(LaunchApplicationTool())
    registry.register(DeleteFileTool())
    registry.register(GetSystemTimeTool())
    registry.register(GetBatteryStatusTool())
    registry.register(GetDiskInfoTool())
    registry.register(GetAudioStatusTool())
    registry.register(GetNetworkStatusTool())
    registry.register(WeatherTool())
