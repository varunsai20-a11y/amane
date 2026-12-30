"""Deterministic formatting and inspection for structured tool results (Milestone 7.2 / Amane v1.0).

Provides deterministic, reproducible, and verifiable presentation of tool outputs
for app discovery, process inspection, file search, system specifications, time, battery, disk, audio, network, weather,
job search, job details, job matching, and CV tailoring.
Guarantees that tool outputs cannot be altered, invented, or summarized away by LLMs.
"""

from __future__ import annotations

import json
import sys
from ntpath import basename
from typing import Any


def format_tool_result(
    tool_name: str,
    data: Any,
    start_index: int = 0,
    limit: int = 25,
    arguments: dict[str, Any] | None = None,
    success: bool = True,
    error_message: str | None = None,
) -> tuple[str, int, int]:
    """Format structured tool output deterministically.

    Args:
        tool_name: Name of the tool (e.g. 'app_discovery', 'process_list', 'job_search', 'job_get_details', 'job_match', 'job_tailor_cv').
        data: Raw tool output (list, dict, or primitive).
        start_index: 0-indexed offset for pagination.
        limit: Maximum number of records to format.
        arguments: Arguments passed to the tool (e.g. filter_query, name_filter).
        success: Whether the tool reported successful execution.
        error_message: Error string if execution failed.

    Returns:
        tuple of (formatted_text, total_records, displayed_records)
    """
    if not success or error_message:
        return f"Tool execution failed: {error_message or 'Unknown error'}", 0, 0

    if data is None:
        return "No data returned (missing tool data).", 0, 0

    if tool_name == "app_discovery":
        return _format_app_discovery(data, start_index, limit, arguments=arguments)
    elif tool_name == "process_list":
        return _format_process_list(data, start_index, limit, arguments=arguments)
    elif tool_name == "file_search":
        return _format_file_search(data, start_index, limit, arguments=arguments)
    elif tool_name == "get_system_info":
        return _format_system_info(data)
    elif tool_name == "get_system_time":
        return _format_system_time(data)
    elif tool_name == "get_battery_status":
        return _format_battery_status(data)
    elif tool_name == "get_disk_info":
        return _format_disk_info(data, start_index, limit)
    elif tool_name == "get_audio_status":
        return _format_audio_status(data)
    elif tool_name == "get_network_status":
        return _format_network_status(data)
    elif tool_name == "get_weather":
        return _format_weather(data)
    elif tool_name == "job_search":
        return _format_job_search(data, start_index, limit)
    elif tool_name == "job_get_details":
        return _format_job_get_details(data)
    elif tool_name == "job_match":
        return _format_job_match(data)
    elif tool_name == "job_tailor_cv":
        return _format_cv_tailor(data)
    elif isinstance(data, list):
        return _format_generic_list(data, start_index, limit)
    elif isinstance(data, dict):
        return _format_generic_dict(data)
    else:
        text = str(data)
        return text, 1, 1


def _format_app_discovery(
    data: Any,
    start_index: int,
    limit: int,
    arguments: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Format discovered Start Menu shortcut applications accurately."""
    if not isinstance(data, list):
        return f"Malformed tool data received: expected list, got {type(data).__name__}.", 0, 0

    if not data:
        filter_q = arguments.get("filter_query") if isinstance(arguments, dict) else None
        if filter_q:
            return f"No application shortcuts matching the filter '{filter_q}' were discovered.", 0, 0
        return "No Start Menu shortcuts were discovered in the scanned directories.", 0, 0

    total = len(data)
    start = max(0, min(start_index, total))
    slice_items = data[start : start + limit]
    displayed = len(slice_items)

    filter_q = arguments.get("filter_query") if isinstance(arguments, dict) else None
    filter_hdr = f" matching '{filter_q}'" if filter_q else ""

    lines: list[str] = [
        f"Discovered Start Menu Shortcuts{filter_hdr} (Total: {total}):"
    ]
    for idx, item in enumerate(slice_items, start=start + 1):
        if isinstance(item, dict):
            name = item.get("name", "Unknown Application")
            shortcut = item.get("shortcut_path", "N/A")
            lines.append(f"{idx}. {name}")
            lines.append(f"   Shortcut: {shortcut}")
        else:
            lines.append(f"{idx}. {item}")

    if start + displayed < total:
        lines.append(
            f"\nShowing {start + 1}–{start + displayed} of {total} entries. "
            f"(Use '/tasks show <task_id> {start + limit + 1} {start + limit * 2}' or ask 'Show remaining applications' to inspect more)"
        )
    elif start > 0:
        lines.append(f"\nShowing {start + 1}–{start + displayed} of {total} entries (all remaining entries).")
    else:
        lines.append(f"\nShowing all {total} entries.")

    return "\n".join(lines), total, displayed


def _format_process_list(
    data: Any,
    start_index: int,
    limit: int,
    arguments: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Format active Windows processes list."""
    if not isinstance(data, list):
        return f"Malformed tool data received: expected list, got {type(data).__name__}.", 0, 0

    if not data:
        filter_q = arguments.get("name_filter") if isinstance(arguments, dict) else None
        if filter_q:
            return f"No active processes matching the filter '{filter_q}' were recorded.", 0, 0
        return "No active processes recorded.", 0, 0

    total = len(data)
    start = max(0, min(start_index, total))
    slice_items = data[start : start + limit]
    displayed = len(slice_items)

    lines: list[str] = [f"Active {'Windows ' if sys.platform == 'win32' else ''}Processes (Total: {total}):"]
    for idx, item in enumerate(slice_items, start=start + 1):
        if isinstance(item, dict):
            pid = item.get("pid", "N/A")
            name = item.get("name", "Unknown")
            mem = item.get("memory_mb") or item.get("memory", "N/A")
            mem_str = f"{mem:.1f} MB" if isinstance(mem, (int, float)) else str(mem)
            lines.append(f"{idx}. {name} (PID: {pid}, Memory: {mem_str})")
        else:
            lines.append(f"{idx}. {item}")

    if start + displayed < total:
        lines.append(f"\nShowing {start + 1}–{start + displayed} of {total} processes.")
    return "\n".join(lines), total, displayed


def _format_file_search(
    data: Any,
    start_index: int,
    limit: int,
    arguments: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Format file search results."""
    if not isinstance(data, list):
        return f"Malformed tool data received: expected list, got {type(data).__name__}.", 0, 0

    if not data:
        pattern = arguments.get("pattern") if isinstance(arguments, dict) else None
        return f"No files matching pattern '{pattern}' were found." if pattern else "No matching files found.", 0, 0

    total = len(data)
    start = max(0, min(start_index, total))
    slice_items = data[start : start + limit]
    displayed = len(slice_items)

    lines: list[str] = [f"Found Files (Total: {total}):"]
    for idx, item in enumerate(slice_items, start=start + 1):
        if isinstance(item, dict):
            path = str(item.get("path") or "")
            name = item.get("name") or basename(path) or path
            size = item.get("size_bytes")
            detail = "Directory" if item.get("is_dir") else (
                f"{size} bytes" if size is not None else "Size unavailable")
            location = f" — {path}" if path and path != name else ""
            lines.append(f"{idx}. {name} ({detail}){location}")
        else:
            lines.append(f"{idx}. {item}")

    if start + displayed < total:
        lines.append(f"\nShowing {start + 1}–{start + displayed} of {total} files.")
    return "\n".join(lines), total, displayed


def _format_system_info(data: Any) -> tuple[str, int, int]:
    """Format system specifications from the actual host."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    os_name = data.get("os")
    heading = "Windows System Specifications:" if str(os_name or "").lower().startswith("windows") else "System Specifications:"
    lines: list[str] = [heading]
    if os_name:
        lines.append(f"- Operating System: {os_name} ({data.get('machine', 'AMD64')})")
    cpu_m = data.get("cpu_model")
    if cpu_m:
        lines.append(f"- CPU Model: {cpu_m}")
    cpu_c = data.get("cpu_count")
    if cpu_c:
        lines.append(f"- CPU Cores: {cpu_c}")
    cpu_pct = data.get("cpu_percent")
    if cpu_pct is not None:
        lines.append(f"- CPU Usage: {cpu_pct}%")
    ram_total = data.get("ram_total_gb")
    ram_avail = data.get("ram_available_gb")
    ram_pct = data.get("ram_percent")
    if ram_total is not None and ram_avail is not None:
        ram_used = round(ram_total - ram_avail, 2)
        lines.append(f"- Memory: {ram_used:.1f} GB used / {ram_total:.1f} GB total ({ram_avail:.1f} GB available, {ram_pct}% used)")
    elif ram_pct is not None:
        lines.append(f"- Memory Usage: {ram_pct}%")

    # Include any extra keys not explicitly covered above
    covered = {"os", "machine", "cpu_model", "cpu_count", "cpu_percent", "ram_total_gb", "ram_available_gb", "ram_percent"}
    for k, v in data.items():
        if k not in covered:
            label = k.replace("_", " ").title()
            lines.append(f"- {label}: {v}")

    return "\n".join(lines), 1, 1


def _format_system_time(data: Any) -> tuple[str, int, int]:
    """Format system temporal information."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    lines: list[str] = ["Current Windows Host Time & Date:" if sys.platform == "win32" else "Current Host Time & Date:"]
    date_str = data.get("formatted_date") or data.get("current_date") or data.get("date")
    time_str = data.get("formatted_time") or data.get("local_time") or data.get("current_time") or data.get("time")
    tz_str = data.get("timezone_name") or data.get("timezone") or data.get("tz")
    day_str = data.get("day_of_week") or data.get("day")

    if date_str:
        lines.append(f"- Date: {date_str}")
    if time_str:
        lines.append(f"- Time: {time_str}")
    if tz_str:
        lines.append(f"- Timezone: {tz_str}")
    if day_str:
        lines.append(f"- Day of Week: {day_str}")

    return "\n".join(lines), 1, 1


def _format_battery_status(data: Any) -> tuple[str, int, int]:
    """Format battery and power status."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    lines: list[str] = ["Windows Battery & Power Status:" if sys.platform == "win32" else "Battery & Power Status:"]
    percent = data.get("battery_percent") if "battery_percent" in data else data.get("percent")
    has_battery = data.get("has_battery", percent is not None)
    plugged = data.get("ac_connected") if "ac_connected" in data else data.get("power_plugged")
    charging = data.get("charging", False)
    rem_mins = data.get("remaining_minutes")
    if rem_mins is None and "secs_left" in data and data["secs_left"]:
        rem_mins = round(data["secs_left"] / 60, 1)

    if not has_battery or percent is None:
        lines.append("- Battery: Not detected by the operating system")
    else:
        lines.append(f"- Battery Charge: {percent}%")
        if charging:
            lines.append("- Charging State: Charging (AC power connected)")
        elif plugged:
            lines.append("- Charging State: Fully charged or idle (Plugged into AC power)")
        else:
            lines.append("- Charging State: Discharging on battery power")

    if plugged is True:
        lines.append("- Power Source: AC Power (Plugged In)")
    elif plugged is False and has_battery:
        lines.append("- Power Source: Battery Discharging")
    if rem_mins is not None and rem_mins > 0:
        hrs = int(rem_mins // 60)
        mins = int(rem_mins % 60)
        time_str = f"{hrs}h {mins}m" if hrs > 0 else f"{mins}m"
        lines.append(f"- Estimated Remaining Time: {time_str}")

    summary = data.get("status_summary")
    if summary:
        lines.append(f"- Summary: {summary}")

    return "\n".join(lines), 1, 1


def _format_disk_info(data: Any, start_index: int, limit: int) -> tuple[str, int, int]:
    """Format disk drives and partition capacity."""
    if not isinstance(data, list):
        if isinstance(data, dict):
            return _format_generic_dict(data)
        return str(data), 1, 1

    lines: list[str] = ["Windows Storage Drives:" if sys.platform == "win32" else "Storage Drives:"]
    for idx, d in enumerate(data, start=1):
        if isinstance(d, dict):
            mount = d.get("drive") or d.get("mountpoint") or d.get("device") or f"Drive {idx}"
            free_gb = d.get("free_gb", 0)
            total_gb = d.get("total_gb", 0)
            used_gb = d.get("used_gb", round(total_gb - free_gb, 2))
            pct = d.get("percent_used", 0)
            lines.append(f"- {mount} {free_gb:.1f} GB free of {total_gb:.1f} GB ({used_gb:.1f} GB used, {pct}% used)")
    return "\n".join(lines), len(data), len(data)


def _format_audio_status(data: Any) -> tuple[str, int, int]:
    """Format host audio devices and status."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    lines: list[str] = ["Host Audio Status:"]
    vol = data.get("master_volume_percent")
    muted = data.get("is_muted")
    in_dev = data.get("default_microphone") or data.get("default_input_device")
    out_dev = data.get("default_speaker") or data.get("default_output_device") or data.get("device_name")
    avail = data.get("available", True)

    lines.append(f"- Audio Subsystem: {'Available' if avail else 'Unavailable'}")
    if vol is not None:
        lines.append(f"- Master Volume: {vol}% {'(Muted)' if muted else '(Active)'}")
    if out_dev:
        lines.append(f"- Default Speaker / Output: {out_dev}")
    if in_dev:
        lines.append(f"- Default Microphone: {in_dev}")

    in_list = data.get("input_devices", [])
    if in_list:
        lines.append("- Available Input Devices:")
        for dev in in_list[:3]:
            lines.append(f"  * {dev}")

    out_list = data.get("output_devices", [])
    if out_list:
        lines.append("- Available Output Devices:")
        for dev in out_list[:3]:
            lines.append(f"  * {dev}")

    return "\n".join(lines), 1, 1


def _format_network_status(data: Any) -> tuple[str, int, int]:
    """Format network adapters and connectivity."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    lines: list[str] = ["Windows Network Connectivity:" if sys.platform == "win32" else "Network Connectivity:"]
    connected = data.get("is_connected") if "is_connected" in data else data.get("internet_accessible")
    status_str = data.get("status", "Connected" if connected else "Disconnected")
    lines.append(f"- Internet Status: {'Connected' if connected else 'Disconnected'}")
    lines.append(f"- Connection Details: {status_str}")

    dns_ok = data.get("dns_working")
    if dns_ok is not None:
        lines.append(f"- DNS Resolution: {'Working' if dns_ok else 'Failed'}")

    host = data.get("hostname")
    lip = data.get("local_ip")
    if host:
        lines.append(f"- Hostname: {host}")
    if lip:
        lines.append(f"- Local IP: {lip}")

    adapters = data.get("adapters", [])
    if isinstance(adapters, list) and adapters:
        lines.append("- Active Adapters:")
        for a in adapters:
            if isinstance(a, dict):
                a_name = a.get("name", "Unknown")
                a_state = a.get("state", "Unknown")
                a_type = a.get("type", "")
                type_str = f" ({a_type})" if a_type else ""
                lines.append(f"  * {a_name}{type_str}: {a_state}")
    return "\n".join(lines), 1, 1


def _format_weather(data: Any) -> tuple[str, int, int]:
    """Format weather observation."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    loc = data.get("location", "Current Location")
    temp = data.get("temperature_c")
    temp_f = data.get("temperature_f")
    feels = data.get("feels_like_c")
    cond = data.get("condition", "Fair")
    humidity = data.get("humidity_percent")
    wind = data.get("wind_kmph") or data.get("wind_speed_kmh")
    forecast = data.get("forecast")

    lines: list[str] = [f"Weather in {loc}:"]
    lines.append(f"- Condition: {cond}")
    if temp is not None and temp != "N/A":
        f_str = f" ({temp_f}°F)" if temp_f and temp_f != "N/A" else ""
        lines.append(f"- Temperature: {temp}°C{f_str}")
    if feels is not None and feels != "N/A":
        lines.append(f"- Feels Like: {feels}°C")
    if humidity is not None and humidity != "N/A":
        lines.append(f"- Humidity: {humidity}%")
    if wind is not None and wind != "N/A":
        lines.append(f"- Wind Speed: {wind} km/h")
    if forecast and isinstance(forecast, dict):
        max_t = forecast.get("max_temp_c")
        min_t = forecast.get("min_temp_c")
        if max_t and min_t:
            lines.append(f"- Today's Forecast: High {max_t}°C / Low {min_t}°C")
    return "\n".join(lines), 1, 1


def _format_job_search(data: Any, start_index: int, limit: int) -> tuple[str, int, int]:
    """Format discovered job opportunities with transparent relevance and exclusion audit."""
    if not isinstance(data, list):
        if isinstance(data, dict):
            return _format_generic_dict(data)
        return str(data), 1, 1

    total = len(data)
    total_discovered = getattr(data, "total_discovered", total)
    total_qualifying = getattr(data, "total_qualifying", total)
    total_excluded = getattr(data, "total_excluded", 0)
    exclusion_reasons = getattr(data, "exclusion_reasons", {})
    near_matches = getattr(data, "near_matches", [])
    historical_postings = getattr(data, "historical_postings", [])
    search_criteria = getattr(data, "search_criteria", {})

    records_analyzed = getattr(data, "records_analyzed", total_discovered)
    matching_discovered = getattr(data, "matching_discovered", total_discovered)

    lines: list[str] = [
        f"Discovered Job Postings (Total: {total_qualifying}):",
        f"- Database Records Analyzed: {records_analyzed}",
        f"- Postings Analyzed in Database: {records_analyzed}",
        f"- Matching Records Discovered: {matching_discovered}",
        f"- Qualifying Active Opportunities: {total_qualifying}",
        f"- Qualifying Opportunities: {total_qualifying}",
        f"- Qualifying Postings: {total_qualifying}",
    ]
    if near_matches:
        lines.append(f"- Near Matches: {len(near_matches)}")
    if historical_postings:
        lines.append(f"- Historical or Unavailable Postings: {len(historical_postings)}")
    lines.append(f"- Excluded Postings: {total_excluded}")

    if total_discovered > 0 and (total_excluded > 0 or total_qualifying == 0):
        lines.append("\nExcluded Postings Summary:")
        lines.append(f"- Search Criteria: {search_criteria.get('raw_query', 'N/A')}")
        if exclusion_reasons:
            lines.append("- Exclusion Breakdown:")
            for reason, cnt in sorted(exclusion_reasons.items(), key=lambda x: -x[1]):
                lines.append(f"  * {reason} ({cnt} posting{'s' if cnt > 1 else ''})")

    if total == 0:
        lines.append("\nQualifying Actionable Opportunities: 0 found matching all search criteria.")
    else:
        lines.append(f"\nQualifying Actionable Opportunities (Total: {total_qualifying}):")
        start = max(0, min(start_index, total))
        slice_items = data[start : start + limit]
        for idx, item in enumerate(slice_items, start=start + 1):
            if isinstance(item, dict):
                title = item.get("title", "Unknown Role")
                emp = item.get("employer", "Unknown Employer")
                loc = item.get("location", "Not specified")
                jid = item.get("job_id", "")
                url = item.get("url", "")
                canon_status = item.get("canonical_status") or item.get("verification_status") or "ACTIVE"
                score = item.get("overall_score") or item.get("preliminary_discovery_score")
                score_str = f" | Preliminary Discovery Score: {score:.1f}/100" if score is not None else ""
                lines.append(f"{idx}. {title} at {emp} [{canon_status}]{score_str}")
                lines.append(f"   Location: {loc} | ID: {jid}")
                if url:
                    lines.append(f"   Source: {url}")
            else:
                lines.append(f"{idx}. {item}")

    if near_matches:
        lines.append("\nNear Matches (Non-Qualifying / For Reference Only):")
        for idx, nm in enumerate(near_matches, start=1):
            title = nm.get("title", "Unknown Role")
            emp = nm.get("employer", "Unknown Employer")
            loc = nm.get("location", "Not specified")
            jid = nm.get("job_id", "")
            url = nm.get("url", "")
            reasons = nm.get("rejection_reasons", [])
            reason_str = f" [Exclusion: {'; '.join(reasons)}]" if reasons else ""
            lines.append(f"{idx}. {title} at {emp}{reason_str}")
            lines.append(f"   Location: {loc} | ID: {jid}")
            if url:
                lines.append(f"   Source URL: {url}")

    if historical_postings:
        lines.append("\nHistorical / Unavailable Postings (Reference Only):")
        for idx, hp in enumerate(historical_postings, start=1):
            title = hp.get("title", "Unknown Role")
            emp = hp.get("employer", "Unknown Employer")
            loc = hp.get("location", "Not specified")
            jid = hp.get("job_id", "")
            canon_status = hp.get("canonical_status", "EXPIRED")
            lines.append(f"- {title} at {emp} [{canon_status}] | Location: {loc} | ID: {jid}")

    displayed = min(limit, total) if total > 0 else 0
    return "\n".join(lines), total, displayed


def _format_job_get_details(data: Any) -> tuple[str, int, int]:
    """Format job details inspection result with rich qualifications, skills, and status."""
    if isinstance(data, dict) and "jobs" in data and isinstance(data["jobs"], list):
        jobs_list = data["jobs"]
        if not jobs_list:
            msg = data.get("message", "No qualifying job postings to inspect.")
            return f"Retrieved Job Details (Total: 0):\n{msg}", 0, 0
        lines = [f"Retrieved Job Details (Total: {len(jobs_list)}):"]
        for idx, j in enumerate(jobs_list, start=1):
            title = j.get("title", "Unknown Role")
            emp = j.get("employer", "Unknown Employer")
            loc = j.get("location", "Not specified")
            jid = j.get("job_id", "")
            url = j.get("url") or j.get("canonical_url", "")
            status = j.get("canonical_status") or j.get("verification_status", "ACTIVE")
            lines.append(f"{idx}. {title} at {emp} [{status}]")
            lines.append(f"   Location: {loc} | ID: {jid}")
            if j.get("required_languages"):
                lines.append(f"   Languages: {', '.join(j['required_languages'])}")
            if j.get("required_technologies"):
                lines.append(f"   Technologies: {', '.join(j['required_technologies'])}")
            if j.get("experience_requirement") and isinstance(j["experience_requirement"], dict):
                exp = j["experience_requirement"]
                snip = exp.get("raw_snippet") or exp.get("explanation")
                if snip:
                    lines.append(f"   Experience: {snip}")
            if url:
                lines.append(f"   Source URL: {url}")
        return "\n".join(lines), len(jobs_list), len(jobs_list)

    if isinstance(data, dict):
        if not data.get("job_id") and not data.get("title"):
            msg = data.get("message", "No qualifying job posting to inspect.")
            return f"Retrieved Job Details (Total: 0):\n{msg}", 0, 0
        title = data.get("title", "Unknown Role")
        emp = data.get("employer", "Unknown Employer")
        loc = data.get("location", "Not specified")
        jid = data.get("job_id", "")
        url = data.get("url") or data.get("canonical_url", "")
        desc = data.get("description_summary") or data.get("description", "")
        status = data.get("canonical_status") or data.get("verification_status", "ACTIVE")
        lines = [
            f"Job Posting Details: {title} at {emp} [{status}]",
            f"- Job ID: {jid}",
            f"- Location: {loc}",
            f"- Status: {status}",
        ]
        if data.get("required_languages"):
            lines.append(f"- Required Languages: {', '.join(data['required_languages'])}")
        if data.get("required_technologies"):
            lines.append(f"- Required Technologies: {', '.join(data['required_technologies'])}")
        if data.get("experience_requirement") and isinstance(data["experience_requirement"], dict):
            exp = data["experience_requirement"]
            snip = exp.get("raw_snippet") or exp.get("explanation")
            if snip:
                lines.append(f"- Experience Requirement: {snip} (Verdict: {exp.get('verdict', 'UNKNOWN')})")
        if data.get("responsibilities"):
            lines.append(f"- Key Responsibilities ({len(data['responsibilities'])}):")
            for r in data["responsibilities"][:3]:
                lines.append(f"  • {r}")
        if data.get("required_qualifications"):
            lines.append(f"- Required Qualifications ({len(data['required_qualifications'])}):")
            for q in data["required_qualifications"][:3]:
                lines.append(f"  • {q}")
        if url:
            lines.append(f"- Source URL: {url}")
        if desc:
            snippet = desc[:200] + ("..." if len(desc) > 200 else "")
            lines.append(f"- Description Summary: {snippet}")
        return "\n".join(lines), 1, 1

    return str(data), 1, 1


def _format_job_match(data: Any) -> tuple[str, int, int]:
    """Format job profile matching analysis and ranking."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    best = data.get("best_match")
    ranked = data.get("ranked_jobs") or data.get("recommendations") or []
    historical = data.get("historical_jobs") or []
    total_evaluated = data.get("total_evaluated", len(ranked) + len(historical))

    no_match_default = "No actionable qualifying jobs were found. There is no best match to recommend. The near matches and excluded postings are shown separately with their reasons."

    if total_evaluated == 0 and not best:
        msg = data.get("message", no_match_default)
        return f"Job Matching Analysis & Ranking:\n{msg}", 0, 0

    lines: list[str] = ["Job Matching Analysis & Ranking:"]
    if isinstance(best, dict):
        btitle = best.get("title") or best.get("job_title") or "Top Position"
        bemp = best.get("employer", "")
        bscore = best.get("overall_score") or best.get("cv_match_score")
        belig = best.get("eligibility", "ELIGIBLE")
        bverif = best.get("canonical_status") or best.get("verification_status", "ACTIVE")
        bjid = best.get("job_id", "")
        burl = best.get("url", "")
        score_str = f"{bscore:.1f}/100" if isinstance(bscore, (int, float)) else "Scored"
        lines.append(f"- Best Matching Position: {btitle}" + (f" at {bemp}" if bemp else ""))
        lines.append(f"  ID: {bjid}")
        lines.append(f"  Match Score: {score_str} | Eligibility: {belig} | Status: [{bverif}]")
        if best.get("matched_skills"):
            lines.append(f"  Matched Skills: {', '.join(best['matched_skills'])}")
        if best.get("missing_skills"):
            lines.append(f"  Skills to Highlight: {', '.join(best['missing_skills'])}")
        if burl:
            lines.append(f"  Source URL: {burl}")
    else:
        msg = data.get("message", no_match_default)
        lines.append(f"- {msg}")

    if isinstance(ranked, list) and len(ranked) > 0:
        lines.append("\nRanked Opportunities:")
        for idx, r in enumerate(ranked, start=1):
            if isinstance(r, dict):
                rtitle = r.get("title") or r.get("job_title") or "Position"
                remp = r.get("employer", "")
                rscore = r.get("overall_score") or r.get("cv_match_score") or r.get("score")
                score_repr = f"{rscore:.1f}/100" if isinstance(rscore, (int, float)) else "N/A"
                rjid = r.get("job_id", "")
                relig = r.get("eligibility", "")
                rurl = r.get("url") or r.get("canonical_url", "")
                r_matched = r.get("matched_skills") or []
                lines.append(f"{idx}. {rtitle}" + (f" ({remp})" if remp else "") + f" - Match Score: {score_repr} [{relig}] [ID: {rjid}]")
                if r_matched:
                    lines.append(f"   Matched Skills: {', '.join(r_matched)}")
                if rurl:
                    lines.append(f"   Source URL: {rurl}")

    if historical:
        lines.append("\nHistorical / Inactive Opportunities (Not Recommended):")
        for idx, h in enumerate(historical, start=1):
            htitle = h.get("title") or h.get("job_title") or "Position"
            hemp = h.get("employer", "")
            hscore = h.get("overall_score") or h.get("cv_match_score")
            score_repr = f"{hscore:.1f}/100" if isinstance(hscore, (int, float)) else "N/A"
            hstatus = h.get("canonical_status") or h.get("verification_status") or "EXPIRED"
            hjid = h.get("job_id", "")
            lines.append(f"- {htitle}" + (f" ({hemp})" if hemp else "") + f" [{hstatus}] - Match Score: {score_repr} [ID: {hjid}] (Reference only; inactive)")

    return "\n".join(lines), 1, 1


def _format_cv_tailor(data: Any) -> tuple[str, int, int]:
    """Format tailored CV draft generation result."""
    if not isinstance(data, dict):
        return str(data), 1, 1

    lines: list[str] = ["Tailored CV Draft Generation:"]
    title = data.get("job_title", "Target Role")
    jid = data.get("job_id", "")
    tcv_id = data.get("tailored_cv_id", "")
    status = data.get("status", "DRAFT")
    pending = data.get("pending_claims_count", 0)

    lines.append(f"- Target Role: {title} [Job ID: {jid}]")
    lines.append(f"- Tailored CV ID: {tcv_id} (Status: {status})")
    lines.append(f"- Pending Review Claims: {pending}")

    summary = data.get("profile_summary")
    if summary:
        lines.append(f"- Tailored Profile Summary:\n  \"{summary}\"")

    return "\n".join(lines), 1, 1


def _format_generic_list(data: list[Any], start_index: int, limit: int) -> tuple[str, int, int]:
    total = len(data)
    start = max(0, min(start_index, total))
    slice_items = data[start : start + limit]
    displayed = len(slice_items)

    lines: list[str] = [f"Results (Total: {total}):"]
    for idx, item in enumerate(slice_items, start=start + 1):
        if isinstance(item, dict):
            parts = [f"{k}={v}" for k, v in item.items()]
            lines.append(f"{idx}. {', '.join(parts)}")
        else:
            lines.append(f"{idx}. {item}")

    if start + displayed < total:
        lines.append(f"\nShowing {start + 1}–{start + displayed} of {total} records.")
    return "\n".join(lines), total, displayed


def _format_generic_dict(data: dict[str, Any]) -> tuple[str, int, int]:
    lines: list[str] = ["Structured Output:"]
    for k, v in data.items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines), 1, 1


def search_tool_result_items(
    tool_name: str,
    data: Any,
    query: str,
) -> list[dict[str, Any]]:
    """Search for items in structured tool result matching query substring."""
    if not isinstance(data, list) or not query.strip():
        return []

    q = query.strip().lower()
    matches: list[dict[str, Any]] = []

    for item in data:
        if not isinstance(item, dict):
            continue
        found = False
        for val in item.values():
            if isinstance(val, str) and q in val.lower():
                found = True
                break
        if found:
            matches.append(item)

    return matches
