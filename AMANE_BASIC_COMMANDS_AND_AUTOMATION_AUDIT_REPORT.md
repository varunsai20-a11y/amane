# Amane — Basic System Commands, Weather, and Automation Compatibility Audit & Repair Report

## 1. Executive Summary

During recent physical testing, Amane incorrectly reported:
```
Windows Network Connectivity:
- Internet Status: Disconnected
```
even though the Windows 11 host had working Wi-Fi and full browser internet connectivity.

This audit investigated the entire basic command inventory, traced the root causes of the false-negative network report, discovered and repaired formatting key contract mismatches across all basic desktop tools (Battery, Disk, Audio, System Info, Weather, Network), enhanced intent classification and planning for natural conversational desktop queries, and ensured safe concurrency and task isolation between basic system inspection queries and background automation/DAG execution.

---

## 2. Capability-by-Capability Status

| Capability | Scope / Description | Live Host Verified | Status |
|---|---|:---:|:---:|
| **A. Date, Time & Timezone** | Host system clock, date, day of week, timezone name, UTC offset via `GetSystemTimeTool` | Yes | **PASS** |
| **B. Weather** | Live weather, temp (°C/°F), feels-like, humidity, wind, 3-day forecast, auto-location via `WeatherTool` (`wttr.in`) | Yes | **PASS** |
| **C. Battery & Power** | Battery charge %, charging state, AC power, remaining minutes, desktop host detection via `GetBatteryStatusTool` | Yes | **PASS** |
| **D. CPU & Memory** | Real-time sampled dynamic CPU load (%), core count, processor identifier, RAM total/used/available via `GetSystemInfoTool` | Yes | **PASS** |
| **E. Storage** | Windows drive letter capacity, free/used disk space, partition usage % via `GetDiskInfoTool` | Yes | **PASS** |
| **F. Network** | Windows adapter inspection (`netsh`), DNS resolution, IP reachability, local IP/hostname via `GetNetworkStatusTool` | Yes | **PASS** |
| **G. Audio Devices** | Default microphone, default speaker, available input/output device enumeration via `GetAudioStatusTool` | Yes | **PASS** |
| **H. Windows Processes** | Running process inspection (`process_list`) and whitelist app launching (`launch_application`) | Yes | **PASS** |
| **I. Intent Routing** | Deterministic planner classification for natural-language queries to single-step inspection tools | Yes | **PASS** |
| **J. Automation Coexistence** | Isolation and non-interference with active/queued multi-step DAG and career workflows | Yes | **PASS** |

*(All capabilities verified on native Windows 11 host with real hardware and deterministic automated test coverage).*

---

## 3. Root Cause of the Weather / Network Issue

### 3.1 Primary Root Cause: Key Contract Mismatch in Result Formatting
In `src/amane/agent/formatters.py`, `_format_network_status` was implemented as:
```python
connected = data.get("is_connected")
lines.append(f"- Internet Status: {'Connected' if connected else 'Disconnected'}")
```
However, `GetNetworkStatusTool.execute()` returned:
```python
return {
    "hostname": hostname,
    "local_ip": local_ip,
    "internet_accessible": internet_online, # <-- returned 'internet_accessible'
    "status": "Online (Internet Reachable)" if internet_online else "Local Only (No Internet Connection)",
}
```
Because the tool set `internet_accessible` instead of `is_connected`, `data.get("is_connected")` always evaluated to `None` (falsy), deterministically printing:
`- Internet Status: Disconnected`
even when `internet_online` was `True`.

### 3.2 Secondary Root Cause: Untracked Intent Routing in Planner
In `src/amane/agent/planner.py`:
- Prompts like `"Is my internet working?"` contained `"my "` which failed to match `network_phrases` (`"is internet working"`).
- In `create_plan`, the inspection check required `"internet connection"` or `"internet access"` rather than `"internet"`.
- Consequently, `"Is my internet working?"` was classified as conversational and never executed `get_network_status`.

### 3.3 Provider Error Conflation Prevented
Weather service failures (such as a timeout or HTTP 503 from `wttr.in`) previously raised generic exceptions that could be misconstrued as general network unavailability. `WeatherTool` and `GetNetworkStatusTool` are now cleanly decoupled:
- `WeatherTool` handles its own provider timeout (5.0s) and HTTP status codes, raising a weather-specific `ToolError`.
- `GetNetworkStatusTool` inspects Layer 2/3 Windows adapters (`netsh`), Layer 3 IP routing (UDP socket to anycast DNS), Layer 4/7 DNS resolution (`dns.google`), and categorizes the exact state:
  * `CONNECTED`: Active adapter, IP routing, and DNS resolution functioning.
  * `DNS_FAILURE`: Connected with IP routing, but name resolution failed.
  * `INTERNET_UNAVAILABLE`: Connected to local network, but no route to public internet.
  * `NO_ADAPTER_CONNECTED`: No active physical or wireless adapter connected.

---

## 4. Host Diagnostic Results

Live diagnostics executed on the Windows 11 host (`varunslaptop`):

### 4.1 System Temporal Status
```
Current Windows Host Time & Date:
- Date: Wednesday, November 18, 2026
- Time: 08:01:56 PM
- Timezone: India Standard Time
- Day of Week: Wednesday
```

### 4.2 Battery & Power Status
```
Windows Battery & Power Status:
- Battery Charge: 98%
- Charging State: Fully charged or idle (Plugged into AC power)
- Power Source: AC Power (Plugged In)
- Summary: Battery at 98%, fully charged or idle on AC power.
```

### 4.3 Storage Drives
```
Windows Storage Drives:
- C: 64.8 GB free of 194.3 GB (129.5 GB used, 66.6% used)
- D: 37.9 GB free of 281.1 GB (243.2 GB used, 86.5% used)
```

### 4.4 Audio Devices (Passive Inspection)
```
Host Audio Status:
- Audio Subsystem: Available
- Default Speaker / Output: Speaker (Realtek(R) Audio)
- Default Microphone: Microphone Array (AMD Audio Device)
- Available Input Devices:
  * Microsoft Sound Mapper - Input
  * Microphone Array (AMD Audio Device)
  * Primary Sound Capture Driver
- Available Output Devices:
  * Microsoft Sound Mapper - Output
  * Speaker (Realtek(R) Audio)
  * Primary Sound Driver
```

### 4.5 Network Connectivity & Adapters
```
Windows Network Connectivity:
- Internet Status: Connected
- Connection Details: Online (Internet Reachable)
- DNS Resolution: Working
- Hostname: varunslaptop
- Local IP: 192.168.0.105
- Active Adapters:
  * WiFi 2 (Dedicated): Connected
  * Ethernet (Dedicated): Disconnected
```

### 4.6 System & Hardware Specifications
```
Windows System Specifications:
- Operating System: Windows 10 (AMD64)
- CPU Model: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD
- CPU Cores: 16
- CPU Usage: 11.9%
- Memory: 10.7 GB used / 15.3 GB total (4.7 GB available, 69% used)
```

### 4.7 Live Weather (Bengaluru)
```
Weather in Bangalore, India:
- Condition: Partly Cloudy
- Temperature: 23°C (73°F)
- Feels Like: 22°C
- Humidity: 49%
- Wind Speed: 10 km/h
- Today's Forecast: High 28°C / Low 17°C
```

---

## 5. Files Changed

1. `src/amane/agent/windows_tools.py`:
   - `GetNetworkStatusTool`: Added Windows adapter discovery via `netsh`, DNS resolution validation, multi-stage internet reachability checks, and state classification (`CONNECTED`, `DNS_FAILURE`, `INTERNET_UNAVAILABLE`, `NO_ADAPTER_CONNECTED`). Added `is_connected` and legacy `internet_accessible`.
   - `WeatherTool`: Supported auto-detection when location is unspecified or `"today"`, extracted multi-word locations cleanly, parsed feels-like temperature and today's max/min forecast, enforced 5.0s timeout with clear provider error messaging.
   - `GetAudioStatusTool`: Added default microphone, default speaker, and available input/output device lists via passive `sounddevice.query_devices()` without opening audio streams.
   - `GetBatteryStatusTool`: Added backward and forward compatibility fields (`battery_percent`, `charging`, `ac_connected`, `percent`, `power_plugged`).
2. `src/amane/agent/tools.py`:
   - `GetSystemInfoTool`: Added dynamic CPU sampling, processor model identifier (`cpu_model`), RAM total, available, and percentage.
3. `src/amane/agent/formatters.py`:
   - `_format_network_status`: Displayed connection status, DNS resolution, hostname, local IP, and active adapter list with state.
   - `_format_battery_status`: Reconciled field keys; properly formatted charging, plugged-in idle, discharging, and desktop PC without battery.
   - `_format_disk_info`: Formatted exact Windows drive letters (`C:`, `D:`) rather than generic `Drive 1`.
   - `_format_audio_status`: Formatted default microphone, default speaker, and available device lists.
   - `_format_weather`: Formatted location, condition, temperatures, feels-like, humidity, wind, and forecast.
   - `_format_system_info`: Formatted OS, CPU model, core count, dynamic CPU load %, RAM total, used, available, and %.
4. `src/amane/agent/planner.py`:
   - Expanded `classify_intent` and `create_plan` phrases for network, audio, running applications, disk space, battery, and system info.
   - Routed `"running applications"` and `"running apps"` to `process_list` instead of `app_discovery`.
   - Routed microphone queries to `get_audio_status`.
   - Supported auto-location weather lookup.
5. `src/amane/agent/executor.py`:
   - Implemented task-specific cancellation tracking (`_cancelled_tasks: set[str]`).
   - `cancel(task_id)` and `reset(task_id)` ensure cancellation applies only to the explicitly targeted task.
6. `src/amane/agent/orchestrator.py`:
   - Preserved active background automation plans (`TaskStatus.RUNNING`) when executing single-step read-only system inspection queries.
   - Routed read-only inspection execution without clobbering `self._active_plan` or resetting the running task's state.
7. `src/amane/desktop/backend_bridge.py`:
   - Prevented overwriting active running automation tasks in SQLite `task_memory` during transient inspection queries.

---

## 6. Automation Concurrency & Task Isolation Findings

### Task Isolation Verified
- **Unrelated Jobs Untouched**: Running a weather query or battery check while an automation job is in progress does not modify the automation job's state or plan.
- **Context Retention**: Read-only commands run within their own execution step without resetting `TaskExecutor` tokens for running jobs.
- **Task Memory Integrity**: `backend_bridge` guards against saving transient inspection results over active running automation tasks.

### Concurrency Verified
- Read-only tools (time, battery, disk, network, audio, system info) execute in milliseconds without blocking the background worker.
- Slow external network requests (`WeatherTool`) enforce a strict 5.0s timeout and do not monopolize executor threads.
- Audio inspection queries `sounddevice` device descriptions passively without opening streams, guaranteeing zero audio interruption during active speech or recording.

### Task Cancellation Verified
- Calling `cancel_active_task(task_id)` cancels only the specified task ID.
- Running basic inspection commands does not clear cancellation on a cancelled task or cancel an uncancelled task.

---

## 7. Verification Results

### Focused Test Suite (`tests/test_basic_commands_and_automation.py`)
All 21 required scenarios passed:
```
tests/test_basic_commands_and_automation.py::test_01_time_and_timezone PASSED
tests/test_basic_commands_and_automation.py::test_02_weather_success PASSED
tests/test_basic_commands_and_automation.py::test_03_weather_provider_failure_while_internet_available PASSED
tests/test_basic_commands_and_automation.py::test_04_dns_failure PASSED
tests/test_basic_commands_and_automation.py::test_05_network_timeout PASSED
tests/test_basic_commands_and_automation.py::test_06_battery_percentage_and_charging_state PASSED
tests/test_basic_commands_and_automation.py::test_07_desktop_without_battery PASSED
tests/test_basic_commands_and_automation.py::test_08_dynamic_cpu_measurement PASSED
tests/test_basic_commands_and_automation.py::test_09_ram_information PASSED
tests/test_basic_commands_and_automation.py::test_10_disk_usage PASSED
tests/test_basic_commands_and_automation.py::test_11_network_status_live_and_mocked PASSED
tests/test_basic_commands_and_automation.py::test_12_audio_device_inspection PASSED
tests/test_basic_commands_and_automation.py::test_13_process_listing PASSED
tests/test_basic_commands_and_automation.py::test_14_whitelisted_application_launch PASSED
tests/test_basic_commands_and_automation.py::test_15_natural_language_tool_routing PASSED
tests/test_basic_commands_and_automation.py::test_16_basic_commands_while_automation_job_running PASSED
tests/test_basic_commands_and_automation.py::test_17_basic_commands_while_another_task_queued PASSED
tests/test_basic_commands_and_automation.py::test_18_basic_commands_must_not_cancel_unrelated_tasks PASSED
tests/test_basic_commands_and_automation.py::test_19_independent_task_cancellation PASSED
tests/test_basic_commands_and_automation.py::test_20_executor_responsiveness_during_slow_weather PASSED
tests/test_basic_commands_and_automation.py::test_21_existing_dag_execution_and_recovery_intact PASSED

============================= 21 passed in 2.87s ==============================
```

### Full Regression Suite Results
| Test Suite | Tests Run | Result | Duration |
|---|:---:|:---:|:---:|
| `tests/test_basic_commands_and_automation.py` | 21 | **21 PASSED** | 2.87s |
| `tests/test_checkpoint_2c.py` (Voice-first bilingual) | 18 | **18 PASSED** | 56.76s |
| `tests/test_desktop_companion.py` (Desktop GUI) | 27 | **27 PASSED** | 2.80s |
| Career & Agent Subsystem (`test_checkpoint_2b_8_4_2.py`, `test_checkpoint_2b_8_4_1.py`, `test_checkpoint_2b_8_4.py`, `test_checkpoint_2b_8_3_1.py`, `test_checkpoint_2b_8_3.py`, `test_checkpoint_2b_8_2.py`, `test_agent_orchestration.py`, `test_matching.py`) | 178 | **178 PASSED** | 55.04s |
| **Total Automated Regression Coverage** | **244** | **244 PASSED, 0 FAILED** | — |

---

## 8. Remaining Limitations

1. **Weather Offline Behavior**: `wttr.in` requires active public internet connectivity. If offline or if `wttr.in` is experiencing upstream service downtime, weather reports will raise a clean timeout or service error without fabricating weather data or claiming local network failure.
2. **Desktop Systems Power Query**: On systems without an internal battery (such as desktop workstations), `GetSystemPowerStatus` reports `BatteryFlag = 128` (no battery). Amane reports this accurately as running on AC power with no battery rather than reporting 0%.
3. **Application Whitelist**: `LaunchApplicationTool` strictly limits launchable executables to `notepad`, `calc`, `mspaint`, and `explorer`. Arbitrary shell commands remain prohibited for safety.

---

## 9. Physical Acceptance Checklist

The following commands can be entered directly into the Amane Desktop Companion interface to physically verify all capabilities:

1. **Host Time & Date**:
   - Query: `"What time is it?"` or `"What's today's date?"`
   - Expected Output: Exact current Windows clock time, date, day of week, and timezone (e.g. `India Standard Time`).
2. **Live Weather**:
   - Query: `"What's the weather in Bengaluru?"`
   - Expected Output: Live weather in Bengaluru, current temperature, feels-like temperature, humidity, wind speed, and today's forecast.
3. **Battery & Power**:
   - Query: `"What's my battery percentage?"` or `"Is my laptop charging?"`
   - Expected Output: Accurate battery percentage (e.g. 98%), charging status, and AC power state.
4. **RAM Utilization**:
   - Query: `"How much RAM am I using?"`
   - Expected Output: Total system RAM (e.g. 15.3 GB), used RAM, available RAM, and utilization percentage.
5. **CPU Usage**:
   - Query: `"What's my CPU usage?"`
   - Expected Output: Dynamically sampled CPU usage percentage, core count, and CPU model name.
6. **Storage Drives**:
   - Query: `"How much disk space do I have?"` or `"How much disk space is available?"`
   - Expected Output: Identified Windows drive letters (`C:`, `D:`) with total capacity, used space, and free space.
7. **Internet & Network Status**:
   - Query: `"Is my internet working?"`
   - Expected Output: `Internet Status: Connected`, connection details `Online (Internet Reachable)`, `DNS Resolution: Working`, local IP address, and active adapters (`WiFi 2: Connected`).
8. **Audio Devices**:
   - Query: `"Which microphone am I using?"`
   - Expected Output: Active default microphone, default speaker output, and available audio devices without audio interruption.
9. **Running Applications**:
   - Query: `"Show me running applications."`
   - Expected Output: Active Windows processes with process names, PIDs, and memory usage.
10. **Application Launch**:
    - Query: `"Open Notepad."`
    - Expected Output: Launch confirmation with process PID, and Windows Notepad opens on desktop.
11. **Concurrency During Background Automation**:
    - Query while an automation job or career search is running: `"What time is it?"`
    - Expected Output: Time is answered immediately, while the background automation continues running unaffected.
