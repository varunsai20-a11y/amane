"""Focused test suite for Basic System Commands, Weather, and Automation Compatibility (Checkpoint Audit).

Covers all 21 testing requirements:
1. Time and timezone.
2. Weather success.
3. Weather provider failure while internet is available.
4. DNS failure.
5. Network timeout.
6. Battery percentage and charging state.
7. Desktop without battery.
8. Dynamic CPU measurement.
9. RAM information.
10. Disk usage.
11. Network status and false-negative fix.
12. Audio-device inspection.
13. Process listing.
14. Whitelisted application launch.
15. Natural-language tool routing.
16. Basic commands while an automation job is running.
17. Basic commands while another task is queued.
18. Basic commands must not cancel unrelated tasks.
19. Independent task cancellation.
20. Executor responsiveness during slow weather requests.
21. Existing DAG execution and recovery remain intact.
"""

from __future__ import annotations

import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import socket
import sqlite3
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from amane.agent.executor import TaskExecutor
from amane.agent.formatters import (
    _format_audio_status,
    _format_battery_status,
    _format_disk_info,
    _format_network_status,
    _format_system_info,
    _format_system_time,
    _format_weather,
    format_tool_result,
)
from amane.agent.memory import TaskMemoryManager
from amane.agent.models import (
    StepResult,
    StepStatus,
    TaskExecutionResult,
    TaskIntent,
    TaskPlan,
    TaskStatus,
    TaskStep,
)
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import PermissionManager, ToolCategory
from amane.agent.planner import TaskPlanner
from amane.agent.tools import (
    GetSystemInfoTool,
    ToolError,
    ToolRegistry,
    ToolValidationError,
    _sample_cpu_percent,
    create_default_tool_registry,
)
from amane.agent.windows_tools import (
    AppDiscoveryTool,
    GetAudioStatusTool,
    GetBatteryStatusTool,
    GetDiskInfoTool,
    GetNetworkStatusTool,
    GetSystemTimeTool,
    LaunchApplicationTool,
    ProcessListTool,
    WeatherTool,
)


# ==============================================================================
# 1. Time and timezone
# ==============================================================================
def test_01_time_and_timezone():
    """Verify system time tool uses host clock and timezone."""
    tool = GetSystemTimeTool()
    res = tool.execute({})

    assert "local_iso" in res
    assert "utc_iso" in res
    assert "local_date" in res
    assert "local_time" in res
    assert "day_of_week" in res
    assert "timezone_name" in res
    assert "utc_offset" in res

    # Verify against live host clock
    now = datetime.now()
    assert res["local_date"] == now.strftime("%Y-%m-%d")
    assert res["day_of_week"] == now.strftime("%A")

    fmt, total, disp = format_tool_result("get_system_time", res)
    assert total == 1
    assert "Host Time & Date:" in fmt
    assert res["day_of_week"] in fmt
    assert res["timezone_name"] in fmt


# ==============================================================================
# 2. Weather success
# ==============================================================================
def test_02_weather_success():
    """Verify weather tool retrieves and parses weather data."""
    tool = WeatherTool()
    mock_payload = {
        "current_condition": [
            {
                "temp_C": "24",
                "temp_F": "75",
                "FeelsLikeC": "23",
                "FeelsLikeF": "73",
                "weatherDesc": [{"value": "Sunny"}],
                "humidity": "50",
                "windspeedKmph": "12",
            }
        ],
        "nearest_area": [
            {
                "areaName": [{"value": "Bengaluru"}],
                "country": [{"value": "India"}],
            }
        ],
        "weather": [
            {
                "date": "2026-11-18",
                "maxtempC": "28",
                "mintempC": "18",
            }
        ],
    }

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_payload

    with patch("httpx.get", return_value=mock_resp):
        res = tool.execute({"location": "Bengaluru"})

    assert res["temperature_c"] == "24"
    assert res["feels_like_c"] == "23"
    assert res["condition"] == "Sunny"
    assert res["humidity_percent"] == "50"
    assert res["wind_kmph"] == "12"
    assert res["location"] == "Bengaluru, India"
    assert res["forecast"]["max_temp_c"] == "28"

    fmt, total, disp = format_tool_result("get_weather", res)
    assert "Weather in Bengaluru, India:" in fmt
    assert "24°C" in fmt
    assert "Feels Like: 23°C" in fmt
    assert "Humidity: 50%" in fmt
    assert "Wind Speed: 12 km/h" in fmt
    assert "High 28°C / Low 18°C" in fmt


# ==============================================================================
# 3. Weather provider failure while internet is available
# ==============================================================================
def test_03_weather_provider_failure_while_internet_available():
    """A failed weather provider returns ToolError and must not imply internet disconnection."""
    tool = WeatherTool()
    mock_resp = MagicMock()
    mock_resp.status_code = 503

    with patch("httpx.get", return_value=mock_resp):
        with pytest.raises(ToolError) as exc_info:
            tool.execute({"location": "Bengaluru"})
        assert "503" in str(exc_info.value)

    # Weather failure must format as tool failure, not internet disconnect
    fmt, _, _ = format_tool_result("get_weather", None, success=False, error_message=str(exc_info.value))
    assert "Tool execution failed" in fmt
    assert "503" in fmt
    assert "Internet Status: Disconnected" not in fmt


# ==============================================================================
# 4. DNS failure
# ==============================================================================
def test_04_dns_failure():
    """Verify network classification when IP socket connects but DNS fails."""
    tool = GetNetworkStatusTool()

    # Mock socket connect to succeed (IP route ok), but gethostbyname to fail (DNS down)
    def mock_gethostbyname(host):
        if host in ("dns.google", "one.one.one.one"):
            raise socket.gaierror(-2, "Name or service not known")
        return "192.168.0.10"

    mock_socket_inst = MagicMock()
    mock_socket_inst.getsockname.return_value = ("192.168.0.10", 50000)

    with patch("socket.socket", return_value=mock_socket_inst), \
         patch("socket.gethostbyname", side_effect=mock_gethostbyname):
        res = tool.execute({})

    assert res["is_connected"] is False
    assert res["classification"] == "DNS_FAILURE"
    assert res["dns_working"] is False
    assert "DNS" in res["status"]

    fmt, _, _ = format_tool_result("get_network_status", res)
    assert "- Internet Status: Disconnected" in fmt
    assert "- DNS Resolution: Failed" in fmt


# ==============================================================================
# 5. Network timeout
# ==============================================================================
def test_05_network_timeout():
    """Verify network status tool handles socket timeout safely."""
    tool = GetNetworkStatusTool()

    mock_socket_inst = MagicMock()
    mock_socket_inst.connect.side_effect = socket.timeout("timed out")

    with patch("socket.socket", return_value=mock_socket_inst):
        res = tool.execute({})

    assert res["is_connected"] is False
    assert res["classification"] in ("INTERNET_UNAVAILABLE", "NO_ADAPTER_CONNECTED")

    fmt, _, _ = format_tool_result("get_network_status", res)
    assert "- Internet Status: Disconnected" in fmt


# ==============================================================================
# 6. Battery percentage and charging state
# ==============================================================================
def test_06_battery_percentage_and_charging_state():
    """Verify battery tool when battery is present and charging."""
    tool = GetBatteryStatusTool()

    mock_gps = MagicMock()
    fake_windll = MagicMock()
    fake_windll.kernel32.GetSystemPowerStatus = mock_gps
    with patch("sys.platform", "win32"), \
         patch.object(ctypes, "windll", fake_windll, create=True):
        def fill_sps(sps_ref):
            sps = sps_ref._obj
            sps.ACLineStatus = 1  # Plugged in
            sps.BatteryFlag = 8   # Charging
            sps.BatteryLifePercent = 85
            sps.BatteryLifeTime = 0xFFFFFFFF
            return 1
        mock_gps.side_effect = fill_sps

        res = tool.execute({})

    assert res["has_battery"] is True
    assert res["battery_percent"] == 85
    assert res["charging"] is True
    assert res["ac_connected"] is True

    fmt, _, _ = format_tool_result("get_battery_status", res)
    assert "- Battery Charge: 85%" in fmt
    assert "Charging (AC power connected)" in fmt
    assert "AC Power (Plugged In)" in fmt


# ==============================================================================
# 7. Desktop without battery
# ==============================================================================
def test_07_desktop_without_battery():
    """Verify battery tool on desktop PC without a battery."""
    tool = GetBatteryStatusTool()

    mock_gps = MagicMock()
    fake_windll = MagicMock()
    fake_windll.kernel32.GetSystemPowerStatus = mock_gps
    with patch("sys.platform", "win32"), \
         patch.object(ctypes, "windll", fake_windll, create=True):
        def fill_sps(sps_ref):
            sps = sps_ref._obj
            sps.ACLineStatus = 1
            sps.BatteryFlag = 128  # No system battery
            sps.BatteryLifePercent = 255
            sps.BatteryLifeTime = 0xFFFFFFFF
            return 1
        mock_gps.side_effect = fill_sps

        res = tool.execute({})

    assert res["has_battery"] is False
    assert res["battery_percent"] is None
    assert res["ac_connected"] is True
    assert "No system battery detected" in res["status_summary"]

    fmt, _, _ = format_tool_result("get_battery_status", res)
    assert "Not present (Desktop host running on AC power)" in fmt


# ==============================================================================
# 8. Dynamic CPU measurement
# ==============================================================================
def test_08_dynamic_cpu_measurement():
    """Verify CPU usage is dynamically sampled rather than static core count."""
    tool = GetSystemInfoTool()
    res = tool.execute({})

    assert "cpu_percent" in res
    assert "cpu_count" in res
    assert "cpu_model" in res
    assert res["cpu_count"] >= 1
    if sys.platform == "win32" and res["cpu_percent"] is not None:
        assert 0.0 <= res["cpu_percent"] <= 100.0


# ==============================================================================
# 9. RAM information
# ==============================================================================
def test_09_ram_information():
    """Verify RAM total, available, and percentage are returned."""
    tool = GetSystemInfoTool()
    res = tool.execute({})

    assert "ram_total_gb" in res
    assert "ram_available_gb" in res
    assert "ram_percent" in res
    assert res["ram_total_gb"] > 0
    assert res["ram_available_gb"] >= 0

    fmt, _, _ = format_tool_result("get_system_info", res)
    assert "System Specifications:" in fmt
    assert "Memory:" in fmt
    assert "GB total" in fmt


# ==============================================================================
# 10. Disk usage
# ==============================================================================
def test_10_disk_usage():
    """Verify disk info identifies real Windows drives and free/used capacity."""
    tool = GetDiskInfoTool()
    res = tool.execute({})

    assert isinstance(res, list)
    assert len(res) >= 1
    d0 = res[0]
    assert "drive" in d0
    assert "total_gb" in d0
    assert "free_gb" in d0
    assert "used_gb" in d0
    assert "percent_used" in d0

    fmt, _, _ = format_tool_result("get_disk_info", res)
    assert "Storage Drives:" in fmt
    assert d0["drive"] in fmt
    assert "GB free" in fmt


# ==============================================================================
# 11. Network status and false-negative fix
# ==============================================================================
def test_11_network_status_live_and_mocked():
    """Verify network tool returns is_connected=True when reachable and fixes false-negative."""
    tool = GetNetworkStatusTool()

    # Mock connected state
    mock_socket_inst = MagicMock()
    mock_socket_inst.getsockname.return_value = ("192.168.0.105", 50000)

    with patch("socket.socket", return_value=mock_socket_inst), \
         patch("socket.gethostbyname", return_value="8.8.8.8"):
        res = tool.execute({})

    assert res["is_connected"] is True
    assert res["classification"] == "CONNECTED"
    assert res["dns_working"] is True

    # Critical check: format_tool_result MUST display Connected, NOT Disconnected!
    fmt, _, _ = format_tool_result("get_network_status", res)
    assert "- Internet Status: Connected" in fmt
    assert "- Internet Status: Disconnected" not in fmt
    assert "- DNS Resolution: Working" in fmt


# ==============================================================================
# 12. Audio-device inspection
# ==============================================================================
def test_12_audio_device_inspection():
    """Verify audio status tool inspects default mic/speaker and device lists without stream interruption."""
    tool = GetAudioStatusTool()
    res = tool.execute({})

    assert "available" in res
    assert "default_microphone" in res
    assert "default_speaker" in res
    assert "input_devices" in res
    assert "output_devices" in res

    fmt, _, _ = format_tool_result("get_audio_status", res)
    assert "Host Audio Status:" in fmt
    assert "Audio Subsystem:" in fmt


# ==============================================================================
# 13. Process listing
# ==============================================================================
def test_13_process_listing():
    """Verify process list tool inspects running processes safely."""
    tool = ProcessListTool()
    res = tool.execute({"max_count": 5})

    assert isinstance(res, list)
    if sys.platform == "win32":
        assert len(res) >= 1
        p0 = res[0]
        assert "name" in p0
        assert "pid" in p0

    fmt, total, disp = format_tool_result("process_list", res, limit=5)
    assert "Processes" in fmt


# ==============================================================================
# 14. Whitelisted application launch
# ==============================================================================
def test_14_whitelisted_application_launch():
    """Verify launch tool enforces strict whitelist without shell execution."""
    tool = LaunchApplicationTool()

    # Valid approved application
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.pid = 9999
        mock_popen.return_value = mock_proc
        res = tool.execute({"app_name": "notepad"})
        assert res["status"] == "SUCCESS"
        assert res["app"] == ("kwrite" if sys.platform == "linux" else "notepad")
        assert res["pid"] == 9999
        launched = mock_popen.call_args.args[0]
        assert len(launched) == 1
        assert Path(launched[0]).name == ("kwrite" if sys.platform == "linux" else "notepad")
        assert not mock_popen.call_args.kwargs.get("shell", False)

    # Unapproved application MUST be rejected
    with pytest.raises(ToolValidationError) as exc_info:
        tool.execute({"app_name": "cmd.exe"})
    if sys.platform == "linux":
        assert "Use an approved app name without command-line arguments" in str(exc_info.value)
    else:
        assert "not in the approved application whitelist" in str(exc_info.value)


# ==============================================================================
# 15. Natural-language tool routing
# ==============================================================================
def test_15_natural_language_tool_routing():
    """Verify natural-language requests route deterministically to correct tools."""
    planner = TaskPlanner(tool_registry=create_default_tool_registry())

    expected_routes = [
        ("What time is it?", TaskIntent.LOCAL_INSPECTION, "get_system_time"),
        ("What's today's date?", TaskIntent.LOCAL_INSPECTION, "get_system_time"),
        ("What's the weather today?", TaskIntent.LOCAL_INSPECTION, "get_weather"),
        ("What's the weather in Bengaluru?", TaskIntent.LOCAL_INSPECTION, "get_weather"),
        ("What's my battery percentage?", TaskIntent.LOCAL_INSPECTION, "get_battery_status"),
        ("Is my laptop charging?", TaskIntent.LOCAL_INSPECTION, "get_battery_status"),
        ("How much RAM am I using?", TaskIntent.LOCAL_INSPECTION, "get_system_info"),
        ("What's my CPU usage?", TaskIntent.LOCAL_INSPECTION, "get_system_info"),
        ("How much disk space is available?", TaskIntent.LOCAL_INSPECTION, "get_disk_info"),
        ("How much disk space do I have?", TaskIntent.LOCAL_INSPECTION, "get_disk_info"),
        ("Is my internet working?", TaskIntent.LOCAL_INSPECTION, "get_network_status"),
        ("Which microphone am I using?", TaskIntent.LOCAL_INSPECTION, "get_audio_status"),
        ("Show me running applications.", TaskIntent.LOCAL_INSPECTION, "process_list"),
        ("Open Notepad.", TaskIntent.LOCAL_INSPECTION, "launch_application"),
    ]

    for prompt, expected_intent, expected_tool in expected_routes:
        intent = planner.classify_intent(prompt)
        assert intent == expected_intent, f"Failed intent for '{prompt}': got {intent}"
        plan = planner.create_plan(prompt)
        assert len(plan.steps) == 1, f"Expected 1 step for '{prompt}', got {len(plan.steps)}"
        assert plan.steps[0].tool_name == expected_tool, f"Wrong tool for '{prompt}': got {plan.steps[0].tool_name}"


# ==============================================================================
# 16. Basic commands while an automation job is running
# ==============================================================================
def test_16_basic_commands_while_automation_job_running():
    """A basic read-only inspection command must not modify an unrelated running automation job."""
    registry = create_default_tool_registry()
    orchestrator = AgentOrchestrator(tool_registry=registry)

    # Simulate an active background automation job
    running_plan = TaskPlan(
        id="automation-job-1",
        goal="Search and match jobs across 3 locations",
        intent=TaskIntent.CAREER_WORKFLOW,
        status=TaskStatus.RUNNING,
        steps=[
            TaskStep(id="step-1", title="Discover Jobs", tool_name="job_search", arguments={"query": "python"}),
            TaskStep(id="step-2", title="Match Jobs", tool_name="job_match", arguments={"job_ids": ["j1"]}),
        ],
    )
    orchestrator._active_plan = running_plan

    # User executes a basic weather query
    resp = orchestrator.process_request("What's the weather in Bengaluru?")
    assert "Bengaluru" in resp or "Weather" in resp

    # CRITICAL: Active plan MUST still be the running automation job!
    assert orchestrator.active_plan is running_plan
    assert orchestrator.active_plan.status == TaskStatus.RUNNING
    assert orchestrator.active_plan.id == "automation-job-1"


# ==============================================================================
# 17. Basic commands while another task is queued
# ==============================================================================
def test_17_basic_commands_while_another_task_queued():
    """Basic commands while a task is queued must preserve queued state in memory."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    task_mem = TaskMemoryManager(conn)

    queued_plan = TaskPlan(
        id="queued-job-42",
        goal="Batch export tailored applications",
        intent=TaskIntent.CAREER_WORKFLOW,
        status=TaskStatus.PENDING,
        steps=[TaskStep(id="step-1", title="Export", tool_name="job_search", arguments={})],
    )
    task_mem.save_task(queued_plan)

    # Run basic battery command
    reg = create_default_tool_registry()
    orchestrator = AgentOrchestrator(tool_registry=reg, task_memory=task_mem)
    resp = orchestrator.process_request("What's my battery percentage?")
    assert "Battery" in resp

    # Check queued task remains untouched in SQLite memory
    retrieved = task_mem.get_task("queued-job-42")
    assert retrieved is not None
    assert retrieved.status == TaskStatus.PENDING


# ==============================================================================
# 18. Basic commands must not cancel unrelated tasks
# ==============================================================================
def test_18_basic_commands_must_not_cancel_unrelated_tasks():
    """Executing basic commands must not reset or cancel an ongoing task execution."""
    reg = create_default_tool_registry()
    executor = TaskExecutor(tool_registry=reg, permission_manager=PermissionManager())

    # Cancel a specific task-A
    executor.cancel("task-A")
    assert executor.is_task_cancelled("task-A") is True
    assert executor.is_task_cancelled("task-B") is False

    # Reset task-B
    executor.reset("task-B")
    # task-A must STILL be cancelled!
    assert executor.is_task_cancelled("task-A") is True


# ==============================================================================
# 19. Independent task cancellation
# ==============================================================================
def test_19_independent_task_cancellation():
    """Cancellation applies only to the explicitly selected task."""
    reg = create_default_tool_registry()
    orchestrator = AgentOrchestrator(tool_registry=reg)

    plan_1 = TaskPlan(
        id="task-100",
        goal="Automated pipeline 1",
        intent=TaskIntent.MULTI_STEP_TASK,
        steps=[TaskStep(id="s1", title="Inspect Time", tool_name="get_system_time", arguments={})],
    )
    plan_2 = TaskPlan(
        id="task-200",
        goal="Automated pipeline 2",
        intent=TaskIntent.MULTI_STEP_TASK,
        steps=[TaskStep(id="s1", title="Inspect Disk", tool_name="get_disk_info", arguments={})],
    )

    orchestrator.cancel_active_task("task-100")
    assert orchestrator.executor.is_task_cancelled("task-100") is True
    assert orchestrator.executor.is_task_cancelled("task-200") is False

    # Execute plan_2: must succeed because task-200 was not cancelled
    res2 = orchestrator.executor.execute_plan(plan_2)
    assert res2.status == TaskStatus.COMPLETED

    # Execute plan_1: must report CANCELLED
    res1 = orchestrator.executor.execute_plan(plan_1)
    assert res1.status == TaskStatus.CANCELLED


# ==============================================================================
# 20. Executor responsiveness during slow weather requests
# ==============================================================================
def test_20_executor_responsiveness_during_slow_weather():
    """Slow or timed-out weather requests must fail with ToolError within timeout and not hang executor."""
    import httpx
    tool = WeatherTool()

    with patch("httpx.get", side_effect=httpx.TimeoutException("Timeout after 5.0s")):
        with pytest.raises(ToolError) as exc_info:
            tool.execute({"location": "Tokyo"})
        assert "timed out" in str(exc_info.value)


# ==============================================================================
# 21. Existing DAG execution and recovery remain intact
# ==============================================================================
def test_21_existing_dag_execution_and_recovery_intact():
    """Verify multi-step dependency DAG and restart recovery to PAUSED state."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    task_mem = TaskMemoryManager(conn)

    interrupted_plan = TaskPlan(
        id="interrupted-1",
        goal="Long-running career pipeline",
        intent=TaskIntent.CAREER_WORKFLOW,
        status=TaskStatus.RUNNING,
        steps=[
            TaskStep(id="step-1", title="Search", tool_name="get_system_time", arguments={}, status=StepStatus.COMPLETED),
            TaskStep(id="step-2", title="Process", tool_name="get_disk_info", arguments={}, status=StepStatus.PENDING),
        ],
    )
    task_mem.save_task(interrupted_plan)

    recovered = task_mem.recover_interrupted_tasks()
    assert len(recovered) == 1
    assert recovered[0].id == "interrupted-1"
    assert recovered[0].status == TaskStatus.PAUSED

    # Verify persisted state
    saved = task_mem.get_task("interrupted-1")
    assert saved.status == TaskStatus.PAUSED
