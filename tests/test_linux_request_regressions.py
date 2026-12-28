import sys

import pytest

from amane.agent.formatters import format_tool_result
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.tools import GetSystemInfoTool


def test_cancelling_without_active_plan_does_not_cancel_next_request():
    orchestrator = AgentOrchestrator(provider=None)
    orchestrator.cancel_active_task()
    response = orchestrator.process_request("tell me the specs of this laptop")
    assert "cancelled" not in response.lower()
    assert "System Specifications:" in response


@pytest.mark.skipif(sys.platform != "linux", reason="Linux host")
def test_linux_system_info_uses_host_platform():
    info = GetSystemInfoTool().execute({})
    text, _, _ = format_tool_result("get_system_info", info)
    assert "Linux" in info["os"]
    assert "Windows System Specifications" not in text
    assert info["ram_total_gb"] > 0


@pytest.mark.skipif(sys.platform != "linux", reason="Linux host")
def test_linux_tool_labels_do_not_claim_windows():
    from amane.agent.windows_tools import GetSystemTimeTool, GetDiskInfoTool, GetBatteryStatusTool
    for name, tool in (("get_system_time", GetSystemTimeTool()), ("get_disk_info", GetDiskInfoTool()), ("get_battery_status", GetBatteryStatusTool())):
        result, _, _ = format_tool_result(name, tool.execute({}))
        assert "Windows" not in result


def test_linux_system_info_avoids_unreliable_synthesis():
    from unittest.mock import MagicMock
    provider = MagicMock()
    orchestrator = AgentOrchestrator(provider=provider)
    orchestrator.planner.provider = None
    response = orchestrator.process_request("tell me the specs of this laptop")
    if sys.platform == "linux":
        assert response.startswith("System Specifications:")
        provider.chat.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop")
def test_kde_application_aliases_use_only_approved_commands(monkeypatch):
    from unittest.mock import MagicMock
    from amane.agent import windows_tools
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setattr(windows_tools.shutil, "which", lambda app, path: "/usr/bin/" + app if app in {"kwrite", "dolphin", "kcalc"} else None)
    popen = MagicMock(return_value=MagicMock(pid=123))
    monkeypatch.setattr(windows_tools.subprocess, "Popen", popen)
    tool = windows_tools.LaunchApplicationTool()
    for alias, expected in (("notepad", "kwrite"), ("files", "dolphin"), ("calculator", "kcalc")):
        assert tool.execute({"app_name": alias})["app"] == expected
        assert popen.call_args.args[0] == ["/usr/bin/" + expected]
    with pytest.raises(windows_tools.ToolValidationError):
        tool.execute({"app_name": "files", "arguments": "--unsafe"})
