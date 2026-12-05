"""Acceptance and regression tests for Amane Desktop Capability Integration (Checkpoints 2B.4–2B.8).

Covers:
- Checkpoint 2B.4: Everyday Reality & Host Temporal Context (Clock, Date, Day of Week, Timezone, Dynamic Header)
- Checkpoint 2B.5: Live Web Search & Research Integration (/search, /research, Tavily/Endless, ResearchEngine)
- Checkpoint 2B.6: Career and Job Automation Desktop Integration (Tools, Matching, Tailoring, Packages, /jobs)
- Checkpoint 2B.7: Everyday Windows Awareness (Battery, Disk, CPU %, Audio device, Network status, Live Weather)
- Checkpoint 2B.8: Complete Desktop Integration & Interactive Authorization Gate
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch
import pytest

import amane.desktop  # noqa: F401
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from amane.agent.career_tools import (
    ApplicationPackageTool,
    CVTailorTool,
    JobDetailTool,
    JobMatchTool,
    JobSearchTool,
    JobVerifyTool,
    JobsExecuteTool,
)
from amane.agent.formatters import format_tool_result
from amane.agent.models import TaskIntent, TaskStatus, TaskStep
from amane.agent.orchestrator import AgentOrchestrator
from amane.agent.permissions import PermissionManager, ToolCategory
from amane.agent.planner import TaskPlanner
from amane.agent.tools import ToolRegistry, create_default_tool_registry
from amane.agent.windows_tools import (
    GetAudioStatusTool,
    GetBatteryStatusTool,
    GetDiskInfoTool,
    GetNetworkStatusTool,
    GetSystemTimeTool,
    WeatherTool,
)
from amane.config import Settings
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.settings import CompanionSettings
from amane.providers.base import LLMProvider
from amane.research.base import SearchProvider
from amane.research.models import ResearchResult, SearchResult
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def wait_until(condition: Any, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.time() + timeout
    app = QApplication.instance()
    while time.time() < deadline:
        if app:
            app.processEvents()
        if condition():
            return True
        time.sleep(interval)
    if app:
        app.processEvents()
    return condition()


class DummyLLMProvider(LLMProvider):
    """Predictable provider for desktop testing."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or ["I am Amane, your personal AI assistant."])
        self.chat_calls: list[dict[str, Any]] = []
        self.generate_calls: list[str] = []

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        self.chat_calls.append({"messages": messages, "system": system})
        return self.responses.pop(0) if self.responses else "Default synthetic response"

    def generate(self, prompt: str) -> str:
        self.generate_calls.append(prompt)
        return self.responses.pop(0) if self.responses else "Default synthetic response"

    def close(self) -> None:
        pass


class DummySearchProvider(SearchProvider):
    """Mock search provider returning deterministic results."""

    provider_name = "DummySearch"

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self._results = results or [
            SearchResult(title="Python Official Documentation", url="https://docs.python.org", description="Comprehensive reference for Python."),
            SearchResult(title="PySide6 GUI Toolkit", url="https://doc.qt.io/qtforpython/", description="Official Python bindings for Qt."),
        ]
        self.queries_received: list[str] = []

    def search(self, query: str, count: int = 5) -> list[SearchResult]:
        self.queries_received.append(query)
        return self._results[:count]


@pytest.fixture
def mock_bridge(qapp: QApplication) -> DesktopBackendBridge:
    conn = connect_db(":memory:", check_same_thread=False)
    repo = ConversationRepository(conn, own_connection=False)
    provider = DummyLLMProvider(["I am Amane, your personal AI assistant."])

    bridge = DesktopBackendBridge(
        provider=provider,
        repository=repo,
    )
    return bridge


# ==============================================================================
# Checkpoint 2B.4: Everyday Reality & Host Temporal Context Tests
# ==============================================================================


class TestCheckpoint2B4TemporalContext:
    """Verify system clock, date, timezone, and dynamic host header."""

    def test_get_system_time_tool_returns_accurate_host_clock(self) -> None:
        tool = GetSystemTimeTool()
        res = tool.execute({})

        assert "local_iso" in res
        assert "utc_iso" in res
        assert "local_date" in res
        assert "local_time" in res
        assert "day_of_week" in res
        assert "timezone_name" in res
        assert "utc_offset" in res

        # Verify values align with Python datetime now
        now = datetime.now().astimezone()
        assert res["local_date"] == now.strftime("%Y-%m-%d")
        assert res["day_of_week"] == now.strftime("%A")

    def test_classify_intent_for_temporal_queries(self) -> None:
        planner = TaskPlanner(tool_registry=create_default_tool_registry())
        assert planner.classify_intent("What time is it?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("What is today's date?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("What day is today?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("what timezone am I in?") == TaskIntent.LOCAL_INSPECTION
        assert planner.classify_intent("tell me the current time and date") == TaskIntent.LOCAL_INSPECTION

    def test_heuristic_plan_routes_time_to_get_system_time(self) -> None:
        planner = TaskPlanner(tool_registry=create_default_tool_registry())
        plan = planner.create_plan("What time is it?")
        assert plan.intent == TaskIntent.LOCAL_INSPECTION
        assert len(plan.steps) == 1
        assert plan.steps[0].tool_name == "get_system_time"

    def test_format_tool_result_for_system_time(self) -> None:
        now = datetime.now().astimezone()
        data = {
            "formatted_date": now.strftime("%A, %B %d, %Y"),
            "formatted_time": now.strftime("%I:%M:%S %p"),
            "local_time": now.strftime("%H:%M:%S"),
            "day_of_week": now.strftime("%A"),
            "timezone_name": "UTC",
            "utc_offset": "+00:00",
        }
        text, total, disp = format_tool_result("get_system_time", data)
        assert "Current Windows Host Time & Date:" in text
        assert now.strftime("%A") in text

    def test_desktop_bridge_injects_dynamic_host_temporal_header(self, mock_bridge: DesktopBackendBridge) -> None:
        mock_bridge.provider.responses = ["Hello, I can help you with that."]
        received_msgs = []
        mock_bridge.message_received.connect(lambda role, content: received_msgs.append((role, content)))

        mock_bridge.submit_text_prompt("Hello Amane, introduce yourself.")
        assert wait_until(lambda: len(received_msgs) >= 1)

        # Inspect system prompt passed to provider
        assert len(mock_bridge.provider.chat_calls) >= 1
        sys_prompt = mock_bridge.provider.chat_calls[0]["system"]
        assert "[Current Host Environment]" in sys_prompt
        assert "- Date:" in sys_prompt
        assert "- Timezone:" in sys_prompt
        assert "- Day of Week:" in sys_prompt


# ==============================================================================
# Checkpoint 2B.5: Live Web Search & Research Integration Tests
# ==============================================================================


class TestCheckpoint2B5SearchAndResearch:
    """Verify /search, /research, search provider connection, and grounding."""

    def test_desktop_bridge_direct_search_command_with_provider(self, mock_bridge: DesktopBackendBridge) -> None:
        dummy_search = DummySearchProvider()
        mock_bridge.search_provider = dummy_search

        received_msgs = []
        mock_bridge.message_received.connect(lambda role, content: received_msgs.append((role, content)))

        mock_bridge.submit_text_prompt("/search PySide6 documentation")
        assert wait_until(lambda: len(received_msgs) >= 1)

        role, content = received_msgs[0]
        assert role == "assistant"
        assert "Web Search Results for 'PySide6 documentation'" in content
        assert "https://doc.qt.io/qtforpython/" in content
        assert "Python Official Documentation" in content

    def test_desktop_bridge_direct_search_unconfigured_error(self, mock_bridge: DesktopBackendBridge) -> None:
        mock_bridge.search_provider = None

        received_msgs = []
        mock_bridge.message_received.connect(lambda role, content: received_msgs.append((role, content)))

        mock_bridge.submit_text_prompt("/search test query")
        assert wait_until(lambda: len(received_msgs) >= 1)

        role, content = received_msgs[0]
        assert "[Error]" in content
        assert "Set AMANE_TAVILY_API_KEY or AMANE_ENDLESS_SEARCH_KEY" in content

    def test_desktop_bridge_direct_research_command_with_provider(self, mock_bridge: DesktopBackendBridge) -> None:
        dummy_search = DummySearchProvider()
        mock_bridge.search_provider = dummy_search
        mock_bridge.provider.responses = ["Based on the documentation [1], PySide6 provides Qt bindings for Python."]

        received_msgs = []
        mock_bridge.message_received.connect(lambda role, content: received_msgs.append((role, content)))

        mock_bridge.submit_text_prompt("/research What is PySide6?")
        assert wait_until(lambda: len(received_msgs) >= 1)

        role, content = received_msgs[0]
        assert role == "assistant"
        assert "PySide6 provides Qt bindings" in content
        assert "Sources:" in content or "https://doc.qt.io" in content

    def test_task_planner_classifies_and_plans_research(self) -> None:
        planner = TaskPlanner(tool_registry=create_default_tool_registry())
        assert planner.classify_intent("/research Latest AI developments") == TaskIntent.INFORMATION_RESEARCH
        assert planner.classify_intent("/search quantum computing") == TaskIntent.INFORMATION_RESEARCH
        assert planner.classify_intent("search web for latest Windows 11 updates") == TaskIntent.INFORMATION_RESEARCH

        plan = planner.create_plan("/search Python 3.12 features")
        assert plan.intent == TaskIntent.INFORMATION_RESEARCH
        assert plan.steps[0].tool_name == "web_search"
        assert plan.steps[0].arguments["query"] == "Python 3.12 features"


# ==============================================================================
# Checkpoint 2B.6: Career & Job Automation Desktop Integration Tests
# ==============================================================================


class TestCheckpoint2B6CareerIntegration:
    """Verify Career and Job Automation tools and /jobs desktop dispatch."""

    def test_career_tools_registered_in_default_registry(self) -> None:
        reg = create_default_tool_registry()
        tool_names = [t.name for t in reg.list_tools()]
        assert "job_search" in tool_names
        assert "job_get_details" in tool_names
        assert "job_match" in tool_names
        assert "job_verify" in tool_names
        assert "job_tailor_cv" in tool_names
        assert "application_package" in tool_names
        assert "jobs_cli_exec" in tool_names

    def test_job_search_tool_execution(self) -> None:
        mock_repo = MagicMock()
        mock_job = MagicMock()
        mock_job.id = "job-101"
        mock_job.title = "Senior Python Developer"
        mock_job.employer_id = "emp-1"
        mock_job.location = "Tokyo, Japan"
        mock_job.is_active = True
        mock_job.canonical_url = "https://example.com/job/101"

        mock_repo.search_jobs.return_value = [mock_job]
        mock_repo.get_employer.return_value = MagicMock(name="Tech Corp")

        tool = JobSearchTool(repository=mock_repo)
        results = tool.execute({"query": "Python"})

        assert len(results) == 1
        assert results[0]["job_id"] == "job-101"
        assert results[0]["title"] == "Senior Python Developer"

    def test_job_match_tool_execution(self) -> None:
        mock_repo = MagicMock()
        mock_service = MagicMock()
        mock_match = MagicMock()
        mock_match.score_breakdown.overall_score = 92
        mock_match.score_breakdown.required_coverage = 0.95
        mock_match.eligibility.verdict = "HIGHLY_ELIGIBLE"
        mock_match.verification_status = "VERIFIED"
        mock_match.requirement_matches = []

        mock_service.match_job.return_value = mock_match
        mock_repo.get_job_posting.return_value = MagicMock(title="AI Engineer")

        tool = JobMatchTool(repository=mock_repo, matching_service=mock_service)
        res = tool.execute({"job_id": "job-101", "explain": True})

        assert res["overall_score"] == 92
        assert res["eligibility"] == "HIGHLY_ELIGIBLE"

    def test_application_package_tool_actions(self) -> None:
        mock_repo = MagicMock()
        mock_service = MagicMock()
        mock_pkg = MagicMock()
        mock_pkg.id = "pkg-505"
        mock_pkg.job_posting_id = "job-101"
        mock_pkg.cover_letter = "Dear Hiring Manager..."
        mock_service.create_package.return_value = mock_pkg

        tool = ApplicationPackageTool(repository=mock_repo, package_service=mock_service)
        create_res = tool.execute({"action": "create", "job_id": "job-101"})

        assert create_res["package_id"] == "pkg-505"
        assert create_res["status"] == "DRAFT"

    def test_desktop_bridge_direct_jobs_command(self, mock_bridge: DesktopBackendBridge) -> None:
        received_msgs = []
        mock_bridge.message_received.connect(lambda role, content: received_msgs.append((role, content)))

        mock_bridge.submit_text_prompt("/jobs")
        assert wait_until(lambda: len(received_msgs) >= 1)

        role, content = received_msgs[0]
        assert role == "assistant"
        assert "Usage: /jobs <command>" in content
        assert "/jobs verify" in content
        assert "/jobs match" in content


# ==============================================================================
# Checkpoint 2B.7: Everyday Windows Awareness Tests
# ==============================================================================


class TestCheckpoint2B7EverydayWindowsAwareness:
    """Verify battery, disk, CPU %, audio device, network status, and weather."""

    def test_battery_status_tool(self) -> None:
        tool = GetBatteryStatusTool()
        res = tool.execute({})
        assert "has_battery" in res
        assert "ac_connected" in res
        assert "charging" in res
        assert "status_summary" in res

    def test_disk_info_tool(self) -> None:
        tool = GetDiskInfoTool()
        res = tool.execute({})
        assert isinstance(res, list)
        assert len(res) >= 1
        drive = res[0]
        assert "drive" in drive
        assert "total_gb" in drive
        assert "free_gb" in drive
        assert "percent_used" in drive

    def test_cpu_utilization_in_system_info(self) -> None:
        tool = create_default_tool_registry().get("get_system_info")
        assert tool is not None
        info = tool.execute({})
        assert "cpu_count" in info
        assert "ram_total_gb" in info
        assert "ram_percent" in info
        assert "cpu_percent" in info

    def test_audio_status_tool(self) -> None:
        tool = GetAudioStatusTool()
        res = tool.execute({})
        assert "available" in res
        assert "device_name" in res

    def test_network_status_tool(self) -> None:
        tool = GetNetworkStatusTool()
        res = tool.execute({})
        assert "hostname" in res
        assert "local_ip" in res
        assert "internet_accessible" in res
        assert "status" in res

    def test_weather_tool_live_or_mock(self) -> None:
        tool = WeatherTool()
        # Test validation
        with pytest.raises(Exception):
            tool.execute({"location": ""})

        # Test live or mocked execution
        with patch("httpx.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "current_condition": [
                    {
                        "temp_C": "18",
                        "temp_F": "64",
                        "FeelsLikeC": "18",
                        "weatherDesc": [{"value": "Clear"}],
                        "humidity": "55",
                        "windspeedKmph": "10",
                    }
                ],
                "nearest_area": [
                    {
                        "areaName": [{"value": "Tokyo"}],
                        "country": [{"value": "Japan"}],
                    }
                ],
            }
            mock_get.return_value = mock_resp

            res = tool.execute({"location": "Tokyo"})
            assert res["location"] == "Tokyo, Japan"
            assert res["temperature_c"] == "18"
            assert res["condition"] == "Clear"
            assert res["source"] == "wttr.in"


# ==============================================================================
# Checkpoint 2B.8: Complete Desktop Integration & Interactive Authorization
# ==============================================================================


class TestCheckpoint2B8DesktopIntegrationAndSecurity:
    """Verify complete desktop workflow orchestration and Category C authorization gates."""

    def test_category_c_authorization_gate_in_desktop_bridge(self, mock_bridge: DesktopBackendBridge) -> None:
        mock_bridge._turn_worker.turn = mock_bridge._new_text_turn()
        auth_requests = []
        mock_bridge.authorization_requested.connect(lambda prompt, ctx: auth_requests.append((prompt, ctx)))

        # Run authorization in worker thread and approve from test
        def approve_after_signal():
            if wait_until(lambda: len(auth_requests) >= 1, timeout=2.0):
                mock_bridge.resolve_authorization(auth_requests[0][1]["approval_id"], True)

        worker = threading.Thread(target=approve_after_signal)
        worker.start()

        # Check authorization directly via bridge's permission manager
        authorized = mock_bridge.permission_manager.check_authorization(
            tool_name="delete_file",
            category=ToolCategory.CATEGORY_C_CONSEQUENTIAL,
            arguments={"file_path": "critical_doc.pdf"},
            description="Permanently delete critical document",
        )
        worker.join()

        assert authorized is True
        assert len(auth_requests) == 1
        prompt_txt, ctx = auth_requests[0]
        assert "Permanently delete critical document" in prompt_txt

    def test_category_c_authorization_denial_in_desktop_bridge(self, mock_bridge: DesktopBackendBridge) -> None:
        mock_bridge._turn_worker.turn = mock_bridge._new_text_turn()
        auth_requests = []
        mock_bridge.authorization_requested.connect(lambda prompt, ctx: auth_requests.append((prompt, ctx)))

        def deny_after_signal():
            if wait_until(lambda: len(auth_requests) >= 1, timeout=2.0):
                mock_bridge.resolve_authorization(auth_requests[0][1]["approval_id"], False)

        worker = threading.Thread(target=deny_after_signal)
        worker.start()

        with pytest.raises(Exception):
            mock_bridge.permission_manager.check_authorization(
                tool_name="delete_file",
                category=ToolCategory.CATEGORY_C_CONSEQUENTIAL,
                arguments={"file_path": "system.dll"},
                description="Delete system DLL",
            )
        worker.join()
        assert len(auth_requests) == 1
