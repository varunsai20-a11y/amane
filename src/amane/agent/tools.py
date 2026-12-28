"""Tool registry, validation, and standard tool definitions for Amane Agent (Milestones 6.1, 6.2, 7.2 & Checkpoint 2B.4–2B.7).

Provides:
- BaseTool abstraction with JSON Schema validation and type coercion
- ToolRegistry with lookup, validation, and LLM prompt generation
- Built-in Category A (Read-only) tools: web_search, read_file, list_directory, get_system_info
- Built-in Category B (Reversible local) tools: write_draft_file, create_directory
- Factory function create_default_tool_registry() registering standard, Windows, and career tools
"""

from __future__ import annotations

import abc
import ctypes
from ctypes import wintypes
import json
import os
import platform
import sys
import time
from typing import Any

from amane.agent.file_access import AgentFileAccess
from amane.agent.permissions import ToolCategory


class ToolError(Exception):
    """Base exception for tool-related failures."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail schema validation."""


class ToolNotFoundError(ToolError):
    """Raised when an unregistered tool is requested."""


class BaseTool(abc.ABC):
    """Abstract base class for all agent tools."""

    name: str = ""
    description: str = ""
    category: ToolCategory = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema: dict[str, Any] = {}

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and coerce arguments according to parameters_schema."""
        if not isinstance(arguments, dict):
            raise ToolValidationError(f"Arguments must be a dict, got {type(arguments).__name__}")

        schema = self.parameters_schema or {}
        required = schema.get("required", [])
        for prop in required:
            if prop not in arguments or arguments[prop] is None:
                raise ToolValidationError(f"Missing required parameter '{prop}' for tool '{self.name}'.")

        properties = schema.get("properties", {})
        cleaned: dict[str, Any] = {}

        for key, val in arguments.items():
            if key in properties:
                prop_type = properties[key].get("type")
                if prop_type == "integer":
                    try:
                        cleaned[key] = int(val)
                    except (ValueError, TypeError):
                        raise ToolValidationError(f"Parameter '{key}' must be an integer, got {val!r}")
                elif prop_type == "number":
                    try:
                        cleaned[key] = float(val)
                    except (ValueError, TypeError):
                        raise ToolValidationError(f"Parameter '{key}' must be a number, got {val!r}")
                elif prop_type == "boolean":
                    if isinstance(val, bool):
                        cleaned[key] = val
                    elif isinstance(val, str):
                        cleaned[key] = val.lower() in ("true", "1", "yes")
                    else:
                        cleaned[key] = bool(val)
                elif prop_type == "string":
                    cleaned[key] = str(val) if val is not None else None
                else:
                    cleaned[key] = val
            else:
                cleaned[key] = val

        return cleaned

    @abc.abstractmethod
    def execute(self, arguments: dict[str, Any]) -> Any:
        """Execute the tool with validated arguments."""
        pass


class ToolRegistry:
    """Manages available agent tools and validates tool execution requests."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        if not tool.name:
            raise ValueError("Tool name must not be empty.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        """Retrieve a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        """Return list of all registered tools."""
        return list(self._tools.values())

    def validate_call(self, tool_name: str, arguments: dict[str, Any]) -> tuple[BaseTool, dict[str, Any]]:
        """Verify tool is registered and arguments adhere to its schema."""
        tool = self.get(tool_name)
        if tool is None:
            raise ToolNotFoundError(f"Tool '{tool_name}' is not registered.")
        return tool, tool.validate(arguments)

    def format_tools_prompt(self) -> str:
        """Generate a description of available tools for LLM prompts."""
        lines = ["[Available Tools]"]
        for tool in self._tools.values():
            schema_json = json.dumps(tool.parameters_schema.get("properties", {}))
            lines.append(f"- {tool.name} (Category: {tool.category.value}): {tool.description}")
            lines.append(f"  Parameters: {schema_json}")
        lines.append("[End of Available Tools]")
        return "\n".join(lines)


# ==============================================================================
# Standard Agent Tools
# ==============================================================================


class WebSearchTool(BaseTool):
    """Tool for querying external web search providers."""

    name = "web_search"
    description = "Searches the web for up-to-date information, news, or articles."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query string."},
            "max_results": {"type": "integer", "description": "Maximum number of results to retrieve."},
        },
        "required": ["query"],
    }

    def __init__(self, search_provider: Any = None) -> None:
        self.search_provider = search_provider

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        query = arguments["query"]
        max_results = arguments.get("max_results", 5)

        if self.search_provider is not None:
            results = self.search_provider.search(query, count=max_results)
            return [
                {
                    "title": r.title,
                    "url": r.url,
                    "snippet": r.description,
                }
                for r in results
            ]
        return [
            {
                "title": f"Search result for '{query}'",
                "url": "https://example.com/search",
                "snippet": f"Web search provider is not configured. Query: '{query}'.",
            }
        ]


class FileTool(BaseTool):
    def __init__(self, file_access: AgentFileAccess | None = None) -> None:
        self.file_access = file_access or AgentFileAccess()


class ReadFileTool(FileTool):
    """Safely reads the contents of a local file."""

    name = "read_file"
    description = "Reads text content from a local file safely."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the file to read."},
        },
        "required": ["file_path"],
    }

    def execute(self, arguments: dict[str, Any]) -> str:
        return self.file_access.file(arguments["file_path"])


class ListDirectoryTool(FileTool):
    """Lists files and directories in a given path."""

    name = "list_directory"
    description = "Lists files and subdirectories in a local directory."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "directory_path": {"type": "string", "description": "Directory path to inspect."},
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        return self.file_access.listing(arguments.get("directory_path", "."))


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _filetime_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _sample_cpu_percent(sample_interval: float = 0.08) -> float | None:
    """Sample real-time CPU % load on Windows via GetSystemTimes."""
    if sys.platform == "linux":
        import psutil

        return psutil.cpu_percent(interval=sample_interval)
    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        idle1 = _FILETIME()
        kernel1 = _FILETIME()
        user1 = _FILETIME()
        if not kernel32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kernel1), ctypes.byref(user1)):
            return None

        time.sleep(sample_interval)

        idle2 = _FILETIME()
        kernel2 = _FILETIME()
        user2 = _FILETIME()
        if not kernel32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kernel2), ctypes.byref(user2)):
            return None

        idle_delta = _filetime_to_int(idle2) - _filetime_to_int(idle1)
        kernel_delta = _filetime_to_int(kernel2) - _filetime_to_int(kernel1)
        user_delta = _filetime_to_int(user2) - _filetime_to_int(user1)

        total_sys = kernel_delta + user_delta
        if total_sys <= 0:
            return 0.0

        cpu_load = ((total_sys - idle_delta) / total_sys) * 100.0
        return round(max(0.0, min(100.0, cpu_load)), 1)
    except Exception:
        return None


class GetSystemInfoTool(BaseTool):
    """Retrieves host hardware and system specifications."""

    name = "get_system_info"
    description = "Retrieves host system information including OS, CPU, and RAM. On Linux, request diagnostics for temperature, swap, and NVIDIA GPU readings."
    category = ToolCategory.CATEGORY_A_READ_ONLY
    parameters_schema = {
        "type": "object",
        "properties": {
            "diagnostics": {
                "type": "boolean", "description": "Include optional Linux temperature, swap and NVIDIA telemetry.",
            },
        },
        "required": [],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        info: dict[str, Any] = {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_model": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "x86_64 Processor"),
            "cpu_count": os.cpu_count() or 1,
        }

        if sys.platform == "linux":
            try:
                os_release = platform.freedesktop_os_release()
                distro = os_release.get("PRETTY_NAME")
                if distro:
                    info["os"] = f"{distro} (Linux {platform.release()})"
            except (OSError, AttributeError):
                pass
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                    for line in cpuinfo:
                        key, separator, value = line.partition(":")
                        if separator and key.strip() in ("model name", "Hardware"):
                            info["cpu_model"] = value.strip()
                            break
            except OSError:
                pass

        # Real-time CPU % load
        cpu_load = _sample_cpu_percent()
        info["cpu_percent"] = cpu_load

        # Windows GlobalMemoryStatusEx for RAM
        if sys.platform == "win32":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
                avail_gb = round(stat.ullAvailPhys / (1024 ** 3), 2)
                info["ram_total_gb"] = total_gb
                info["ram_available_gb"] = avail_gb
                info["ram_percent"] = stat.dwMemoryLoad
        elif sys.platform == "linux":
            import psutil

            memory = psutil.virtual_memory()
            info["ram_total_gb"] = round(memory.total / 1024**3, 2)
            info["ram_available_gb"] = round(memory.available / 1024**3, 2)
            info["ram_percent"] = memory.percent
            if arguments.get("diagnostics"):
                from amane.agent.linux_diagnostics import collect_linux_hardware_diagnostics

                info.update(collect_linux_hardware_diagnostics())

        return info


class WriteDraftFileTool(FileTool):
    """Write content to a draft file on the local filesystem (Category B: Reversible Local)."""

    name = "write_draft_file"
    description = "Writes content to a draft file on the local filesystem."
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Destination file path."},
            "content": {"type": "string", "description": "Text content to write."},
        },
        "required": ["file_path", "content"],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.file_access.file(arguments["file_path"], content=arguments["content"])


class CreateDirectoryTool(FileTool):
    """Create a local folder (Category B: Reversible Local)."""

    name = "create_directory"
    description = "Creates a directory on the local filesystem."
    category = ToolCategory.CATEGORY_B_REVERSIBLE
    parameters_schema = {
        "type": "object",
        "properties": {
            "directory_path": {"type": "string", "description": "Directory path to create."},
        },
        "required": ["directory_path"],
    }

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.file_access.mkdir(arguments["directory_path"])


def create_default_tool_registry(
    search_provider: Any = None,
    career_repository: Any = None,
    matching_service: Any = None,
    file_access: AgentFileAccess | None = None,
) -> ToolRegistry:
    """Factory creating and populating the standard ToolRegistry with all capabilities."""
    from amane.agent.windows_tools import (
        AppDiscoveryTool,
        DeleteFileTool,
        FileSearchTool,
        GetAudioStatusTool,
        GetBatteryStatusTool,
        GetDiskInfoTool,
        GetNetworkStatusTool,
        GetSystemTimeTool,
        LaunchApplicationTool,
        ProcessListTool,
        WeatherTool,
    )
    from amane.agent.code_tools import InspectPythonSourceTool
    from amane.agent.career_tools import (
        ApplicationPackageTool,
        CVTailorTool,
        JobDetailTool,
        JobMatchTool,
        JobSearchTool,
        JobVerifyTool,
        JobsExecuteTool,
    )

    registry = ToolRegistry()
    registry.register(WebSearchTool(search_provider=search_provider))
    file_access = file_access or AgentFileAccess()
    registry.register(ReadFileTool(file_access))
    registry.register(ListDirectoryTool(file_access))
    registry.register(InspectPythonSourceTool(file_access))
    registry.register(GetSystemInfoTool())
    registry.register(WriteDraftFileTool(file_access))
    registry.register(CreateDirectoryTool(file_access))
    registry.register(ProcessListTool())
    registry.register(AppDiscoveryTool())
    registry.register(FileSearchTool(file_access))
    registry.register(LaunchApplicationTool())
    registry.register(DeleteFileTool(file_access))
    registry.register(GetSystemTimeTool())
    registry.register(GetBatteryStatusTool())
    registry.register(GetDiskInfoTool())
    registry.register(GetAudioStatusTool())
    registry.register(GetNetworkStatusTool())
    registry.register(WeatherTool())
    registry.register(JobSearchTool(repository=career_repository))
    registry.register(JobDetailTool(repository=career_repository))
    registry.register(JobMatchTool(repository=career_repository, matching_service=matching_service))
    registry.register(JobVerifyTool(repository=career_repository))
    registry.register(CVTailorTool(repository=career_repository))
    registry.register(ApplicationPackageTool(repository=career_repository))
    registry.register(JobsExecuteTool(repository=career_repository))
    from amane.integrations.mcp import register_configured_tools

    register_configured_tools(registry)
    return registry
