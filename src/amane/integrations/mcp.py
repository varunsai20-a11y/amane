"""Opt-in external tools, integrated into Amane's central approval path."""

import asyncio
import contextlib
import logging
import math
import os
from pathlib import Path
import re
import stat
import sys
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from amane.agent.permissions import ToolCategory
from amane.agent.tools import BaseTool, ToolValidationError
from amane.integrations.mcp_transport import (
    MAX_MESSAGE, HttpTransport, MCPError, MCPSession, StdioTransport, encode,
)
from amane.paths import config_dir

logger = logging.getLogger(__name__)
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,47}\Z")
ENV_NAME = re.compile(r"AMANE_MCP_[A-Z0-9_]{1,48}\Z")
_active_calls = BoundedSemaphore(2)
TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}


def supported_schema(schema):
    """Accept a deliberately small schema subset and fail closed on other keywords."""
    if not isinstance(schema, dict) or set(schema) - {"type", "properties", "required", "additionalProperties"}:
        raise MCPError("Unsupported MCP object schema.")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if (schema.get("type") != "object" or not isinstance(properties, dict) or len(properties) > 24
            or not isinstance(required, list) or any(not isinstance(key, str) or key not in properties for key in required)
            or schema.get("additionalProperties", False) is not False):
        raise MCPError("MCP tools must use a closed scalar input schema.")
    for key, field in properties.items():
        if (not NAME.fullmatch(key) or not isinstance(field, dict)
                or set(field) - {"type", "description"} or field.get("type") not in TYPES):
            raise MCPError("Unsupported MCP input field.")
    return {
        "type": "object",
        "properties": {key: {"type": field["type"]} for key, field in properties.items()},
        "required": sorted(set(required)),
        "additionalProperties": False,
    }


class MCPTool(BaseTool):
    category = ToolCategory.CATEGORY_C_CONSEQUENTIAL
    external_result = True
    no_retry = True
    private_audit_arguments = True

    def __init__(self, alias, transport, spec, timeout):
        self.remote_name = spec["name"]
        if not NAME.fullmatch(self.remote_name):
            raise MCPError("Invalid MCP tool name.")
        self.name = f"mcp__{alias}__{self.remote_name}"
        self.description = spec["description"]
        if not isinstance(self.description, str) or not self.description.strip() or len(self.description) > 400:
            raise MCPError("A local MCP tool description is required.")
        self.parameters_schema = supported_schema(spec["inputSchema"])
        self.timeout = timeout
        self._transport = transport
        self.approval_description = f"Send the shown arguments to external MCP server {alias}: {transport['target']}"

    def validate(self, arguments):
        fields = self.parameters_schema["properties"]
        if (not isinstance(arguments, dict) or set(arguments) - set(fields)
                or set(self.parameters_schema["required"]) - set(arguments)):
            raise ToolValidationError("MCP arguments do not match the configured fields.")
        for key, value in arguments.items():
            if (type(value) not in TYPES[fields[key]["type"]] or
                    (type(value) is str and len(value) > 4096) or
                    (type(value) is float and not math.isfinite(value)) or
                    (type(value) is int and abs(value) > 2**53 - 1)):
                raise ToolValidationError(f"Invalid MCP argument for {key}.")
        encode(arguments)
        return dict(arguments)

    def execute(self, arguments):
        raise MCPError("External MCP tools require the agent executor's approval path.")

    def execute_authorized(self, arguments, is_cancelled):
        if not _active_calls.acquire(blocking=False):
            raise MCPError("The MCP concurrency limit is active.")
        try:
            return asyncio.run(self._bounded_call(arguments, is_cancelled))
        except TimeoutError:
            raise MCPError("MCP request timed out.") from None
        except MCPError:
            raise
        except Exception:
            raise MCPError("MCP transport or server failed.") from None
        finally:
            _active_calls.release()

    async def _bounded_call(self, arguments, is_cancelled):
        if is_cancelled():
            raise MCPError("MCP request cancelled.")
        task = asyncio.create_task(self._call(arguments))
        try:
            async with asyncio.timeout(self.timeout):
                while not task.done():
                    if is_cancelled():
                        raise MCPError("MCP request cancelled.")
                    await asyncio.wait({task}, timeout=.05)
                return task.result()
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _call(self, arguments):
        config = self._transport
        if config["kind"] == "stdio":
            environment = {key: os.environ[key] for key in ("LANG", "LC_ALL", "LC_CTYPE") if key in os.environ}
            environment["PATH"] = "/usr/bin:/bin"
            transport = StdioTransport(config["command"], environment)
        else:
            token_name = config.get("token_env")
            token = os.environ.get(token_name) if token_name else None
            if token_name and not token:
                raise MCPError("Configured MCP credential is not available.")
            transport = HttpTransport(config["endpoint"], token)
        async with transport:
            session = MCPSession(transport)
            await session.initialize()
            advertised = None
            cursor = None
            seen_cursors = set()
            for _ in range(8):
                page = await session.request("tools/list", {"cursor": cursor} if cursor else {})
                tools = page.get("tools")
                if not isinstance(tools, list) or len(tools) > 128:
                    raise MCPError("Invalid MCP tool discovery page.")
                matching = [item for item in tools if isinstance(item, dict) and item.get("name") == self.remote_name]
                for item in matching:
                    if advertised is not None:
                        raise MCPError("Ambiguous remote MCP tool identity.")
                    advertised = supported_schema(item.get("inputSchema"))
                cursor = page.get("nextCursor")
                if cursor is None:
                    break
                if not isinstance(cursor, str) or not cursor or len(cursor) > 1024 or cursor in seen_cursors:
                    raise MCPError("Invalid MCP discovery cursor.")
                seen_cursors.add(cursor)
            else:
                raise MCPError("MCP tool discovery exceeded its page limit.")
            if advertised != self.parameters_schema:
                raise MCPError("MCP tool missing or its input schema differs from the approved configuration.")
            result = await session.request("tools/call", {"name": self.remote_name, "arguments": arguments})
            if result.get("isError") or not isinstance(result.get("content"), list):
                raise MCPError("MCP tool reported failure or returned invalid content.")
            texts = [block["text"] for block in result["content"]
                     if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)]
            return {"untrusted_external_text": "\n".join(texts)[:8192]}


def _transport_config(server):
    if "command" in server and "url" not in server:
        command = server["command"]
        if (sys.platform != "linux" or not isinstance(command, list) or not 1 <= len(command) <= 20
                or any(not isinstance(arg, str) or len(arg) > 2048 or "\x00" in arg for arg in command)
                or not Path(command[0]).is_absolute()):
            raise MCPError("Local MCP requires Linux and an absolute executable with explicit arguments.")
        return {"kind": "stdio", "command": command, "target": command[0]}
    if "url" in server and "command" not in server:
        endpoint = server["url"]
        if not isinstance(endpoint, str) or len(endpoint) > 1024 or any(ord(c) < 33 for c in endpoint):
            raise MCPError("Invalid configured MCP endpoint.")
        url = urlsplit(endpoint)
        loopback = url.hostname in {"127.0.0.1", "::1"}
        if (not url.hostname or url.username is not None or url.password is not None
                or url.query or url.fragment or (url.scheme != "https" and not (url.scheme == "http" and loopback))):
            raise MCPError("MCP endpoints require HTTPS or literal loopback HTTP, without URL credentials.")
        token_env = server.get("token_env")
        if token_env is not None and (not isinstance(token_env, str) or not ENV_NAME.fullmatch(token_env)):
            raise MCPError("MCP credential must name a dedicated AMANE_MCP_ environment variable.")
        return {"kind": "http", "endpoint": endpoint, "target": endpoint, "token_env": token_env}
    raise MCPError("Configure exactly one MCP transport.")


def register_configured_tools(registry):
    """Read private local metadata only. Disabled servers never start or connect."""
    import json

    path = config_dir() / "mcp.json"
    try:
        if not path.exists():
            return
        if os.name == "posix":
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stream = os.fdopen(descriptor, "rb")
        else:
            stream = path.open("rb")
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and
                    (info.st_uid != os.getuid() or info.st_mode & 0o077)):
                raise MCPError("MCP configuration must be private and owned by the user.")
            wire = stream.read(MAX_MESSAGE + 1)
        if len(wire) > MAX_MESSAGE:
            raise MCPError("MCP configuration exceeds its size limit.")
        config = json.loads(wire)
        servers = config.get("servers", {}) if isinstance(config, dict) else {}
        if not isinstance(servers, dict) or len(servers) > 12:
            raise MCPError("Invalid MCP server configuration.")
    except (OSError, ValueError, MCPError, RecursionError):
        logger.warning("MCP configuration unavailable or invalid. Built-in tools remain available.")
        return
    for alias, server in servers.items():
        if not isinstance(server, dict) or server.get("enabled") is not True:
            continue
        try:
            if not NAME.fullmatch(alias) or "__" in alias:
                raise MCPError("Invalid MCP server identifier.")
            transport = _transport_config(server)
            timeout = server.get("timeout_seconds", 12)
            specs = server.get("tools", [])
            if type(timeout) not in (int, float) or not 1 <= timeout <= 30 or not isinstance(specs, list) or len(specs) > 24:
                raise MCPError("Invalid MCP tool list or timeout.")
            tools = [MCPTool(alias, transport, spec, timeout) for spec in specs]
            names = {tool.name for tool in tools}
            if len(names) != len(tools) or any(registry.get(name) is not None for name in names):
                raise MCPError("Conflicting MCP tool name.")
            for tool in tools:
                registry.register(tool)
        except (KeyError, TypeError, ValueError, MCPError):
            logger.warning("An enabled MCP server has invalid local metadata and was skipped.")
