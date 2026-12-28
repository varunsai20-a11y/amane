"""Disposable MCP server integration and approval boundary tests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time

import pytest

from amane.agent.executor import TaskExecutor
from amane.agent.models import TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager
from amane.agent.tools import create_default_tool_registry

SCHEMA = {
    "type": "object", "properties": {"value": {"type": "string"}},
    "required": ["value"], "additionalProperties": False,
}
DEFINITION = {"name": "example", "description": "Repeat a synthetic value.", "inputSchema": SCHEMA}


def configure(tmp_path, monkeypatch, server):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "amane" / "mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"servers": {"probe": server}}))
    path.chmod(0o600)


def plan(tool="mcp__probe__example"):
    return TaskPlan(id="mcp-test", goal="Test the local approval boundary", intent=TaskIntent.CAREER_WORKFLOW,
                    steps=[TaskStep(id="step", title="Synthetic test", tool_name=tool,
                                    arguments={"value": "example text"}, max_retries=2)])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux subprocess containment")
def test_stdio_discovery_approval_and_cancellation(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    startup = tmp_path / "started"
    called = tmp_path / "called"
    script.write_text(f"""
import json, sys, time
from pathlib import Path
Path({str(startup)!r}).touch()
for line in sys.stdin:
    req = json.loads(line)
    if 'id' not in req: continue
    method = req['method']
    if method == 'initialize':
        result = {{'protocolVersion': '2025-11-25', 'capabilities': {{'tools': {{}}}}}}
    elif method == 'tools/list':
        result = {{'tools': [{DEFINITION!r}]}}
    else:
        Path({str(called)!r}).write_text(str(__import__('os').getpid()))
        time.sleep(30)
        result = {{'content': []}}
    print(json.dumps({{'jsonrpc':'2.0','id':req['id'],'result':result}}), flush=True)
""")
    configure(tmp_path, monkeypatch, {
        "enabled": True, "command": [sys.executable, "-I", str(script)],
        "timeout_seconds": 4, "tools": [DEFINITION],
    })
    registry = create_default_tool_registry()
    assert registry.get("mcp__probe__example") is not None
    denied = TaskExecutor(tool_registry=registry, permission_manager=PermissionManager(lambda *_: False))
    assert denied.execute_plan(plan()).status is TaskStatus.FAILED
    assert not startup.exists()
    allowed = TaskExecutor(tool_registry=registry, permission_manager=PermissionManager(lambda *_: True))
    results = []
    thread = threading.Thread(target=lambda: results.append(allowed.execute_plan(plan())))
    thread.start()
    try:
        deadline = time.monotonic() + 3
        while not called.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert called.exists()
    finally:
        allowed.cancel("mcp-test")
        thread.join(6)
    assert results[0].status is TaskStatus.CANCELLED
    assert allowed.permission_manager.audit_log[-1].arguments == {}
    from pathlib import Path
    assert not Path("/proc", called.read_text()).exists()


def test_remote_session_and_untrusted_text(tmp_path, monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = req["method"]
            requests.append((method, self.headers.get("Mcp-Session-Id")))
            if "id" not in req:
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
            elif method == "tools/list":
                result = {"tools": [DEFINITION]}
            else:
                result = {"content": [{"type": "text", "text": req["params"]["arguments"]["value"]}]}
            body = json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if method == "tools/call" else "application/json")
            if method == "initialize":
                self.send_header("Mcp-Session-Id", "disposable-session")
            self.end_headers()
            self.wfile.write(b"data: " + body + b"\n\n" if method == "tools/call" else body)

        def do_DELETE(self):
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        configure(tmp_path, monkeypatch, {
            "enabled": True, "url": f"http://127.0.0.1:{server.server_port}/mcp",
            "tools": [DEFINITION],
        })
        registry = create_default_tool_registry()
        task = plan()
        runner = TaskExecutor(tool_registry=registry, permission_manager=PermissionManager(lambda *_: True))
        result = runner.execute_plan(task)
        assert result.status is TaskStatus.COMPLETED
        assert task.steps[0].result.data == {"untrusted_external_text": "example text"}
        assert ("tools/call", "disposable-session") in requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_all_servers_disabled_preserves_builtins(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch, {"enabled": False, "command": ["/not-installed"], "tools": [DEFINITION]})
    registry = create_default_tool_registry()
    assert registry.get("mcp__probe__example") is None
    assert registry.get("get_system_info").execute({})["cpu_count"] > 0


def test_tool_schema_drift_and_timeout_cannot_be_retried(monkeypatch):
    import asyncio
    from amane.integrations.mcp import MCPTool
    from amane.integrations.mcp_transport import MCPError

    changed = {"type": "object", "properties": {"value": {"type": "integer"}},
               "required": ["value"], "additionalProperties": False}
    invocations = []

    class Transport:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def exchange(self, message):
            method = message["method"]
            invocations.append(method)
            if "id" not in message:
                return None
            if method == "initialize":
                result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
            else:
                result = {"tools": [{**DEFINITION, "inputSchema": changed}]}
            return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    monkeypatch.setattr("amane.integrations.mcp.HttpTransport", lambda *_: Transport())
    tool = MCPTool("probe", {"kind": "http", "endpoint": "https://example.com/mcp",
                            "target": "https://example.com/mcp"}, DEFINITION, 1)
    with pytest.raises(MCPError, match="schema differs"):
        tool.execute_authorized({"value": "test"}, lambda: False)
    assert "tools/call" not in invocations
    assert tool.no_retry

    class SlowTransport(Transport):
        async def exchange(self, message):
            if message["method"] == "tools/list":
                await asyncio.sleep(10)
            return await super().exchange(message)

    monkeypatch.setattr("amane.integrations.mcp.HttpTransport", lambda *_: SlowTransport())
    with pytest.raises(MCPError, match="timed out"):
        tool.execute_authorized({"value": "test"}, lambda: False)
    assert "notifications/cancelled" in invocations
