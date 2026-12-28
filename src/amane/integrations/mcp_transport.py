"""Bounded MCP JSON-RPC transports for explicitly configured endpoints."""

import asyncio
import contextlib
import json
import os
import signal

import httpx

MAX_MESSAGE = 128 * 1024
PROTOCOL = "2025-11-25"
VERSIONS = {PROTOCOL, "2025-06-18", "2025-03-26"}


class MCPError(RuntimeError):
    """An external service failed without exposing its raw diagnostics."""


def encode(value):
    wire = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(wire) > MAX_MESSAGE:
        raise MCPError("MCP message exceeds the configured limit.")
    return wire


def decode(wire):
    if len(wire) > MAX_MESSAGE:
        raise MCPError("MCP response exceeds the configured limit.")
    try:
        value = json.loads(wire)
    except (ValueError, RecursionError) as exc:
        raise MCPError("Invalid MCP JSON response.") from exc
    if not isinstance(value, dict) or value.get("jsonrpc") != "2.0":
        raise MCPError("Invalid MCP JSON-RPC envelope.")
    return value


class StdioTransport:
    def __init__(self, command, environment):
        self.command = command
        self.environment = environment
        self.process = None

    async def __aenter__(self):
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, env=self.environment, cwd="/",
            start_new_session=True, limit=MAX_MESSAGE,
        )
        return self

    async def __aexit__(self, *_):
        proc = self.process
        # Keep the session leader owned until its process group has been signalled.
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), 1)

    async def exchange(self, message):
        self.process.stdin.write(encode(message) + b"\n")
        await self.process.stdin.drain()
        if "id" not in message:
            return None
        for _ in range(32):
            line = await self.process.stdout.readline()
            if not line:
                break
            reply = decode(line)
            if reply.get("id") == message["id"] and "method" not in reply:
                return reply
            if "method" in reply and "id" in reply:
                self.process.stdin.write(encode({
                    "jsonrpc": "2.0", "id": reply["id"],
                    "error": {"code": -32601, "message": "Client capability unavailable"},
                }) + b"\n")
                await self.process.stdin.drain()
        raise MCPError("No matching MCP response received.")


class HttpTransport:
    """Streamable HTTP POST with bounded JSON or SSE and no redirect following."""

    def __init__(self, endpoint, token):
        self.endpoint = endpoint
        self.headers = {"Accept": "application/json, text/event-stream", "Accept-Encoding": "identity"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=10)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        if "Mcp-Session-Id" in self.headers:
            with contextlib.suppress(httpx.HTTPError, TimeoutError):
                async with asyncio.timeout(.5):
                    async with self.client.stream("DELETE", self.endpoint, headers=self.headers):
                        pass
        await self.client.aclose()

    async def exchange(self, message):
        async with self.client.stream("POST", self.endpoint, headers=self.headers,
                                      content=encode(message)) as response:
            response.raise_for_status()
            session = response.headers.get("Mcp-Session-Id")
            if session is not None and message.get("method") == "initialize":
                if not 0 < len(session) <= 256 or any(not 33 <= ord(c) <= 126 for c in session):
                    raise MCPError("Invalid MCP session identifier.")
                self.headers["Mcp-Session-Id"] = session
            if "id" not in message:
                return None
            media = response.headers.get("content-type", "").split(";")[0].strip().lower()
            body = bytearray()
            consumed = 0
            async for chunk in response.aiter_raw():
                consumed += len(chunk)
                if consumed > MAX_MESSAGE:
                    raise MCPError("MCP response exceeds the configured limit.")
                body.extend(chunk)
                if media == "text/event-stream":
                    # Keep the current event bounded, including fragmented delimiters.
                    body[:] = body.replace(b"\r\n", b"\n")
                    while b"\n\n" in body:
                        event, _, tail = body.partition(b"\n\n")
                        body = bytearray(tail)
                        data = b"\n".join(line[5:].lstrip(b" ") for line in event.splitlines()
                                          if line.startswith(b"data:"))
                        if data:
                            reply = decode(data)
                            if reply.get("id") == message["id"] and "method" not in reply:
                                return reply
                elif media != "application/json":
                    raise MCPError("Unsupported MCP response media type.")
            if media == "application/json":
                return decode(body)
            raise MCPError("MCP stream ended before the matching response.")


class MCPSession:
    def __init__(self, transport):
        self.transport = transport
        self.counter = 0

    async def request(self, method, params=None):
        self.counter += 1
        request_id = self.counter
        try:
            reply = await self.transport.exchange({
                "jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {},
            })
        except asyncio.CancelledError:
            if method != "initialize":
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(.25):
                        await self.transport.exchange({
                            "jsonrpc": "2.0", "method": "notifications/cancelled",
                            "params": {"requestId": request_id, "reason": "Amane cancelled the request"},
                        })
            raise
        if reply.get("id") != request_id or "method" in reply or not isinstance(reply.get("result"), dict):
            raise MCPError("MCP rejected the request or returned an invalid response.")
        return reply["result"]

    async def initialize(self):
        reply = await self.request("initialize", {
            "protocolVersion": PROTOCOL, "capabilities": {},
            "clientInfo": {"name": "Amane", "version": "2.0"},
        })
        version = reply.get("protocolVersion")
        capabilities = reply.get("capabilities")
        if version not in VERSIONS or not isinstance(capabilities, dict) or "tools" not in capabilities:
            raise MCPError("Unsupported MCP version or missing tools capability.")
        if isinstance(self.transport, HttpTransport):
            self.transport.headers["MCP-Protocol-Version"] = version
        await self.transport.exchange({"jsonrpc": "2.0", "method": "notifications/initialized"})
