"""
devenv/mcp/client.py

A REAL MCP client. It spawns the workspace server as a separate OS process and
communicates with it over stdio using newline-delimited JSON-RPC 2.0 — the
actual MCP stdio transport, not an in-process function call.

Lifecycle (MCP handshake):
    initialize  ->  notifications/initialized  ->  tools/list / tools/call

Usage (context-managed so the server process is always cleaned up):
    with MCPClient() as mcp:
        mcp.list_tools()
        mcp.call("write_file", {"path": "...", "content": "..."})

--- Using the official SDK instead ------------------------------------------
With network access (`pip install mcp`) swap the transport for the official
async client without changing callers:

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    async with stdio_client(StdioServerParameters(command=sys.executable,
            args=[SERVER])) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            await s.call_tool("write_file", {...})
"""

import json
import subprocess
import sys
from pathlib import Path

SERVER_SCRIPT = Path(__file__).resolve().parent / "workspace_server.py"
DEFAULT_WORKSPACE = Path(__file__).resolve().parent.parent.parent / "workspace"
PROTOCOL_VERSION = "2024-11-05"


class MCPError(RuntimeError):
    pass


class MCPClient:
    """Synchronous MCP stdio client over a spawned server subprocess."""

    def __init__(self, server_script: Path = SERVER_SCRIPT, workspace: Path = DEFAULT_WORKSPACE):
        self.proc = subprocess.Popen(
            [sys.executable, str(server_script), str(workspace)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._id = 0
        self._tools = {}
        self._initialize()

    # ---- transport ----------------------------------------------------------
    def _rpc(self, method, params=None, notify=False):
        self._id += 1
        msg = {"jsonrpc": "2.0", "method": method}
        if not notify:
            msg["id"] = self._id
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise MCPError(f"server closed connection. stderr: {err}")
        resp = json.loads(line)
        if "error" in resp:
            raise MCPError(resp["error"])
        return resp.get("result", {})

    # ---- MCP lifecycle ------------------------------------------------------
    def _initialize(self):
        info = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "devenv-build", "version": "1.0.0"},
        })
        self.server_info = info.get("serverInfo", {})
        self._rpc("notifications/initialized", notify=True)
        self._tools = {t["name"]: t for t in self.list_tools()}

    # ---- MCP tool surface ---------------------------------------------------
    def list_tools(self):
        return self._rpc("tools/list")["tools"]

    def available_tools(self):
        return list(self._tools.keys())

    def call(self, tool, args):
        if self._tools and tool not in self._tools:
            raise MCPError(f"tool '{tool}' not advertised by server")
        result = self._rpc("tools/call", {"name": tool, "arguments": args or {}})
        content = result.get("content", [])
        text = content[0]["text"] if content else "{}"
        if result.get("isError"):
            raise MCPError(f"tool '{tool}' failed: {text}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    # ---- cleanup ------------------------------------------------------------
    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def client_factory(workspace: Path = DEFAULT_WORKSPACE):
    """Returns a callable producing fresh MCP clients (one server process each).
    Used so parallel builder agents each get an isolated, thread-safe connection."""
    return lambda: MCPClient(workspace=workspace)
