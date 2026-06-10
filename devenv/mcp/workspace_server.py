#!/usr/bin/env python3
"""
devenv/mcp/workspace_server.py

A REAL MCP server (not an in-process mock). It runs as its own OS process and
speaks the Model Context Protocol over stdio using newline-delimited JSON-RPC
2.0 — the same wire protocol the official MCP SDK uses for stdio transport.

It implements the MCP method set:
  initialize                  -> capability handshake
  notifications/initialized   -> client ack (no response)
  tools/list                  -> advertise tools + JSON input schemas
  tools/call                  -> execute a tool, return a content result

Tools exposed (a build toolchain for the development environment):
  write_file, read_file, run_tests

Run standalone:
    python devenv/mcp/workspace_server.py <workspace_dir>

IMPORTANT: stdout is the protocol channel. Nothing may be printed to stdout
except JSON-RPC messages; all diagnostics go to stderr.

--- Using the official SDK instead ------------------------------------------
With network access (`pip install mcp`) you can replace this file's transport
loop with the official server SDK while keeping the same tools:

    from mcp.server.fastmcp import FastMCP
    app = FastMCP("workspace")
    @app.tool()
    def write_file(path: str, content: str) -> dict: ...
    app.run()   # stdio transport

The client in client.py talks plain MCP stdio JSON-RPC, so it works against
either this server or any official/third-party MCP server unchanged.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

PROTOCOL_VERSION = "2024-11-05"


def log(*a):
    print("[mcp-server]", *a, file=sys.stderr, flush=True)


class WorkspaceTools:
    def __init__(self, workspace: Path):
        self.ws = workspace
        self.ws.mkdir(parents=True, exist_ok=True)

    def schemas(self):
        return [
            {"name": "write_file",
             "description": "Write a file into the build workspace.",
             "inputSchema": {"type": "object",
                             "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                             "required": ["path", "content"]}},
            {"name": "read_file",
             "description": "Read a file from the workspace.",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}},
                             "required": ["path"]}},
            {"name": "run_tests",
             "description": "Run the generated test suite in the workspace.",
             "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}},
        ]

    def call(self, name, args):
        if name == "write_file":
            p = self.ws / args["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"])
            return {"written": str(p.relative_to(self.ws)), "bytes": len(args["content"])}

        if name == "read_file":
            p = self.ws / args["path"]
            return {"path": args["path"], "content": p.read_text() if p.exists() else None}

        if name == "run_tests":
            target = args.get("target", "c2_detector/test_engine.py")
            try:
                import importlib.util
                has_pytest = importlib.util.find_spec("pytest") is not None
            except Exception:
                has_pytest = False
            cmd = ([sys.executable, "-m", "pytest", "-q", target] if has_pytest
                   else [sys.executable, target])
            env = dict(os.environ, PYTHONPATH=str(self.ws))
            proc = subprocess.run(cmd, cwd=self.ws, capture_output=True, text=True,
                                  timeout=300, env=env)
            return {"returncode": proc.returncode,
                    "runner": "pytest" if has_pytest else "direct",
                    "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-2000:]}

        raise ValueError(f"unknown tool: {name}")


def _ok(rid, result):
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid, code, message):
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def handle(req, tools: WorkspaceTools):
    method = req.get("method")
    rid = req.get("id")

    if method == "initialize":
        return _ok(rid, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "devenv-workspace", "version": "1.0.0"},
        })

    if method == "notifications/initialized":
        return None  # notification: no response

    if method == "tools/list":
        return _ok(rid, {"tools": tools.schemas()})

    if method == "tools/call":
        params = req.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        try:
            result = tools.call(name, args)
            return _ok(rid, {"content": [{"type": "text", "text": json.dumps(result)}],
                             "isError": False})
        except Exception as e:  # tool error surfaced per MCP convention
            return _ok(rid, {"content": [{"type": "text", "text": str(e)}], "isError": True})

    return _err(rid, -32601, f"method not found: {method}")


def main():
    workspace = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd() / "workspace"
    tools = WorkspaceTools(workspace)
    log(f"started, workspace={workspace}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            log("bad json:", e)
            continue
        resp = handle(req, tools)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    log("stdin closed, exiting")


if __name__ == "__main__":
    main()
