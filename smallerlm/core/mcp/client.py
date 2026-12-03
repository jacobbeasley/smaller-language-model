"""Pure-Python JSON-RPC 2.0 MCP Client over stdio and Streamable HTTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional
import urllib.request


class MCPClient:
    """Connects to an MCP server (stdio subprocess or HTTP endpoint)."""

    def __init__(self, server_cfg: Dict[str, Any]) -> None:
        self.cfg = dict(server_cfg)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id = 1
        self._tools_cache: List[Dict[str, Any]] = []

    def _gen_id(self) -> int:
        rid = self._next_id
        self._next_id += 1
        return rid

    def connect(self) -> Dict[str, Any]:
        transport = self.cfg.get("transport", "stdio")
        if transport == "stdio":
            if self.cfg.get("builtin"):
                cmd = [sys.executable, str(Path(__file__).resolve().parent / "builtin_search.py")]
            else:
                cmd = [self.cfg["command"], *self.cfg.get("args", [])]
            env = os.environ.copy()
            env.update(self.cfg.get("env") or {})
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )

        init_resp = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "smallerlm", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized", {})
        return init_resp

    def list_tools(self) -> List[Dict[str, Any]]:
        if self._proc is None and self.cfg.get("transport", "stdio") == "stdio":
            self.connect()
        resp = self._rpc("tools/list", {})
        tools = (resp.get("result") or {}).get("tools", [])
        self._tools_cache = tools
        return tools

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        if self._proc is None and self.cfg.get("transport", "stdio") == "stdio":
            self.connect()
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return f"MCP Error: {resp['error'].get('message', resp['error'])}"
        content = (resp.get("result") or {}).get("content", [])
        parts = [c.get("text", "") for c in content if isinstance(c, dict)]
        return "\n".join(parts)

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if self.cfg.get("transport", "stdio") == "stdio" and self._proc and self._proc.stdin:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

    def _rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": self._gen_id(), "method": method, "params": params}
        transport = self.cfg.get("transport", "stdio")
        if transport == "http":
            url = self.cfg["url"]
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))

        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP stdio process not connected.")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"MCP server closed unexpectedly: {err}")
        return json.loads(line)

    def close(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def mcp_tools_to_openai_tools(mcp_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert MCP tool definitions into OpenAI chat completions `tools` format."""
    out: List[Dict[str, Any]] = []
    for t in mcp_tools:
        out.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema") or {"type": "object", "properties": {}},
            },
        })
    return out
