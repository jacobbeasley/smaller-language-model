"""Pure-Python JSON-RPC 2.0 MCP Client over stdio and Streamable HTTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional
import urllib.request


class MCPClient:
    """Connects to an MCP server (stdio subprocess or HTTP endpoint)."""

    def __init__(self, server_cfg: Dict[str, Any]) -> None:
        self.cfg = dict(server_cfg)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id = 1
        self._tools_cache: List[Dict[str, Any]] = []
        self._stderr_lines: List[str] = []
        self._stdout_queue: queue.Queue[Optional[str]] = queue.Queue()

    def _gen_id(self) -> int:
        rid = self._next_id
        self._next_id += 1
        return rid

    def connect(self) -> Dict[str, Any]:
        transport = self.cfg.get("transport", "stdio")
        if transport == "stdio":
            if self.cfg.get("builtin"):
                if getattr(sys, "frozen", False):
                    cmd = [sys.executable, "--run-builtin-mcp-search"]
                else:
                    cmd = [sys.executable, str(Path(__file__).resolve().parent / "builtin_search.py")]
            else:
                cmd = [self.cfg["command"], *self.cfg.get("args", [])]
            env = os.environ.copy()
            env.update(self.cfg.get("env") or {})
            env.setdefault("PYTHONUTF8", "1")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            self._stderr_lines = []
            self._stdout_queue = queue.Queue()
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self._start_readers()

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

    def _start_readers(self) -> None:
        proc = self._proc
        if proc is None:
            return

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    self._stdout_queue.put(line)
            finally:
                self._stdout_queue.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    self._stderr_lines.append(line.rstrip())
                    if len(self._stderr_lines) > 200:
                        self._stderr_lines = self._stderr_lines[-200:]
            except Exception:
                pass

        threading.Thread(target=_read_stdout, daemon=True).start()
        threading.Thread(target=_read_stderr, daemon=True).start()

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        transport = self.cfg.get("transport", "stdio")
        if transport == "http":
            try:
                req = urllib.request.Request(
                    self.cfg["url"],
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10):
                    pass
            except Exception:
                pass
            return
        if self._proc and self._proc.stdin:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

    def _rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
        req_id = self._gen_id()
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        transport = self.cfg.get("transport", "stdio")
        if transport == "http":
            url = self.cfg["url"]
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP stdio process not connected.")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        while True:
            try:
                line = self._stdout_queue.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError(f"MCP server timed out waiting for response to '{method}'.") from exc
            if line is None:
                err = "\n".join(self._stderr_lines[-20:])
                raise RuntimeError(f"MCP server closed unexpectedly: {err}")
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            # Skip asynchronous server notifications until our matching response arrives.
            if isinstance(msg, dict) and msg.get("id") == req_id:
                return msg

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
