"""vLLM Serving Driver."""

from __future__ import annotations

import atexit
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional
import urllib.request
import weakref

from smallerlm.core.drivers import BaseServingDriver
from smallerlm.core.env_manager import EnvManager


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._env_mgr = EnvManager()
        self._log_cb: Optional[Callable[[str], None]] = None
        self._port: int = 8000
        self._detached: bool = False
        self_ref = weakref.ref(self)
        atexit.register(lambda ref=self_ref: (drv := ref()) is not None and not drv._detached and drv.stop())

    def _emit_log(self, msg: str) -> None:
        line = f"[vllm] {msg}"
        if self._log_cb:
            self._log_cb(line)
        print(line, file=sys.stderr, flush=True)

    def _tail_process(self, proc: subprocess.Popen[str]) -> None:
        def _reader() -> None:
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    stripped = line.rstrip()
                    if stripped:
                        self._emit_log(stripped)
            except Exception:
                pass

        threading.Thread(target=_reader, daemon=True).start()

    def _resolve_bin(self) -> Optional[str]:
        candidate = self._env_mgr.resolve_cli(self.manifest.env_name or "env_vllm", "vllm")
        if Path(candidate).exists():
            return candidate
        return shutil.which(candidate)

    @staticmethod
    def _is_serving(port: int) -> bool:
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                continue
        return False

    @staticmethod
    def _port_in_use(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", port)) == 0

    def detect(self) -> bool:
        if platform.system() == "Windows":
            return False
        return bool(self._resolve_bin())

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        if platform.system() == "Windows":
            raise RuntimeError("vLLM serving is Linux-only. Use llama_server or ollama on Windows, or dispatch to a Linux remote daemon.")
        self.stop()
        self._log_cb = kwargs.get("log_cb")
        env_name = self.manifest.env_name or "env_vllm"
        bin_path = self._resolve_bin() or self._env_mgr.ensure_binary("vllm", env_name=env_name)
        if not bin_path:
            raise RuntimeError("vllm could not be found or auto-installed.")
        p = port or self.manifest.default_port
        self._port = p
        if self._port_in_use(p):
            raise RuntimeError(f"Port {p} is already in use; choose a different port for vLLM.")
        tool_parser = str(kwargs.get("tool_call_parser", "hermes"))
        cmd = [
            bin_path, "serve", model_path_or_id,
            "--port", str(p),
            "--enable-auto-tool-choice",
            "--tool-call-parser", tool_parser,
        ]
        self._emit_log(f"Starting vLLM on http://127.0.0.1:{p}...")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._tail_process(self._proc)
        timeout_sec = float(kwargs.get("startup_timeout", 120.0))
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited early with code {self._proc.returncode}.")
            if self._is_serving(p):
                self._emit_log(f"Server ready at http://127.0.0.1:{p}/v1")
                return f"http://127.0.0.1:{p}/v1"
            time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"vLLM did not become ready on port {p} within {int(timeout_sec)}s.")

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def health_check(self) -> bool:
        return (self._proc is not None and self._proc.poll() is None) and self._is_serving(self._port)
