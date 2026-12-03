"""Ollama Serving Driver."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Optional
import urllib.request

from smallerlm.core.drivers import BaseServingDriver
from smallerlm.core.env_manager import EnvManager


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._env_mgr = EnvManager()

    def _resolve_bin(self) -> Optional[str]:
        candidate = self._env_mgr.resolve_cli("", "ollama")
        if Path(candidate).exists():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
        win_default = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        return str(win_default) if win_default.exists() else None

    @staticmethod
    def _is_serving(port: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=1) as resp:
                return resp.status == 200
        except Exception:
            return False

    def detect(self) -> bool:
        return bool(self._resolve_bin()) or self._is_serving(self.manifest.default_port)

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        p = port or self.manifest.default_port
        if not self._is_serving(p):
            bin_path = self._resolve_bin() or self._env_mgr.ensure_binary("ollama")
            if not bin_path:
                raise RuntimeError("ollama could not be found or auto-installed.")
            env = os.environ.copy()
            env["OLLAMA_HOST"] = f"127.0.0.1:{p}"
            self._proc = subprocess.Popen(
                [bin_path, "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            for _ in range(30):
                if self._is_serving(p):
                    break
                time.sleep(0.5)
        if kwargs.get("pull_if_missing", False):
            bin_path = self._resolve_bin()
            if bin_path and model_path_or_id:
                env = os.environ.copy()
                env["OLLAMA_HOST"] = f"127.0.0.1:{p}"
                subprocess.run([bin_path, "pull", model_path_or_id], env=env, check=False)
        return f"http://localhost:{p}/v1"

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
