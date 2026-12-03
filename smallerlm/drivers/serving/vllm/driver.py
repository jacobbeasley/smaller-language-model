"""vLLM Serving Driver."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

from smallerlm.core.drivers import BaseServingDriver
from smallerlm.core.env_manager import EnvManager


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._env_mgr = EnvManager()

    def _resolve_bin(self) -> Optional[str]:
        candidate = self._env_mgr.resolve_cli(self.manifest.env_name or "env_vllm", "vllm")
        if Path(candidate).exists():
            return candidate
        return shutil.which(candidate)

    def detect(self) -> bool:
        return bool(self._resolve_bin())

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        self.stop()
        env_name = self.manifest.env_name or "env_vllm"
        bin_path = self._resolve_bin() or self._env_mgr.ensure_binary("vllm", env_name=env_name)
        if not bin_path:
            raise RuntimeError("vllm could not be found or auto-installed.")
        p = port or self.manifest.default_port
        self._proc = subprocess.Popen(
            [bin_path, "serve", model_path_or_id, "--port", str(p), "--enable-auto-tool-choice"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return f"http://127.0.0.1:{p}/v1"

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
        return self._proc is not None and self._proc.poll() is None
