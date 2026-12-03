"""vLLM Serving Driver."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, Optional

from smallerlm.core.drivers import BaseServingDriver


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None

    def detect(self) -> bool:
        return bool(shutil.which("vllm"))

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        self.stop()
        bin_path = shutil.which("vllm")
        if not bin_path:
            raise RuntimeError("vllm not found on PATH.")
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
