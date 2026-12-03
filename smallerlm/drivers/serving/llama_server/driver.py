"""llama-server Serving Driver."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, Optional

from smallerlm.core.drivers import BaseServingDriver


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None

    def detect(self) -> bool:
        return bool(shutil.which("llama-server"))

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        self.stop()
        bin_path = shutil.which("llama-server")
        if not bin_path:
            raise RuntimeError("llama-server not found on PATH.")
        p = port or self.manifest.default_port
        ctx_size = int(kwargs.get("ctx_size", 8192))
        self._proc = subprocess.Popen(
            [bin_path, "-m", model_path_or_id, "--port", str(p), "-c", str(ctx_size), "--jinja"],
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
