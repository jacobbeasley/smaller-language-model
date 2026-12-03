"""Ollama Serving Driver."""

from __future__ import annotations

import shutil
from typing import Any, Optional
import urllib.request

from smallerlm.core.drivers import BaseServingDriver


class Driver(BaseServingDriver):
    def detect(self) -> bool:
        if shutil.which("ollama"):
            return True
        try:
            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        p = port or self.manifest.default_port
        return f"http://localhost:{p}/v1"

    def stop(self) -> None:
        pass
