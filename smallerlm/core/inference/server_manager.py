"""Local inference server manager powered by SERVING_FACTORY."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
import urllib.request

from smallerlm.core.drivers import BaseServingDriver, SERVING_FACTORY


def stop_ollama_models_if_running(port: int = 11434) -> List[str]:
    """If an Ollama daemon is running on localhost, unload any active models and return their names."""
    stopped: List[str] = []
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ps", timeout=0.5) as resp:
            if resp.status != 200:
                return stopped
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return stopped

    for item in data.get("models") or []:
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name:
            continue
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/generate",
                data=json.dumps({"model": name, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5):
                pass
            stopped.append(name)
        except Exception:
            pass
    return stopped


class LocalServerManager:
    def __init__(self) -> None:
        self._active_driver: Optional[BaseServingDriver] = None
        self.active_url: str = ""
        self.backend: str = ""

    def detect_backends(self, include_mock: bool = False) -> Dict[str, bool]:
        drivers = SERVING_FACTORY.all_instances(include_mock=include_mock)
        return {name: drv.detect() for name, drv in drivers.items()}

    def start_backend(
        self,
        backend_id: str,
        model_path_or_id: str,
        port: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        self.stop()
        drv = SERVING_FACTORY.create(backend_id)
        self._active_driver = drv
        self.backend = backend_id
        try:
            self.active_url = drv.start(model_path_or_id, port=port, **kwargs)
        except Exception:
            self.stop()
            raise
        return self.active_url

    def stop(self) -> None:
        if self._active_driver is not None:
            self._active_driver.stop()
            self._active_driver = None
        self.active_url = ""
        self.backend = ""
