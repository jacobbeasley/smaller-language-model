"""Deterministic mock serving driver for app-level tests."""

from __future__ import annotations

from typing import Any, Optional

from smallerlm.core.drivers import BaseServingDriver


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._running = False

    def detect(self) -> bool:
        return True

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        self._running = True
        p = port or self.manifest.default_port
        return f"http://127.0.0.1:{p}/v1"

    def stop(self) -> None:
        self._running = False

    def health_check(self) -> bool:
        return self._running
