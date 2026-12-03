"""Local inference server manager powered by SERVING_FACTORY."""

from __future__ import annotations

from typing import Any, Dict, Optional

from smallerlm.core.drivers import BaseServingDriver, SERVING_FACTORY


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
        self.active_url = drv.start(model_path_or_id, port=port, **kwargs)
        self._active_driver = drv
        self.backend = backend_id
        return self.active_url

    def stop(self) -> None:
        if self._active_driver is not None:
            self._active_driver.stop()
            self._active_driver = None
        self.active_url = ""
        self.backend = ""
