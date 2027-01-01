"""Deterministic mock operation driver for app-level tests."""

from __future__ import annotations

from typing import Any, Dict

from smallerlm.config.schema import ProjectConfig, StageBundle
from smallerlm.core.drivers import BaseOperationDriver


class Driver(BaseOperationDriver):
    def build_stage_bundle(
        self,
        project: ProjectConfig,
        stage_id: str,
        input_model: str,
        output_dir: str,
        preset_cfg: Dict[str, Any],
        smoke_test: bool = False,
    ) -> StageBundle:
        return StageBundle(
            stage_id=stage_id,
            stage_name=f"Mock Stage ({input_model})",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "mock_op.py"],
            files={"mock_op.py": f"print('mock op on {input_model}')\n"},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=False,
            estimated_minutes=1,
        )
