"""Template Driver — copy this folder to add a new ML operation, compute, or serving driver."""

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
            stage_name=self.display_name,
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run.py"],
            files={"run.py": f"print('Running {self.name} on {input_model}')\n"},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=self.requires_gpu,
            estimated_minutes=2 if smoke_test else 15,
        )
