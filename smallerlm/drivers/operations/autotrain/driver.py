"""Hugging Face AutoTrain Advanced Driver."""

from __future__ import annotations

import json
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
        cfg = {
            "model": input_model,
            "data_path": project.dataset_path or ".",
            "project_name": output_dir,
            "trainer": "sft",
            "quantization": "int4",
            "peft": True,
            "lora_r": preset_cfg.get("lora_r", 32),
            "epochs": 1 if smoke_test else preset_cfg.get("epochs", 2),
        }
        return StageBundle(
            stage_id=stage_id,
            stage_name="Fine-Tune (HF AutoTrain)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=[
                "autotrain", "llm", "--train",
                "--model", input_model,
                "--data-path", project.dataset_path or ".",
                "--project-name", output_dir,
                "--peft", "--quantization", "int4",
            ],
            files={"autotrain_config.json": json.dumps(cfg, indent=2)},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 25,
        )
