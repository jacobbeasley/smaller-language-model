"""LLaMA-Factory Driver — Multi-GPU / Full SFT & DPO YAML + CLI runner."""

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
        max_steps = 5 if smoke_test else -1
        epochs = 1 if smoke_test else preset_cfg.get("epochs", 2)
        yaml_cfg = (
            f"model_name_or_path: {input_model}\n"
            "stage: sft\n"
            "do_train: true\n"
            "finetuning_type: lora\n"
            f"lora_rank: {preset_cfg.get('lora_r', 32)}\n"
            f"dataset_dir: {project.dataset_path or '.'}\n"
            "template: qwen3\n"
            f"cutoff_len: {preset_cfg.get('max_seq_len', 4096)}\n"
            f"output_dir: {output_dir}\n"
            f"num_train_epochs: {epochs}\n"
            f"max_steps: {max_steps}\n"
            "bf16: true\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Fine-Tune (LLaMA-Factory)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["llamafactory-cli", "train", "llamafactory_train.yaml"],
            files={"llamafactory_train.yaml": yaml_cfg},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 30,
        )
