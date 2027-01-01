"""LLaMA-Factory Driver — Multi-GPU / Full SFT & DPO YAML + CLI runner."""

from __future__ import annotations

import json
from pathlib import Path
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
        ds_file = Path(project.dataset_path).as_posix() if project.dataset_path else "train.jsonl"
        dataset_info = {
            "smallerlm_train": {
                "file_name": ds_file,
                "formatting": "sharegpt",
                "columns": {"messages": "messages"},
                "tags": {
                    "role_tag": "role",
                    "content_tag": "content",
                    "user_tag": "user",
                    "assistant_tag": "assistant",
                    "system_tag": "system",
                },
            }
        }
        low_model = input_model.lower()
        if "gemma" in low_model:
            template = "gemma"
        elif "phi-4" in low_model or "phi4" in low_model:
            template = "phi4"
        elif "llama-3" in low_model or "llama3" in low_model:
            template = "llama3"
        else:
            template = "qwen3"
        yaml_cfg = (
            f"model_name_or_path: {json.dumps(input_model)}\n"
            "stage: sft\n"
            "do_train: true\n"
            "finetuning_type: lora\n"
            f"lora_rank: {preset_cfg.get('lora_r', 32)}\n"
            "dataset: smallerlm_train\n"
            "dataset_dir: .\n"
            f"template: {json.dumps(template)}\n"
            f"cutoff_len: {preset_cfg.get('max_seq_len', 4096)}\n"
            f"output_dir: {json.dumps(output_dir)}\n"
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
            files={
                "llamafactory_train.yaml": yaml_cfg,
                "dataset_info.json": json.dumps(dataset_info, indent=2),
            },
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=3 if smoke_test else 30,
        )
