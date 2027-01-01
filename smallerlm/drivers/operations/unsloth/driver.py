"""Unsloth Driver — Fast single-GPU QLoRA/SFT/DPO + native GGUF export."""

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
            "model_id": input_model,
            "dataset_path": project.dataset_path,
            "output_dir": output_dir,
            "max_seq_length": preset_cfg.get("max_seq_len", 4096),
            "lora_r": preset_cfg.get("lora_r", 32),
            "epochs": 1 if smoke_test else preset_cfg.get("epochs", 2),
            "max_steps": 5 if smoke_test else -1,
            "export_gguf": "GGUF" in project.target_runtime,
            "quantization_method": preset_cfg.get("quant_bits", "Q4_K_M").lower(),
            "load_in_4bit": True,
        }
        script = (
            "import json\n"
            "import shutil\n"
            "from pathlib import Path\n"
            "cfg = json.loads(Path('unsloth_config.json').read_text(encoding='utf-8'))\n"
            "if not cfg.get('dataset_path'):\n"
            "    raise ValueError('[Unsloth] dataset_path is required for fine-tuning.')\n"
            "print(f\"[Unsloth] Training {cfg['model_id']} (r={cfg['lora_r']}, steps={cfg['max_steps']})\")\n"
            "from unsloth import FastLanguageModel\n"
            "from datasets import load_dataset\n"
            "from trl import SFTTrainer\n"
            "from transformers import TrainingArguments\n"
            "model, tokenizer = FastLanguageModel.from_pretrained(\n"
            "    model_name=cfg['model_id'],\n"
            "    max_seq_length=cfg['max_seq_length'],\n"
            "    load_in_4bit=cfg['load_in_4bit'],\n"
            ")\n"
            "model = FastLanguageModel.get_peft_model(\n"
            "    model, r=cfg['lora_r'],\n"
            "    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],\n"
            "    lora_alpha=cfg['lora_r'] * 2, lora_dropout=0, bias='none',\n"
            ")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "if cfg['dataset_path']:\n"
            "    ds = load_dataset('json', data_files=cfg['dataset_path'], split='train')\n"
            "    args = TrainingArguments(\n"
            "        output_dir=str(out),\n"
            "        num_train_epochs=cfg['epochs'],\n"
            "        max_steps=cfg['max_steps'] if cfg['max_steps'] > 0 else -1,\n"
            "        per_device_train_batch_size=2,\n"
            "        learning_rate=2e-4,\n"
            "        warmup_steps=5,\n"
            "        lr_scheduler_type='cosine',\n"
            "        optim='adamw_8bit',\n"
            "        logging_steps=1,\n"
            "    )\n"
            "    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args)\n"
            "    trainer.train()\n"
            "for stale in list(out.glob('*.safetensors')) + list(out.glob('model.safetensors.index.json')):\n"
            "    stale.unlink(missing_ok=True)\n"
            "model.save_pretrained_merged(str(out), tokenizer, save_method='merged_16bit')\n"
            "if cfg['export_gguf']:\n"
            "    model.save_pretrained_gguf(str(out), tokenizer, quantization_method=cfg['quantization_method'])\n"
            "    gguf_sibling = out.parent / f'{out.name}_gguf'\n"
            "    if gguf_sibling.exists() and gguf_sibling.is_dir():\n"
            "        for artifact in gguf_sibling.iterdir():\n"
            "            if artifact.is_file():\n"
            "                shutil.move(str(artifact), str(out / artifact.name))\n"
            "        try:\n"
            "            gguf_sibling.rmdir()\n"
            "        except OSError:\n"
            "            pass\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Fine-Tune & Merge (Unsloth)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_unsloth.py"],
            files={"unsloth_config.json": json.dumps(cfg, indent=2), "run_unsloth.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 25,
            metadata={"lora_r": cfg["lora_r"], "epochs": cfg["epochs"]},
        )
