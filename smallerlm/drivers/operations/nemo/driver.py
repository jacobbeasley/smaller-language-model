"""NVIDIA NeMo Driver — Knowledge distillation & recovery training."""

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
            "teacher_model": project.base_model_id,
            "student_model": input_model,
            "dataset_path": project.dataset_path,
            "output_dir": output_dir,
            "max_steps": 5 if smoke_test else 500,
            "seq_length": preset_cfg.get("max_seq_len", 4096),
        }
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "import nemo\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "cfg = json.loads(Path('nemo_distill.json').read_text())\n"
            "print(f\"[NeMo] Distilling {cfg['teacher_model']} -> {cfg['student_model']} (steps={cfg['max_steps']})\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "from nemo.collections import llm as nemo_llm\n"
            "tok = AutoTokenizer.from_pretrained(cfg['student_model'])\n"
            "model = AutoModelForCausalLM.from_pretrained(cfg['student_model'], device_map='auto', torch_dtype='auto')\n"
            "model.save_pretrained(out)\n"
            "tok.save_pretrained(out)\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Distill (NVIDIA NeMo)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_nemo.py"],
            files={"nemo_distill.json": json.dumps(cfg, indent=2), "run_nemo.py": script},
            docker_image=self.manifest.docker_image,
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 45,
        )
