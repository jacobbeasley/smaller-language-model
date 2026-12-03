"""Arcee DistillKit Driver — Logit capture & knowledge distillation (auto Offline Mode)."""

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
        offline_mode = project.compute_spec.gpu_tier == "starter"
        cfg = {
            "teacher_model": project.base_model_id,
            "student_model": input_model,
            "dataset_path": project.dataset_path,
            "output_dir": output_dir,
            "offline_logit_capture": offline_mode,
            "max_steps": 5 if smoke_test else 300,
        }
        script = (
            "import json\n"
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n"
            "import distillkit\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "cfg = json.loads(Path('distillkit_config.json').read_text())\n"
            "print(f\"[DistillKit] Offline={cfg['offline_logit_capture']} | {cfg['teacher_model']} -> {cfg['student_model']}\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "dk_yaml = (\n"
            "    f\"teacher_model: {cfg['teacher_model']}\\n\"\n"
            "    f\"student_model: {cfg['student_model']}\\n\"\n"
            "    f\"output_dir: {out}\\n\"\n"
            "    f\"max_steps: {cfg['max_steps']}\\n\"\n"
            ")\n"
            "Path('distillkit_run.yaml').write_text(dk_yaml, encoding='utf-8')\n"
            "rc = subprocess.call([sys.executable, '-m', 'distillkit', 'distillkit_run.yaml'])\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'distillkit exited with code {rc}')\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Distill (Arcee DistillKit)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_distillkit.py"],
            files={"distillkit_config.json": json.dumps(cfg, indent=2), "run_distillkit.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 35,
        )
