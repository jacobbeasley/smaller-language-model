"""Nyuntam Driver — Extreme 2-bit/3-bit pruning and quantization for dense Transformers."""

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
            "output_dir": output_dir,
            "bits": 3 if project.quality_preset != "fast_draft" else 2,
            "smoke_test": smoke_test,
        }
        script = (
            "import json\n"
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n"
            "import nyuntam\n"
            "cfg = json.loads(Path('nyuntam_config.json').read_text())\n"
            "print(f\"[Nyuntam] Extreme {cfg['bits']}-bit compression on {cfg['model_id']}\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "rc = subprocess.call([\n"
            "    sys.executable, '-m', 'nyuntam',\n"
            "    '--model', cfg['model_id'],\n"
            "    '--bits', str(cfg['bits']),\n"
            "    '--output', str(out),\n"
            "])\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'nyuntam exited with code {rc}')\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Compress (Nyuntam)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_nyuntam.py"],
            files={"nyuntam_config.json": json.dumps(cfg, indent=2), "run_nyuntam.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 25,
        )
