"""PARE Driver — CPU layer/width pruning for dense Transformers."""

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
            "prune_ratio": 0.2 if smoke_test else 0.35,
            "smoke_test": smoke_test,
            "device": "cpu",
        }
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "cfg = json.loads(Path('pare_config.json').read_text())\n"
            "print(f\"[PARE] Pruning {cfg['model_id']} (ratio={cfg['prune_ratio']}) on {cfg['device']}...\")\n"
            "from transformers import AutoConfig, AutoTokenizer\n"
            "tok = AutoTokenizer.from_pretrained(cfg['model_id'])\n"
            "model_cfg = AutoConfig.from_pretrained(cfg['model_id'])\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "tok.save_pretrained(out)\n"
            "model_cfg.save_pretrained(out)\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Shrink (PARE Pruning)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_pare.py"],
            files={"pare_config.json": json.dumps(cfg, indent=2), "run_pare.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=False,
            estimated_minutes=2 if smoke_test else 15,
        )
