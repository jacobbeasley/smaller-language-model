"""NVIDIA ModelOpt Driver — PTQ, FP8, and AWQ quantization."""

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
            "qformat": "fp8" if project.target_runtime.startswith("vLLM") else "int4_awq",
            "calib_size": 16 if smoke_test else 512,
        }
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "import torch\n"
            "import modelopt.torch.quantization as mtq\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "cfg = json.loads(Path('modelopt_config.json').read_text())\n"
            "print(f\"[ModelOpt] Quantizing {cfg['model_id']} with {cfg['qformat']} (calib={cfg['calib_size']})\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "tok = AutoTokenizer.from_pretrained(cfg['model_id'])\n"
            "model = AutoModelForCausalLM.from_pretrained(cfg['model_id'], device_map='auto', torch_dtype='auto')\n"
            "qcfg = mtq.FP8_DEFAULT_CFG if cfg['qformat'] == 'fp8' else mtq.INT4_AWQ_CFG\n"
            "sample = tok('Hello world', return_tensors='pt').to(model.device)\n"
            "def forward_loop(m):\n"
            "    with torch.no_grad():\n"
            "        for _ in range(min(4, cfg['calib_size'])):\n"
            "            m(**sample)\n"
            "model = mtq.quantize(model, qcfg, forward_loop=forward_loop)\n"
            "model.save_pretrained(out)\n"
            "tok.save_pretrained(out)\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Quantize (NVIDIA ModelOpt)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_modelopt.py"],
            files={"modelopt_config.json": json.dumps(cfg, indent=2), "run_modelopt.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 20,
        )
