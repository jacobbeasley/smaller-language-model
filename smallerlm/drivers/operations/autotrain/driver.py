"""Hugging Face AutoTrain Advanced Driver."""

from __future__ import annotations

import json
from pathlib import Path
import re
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
        proj_name = re.sub(r"[^A-Za-z0-9-]+", "-", Path(output_dir).name).strip("-") or "smallerlm-autotrain"
        ds_path = project.dataset_path or "."
        cfg = {
            "model": input_model,
            "data_path": ds_path,
            "project_name": proj_name,
            "output_dir": output_dir,
            "trainer": "sft",
            "quantization": "int4",
            "peft": True,
            "lora_r": preset_cfg.get("lora_r", 32),
            "block_size": 64 if smoke_test else min(int(preset_cfg.get("max_seq_len", 2048)), 4096),
            "epochs": 1 if smoke_test else preset_cfg.get("epochs", 2),
        }
        script = (
            "import json\n"
            "import shutil\n"
            "import subprocess\n"
            "from pathlib import Path\n"
            "cfg = json.loads(Path('autotrain_config.json').read_text(encoding='utf-8'))\n"
            "if 'qwen3' in cfg['model'].lower():\n"
            "    raise RuntimeError(\"autotrain-advanced pins transformers==4.48.0 and does not support 'qwen3'. Use unsloth/llamafactory for Qwen3 or a Qwen2.5/Llama-3 model.\")\n"
            "ds = Path(cfg['data_path'])\n"
            "data_dir = Path('autotrain_data')\n"
            "data_dir.mkdir(parents=True, exist_ok=True)\n"
            "if ds.is_file():\n"
            "    rows = [json.loads(line) for line in ds.read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "    norm = []\n"
            "    for r in rows:\n"
            "        if 'text' in r:\n"
            "            norm.append({'text': r['text']})\n"
            "        elif 'messages' in r:\n"
            "            norm.append({'text': '\\n'.join(f\"{m.get('role','')}: {m.get('content','')}\" for m in r['messages'])})\n"
            "    if norm and len(norm) < 32:\n"
            "        base = list(norm)\n"
            "        while len(norm) < 32:\n"
            "            norm.extend(base[:32 - len(norm)])\n"
            "    (data_dir / 'train.jsonl').write_text('\\n'.join(json.dumps(x) for x in norm) + '\\n', encoding='utf-8')\n"
            "    data_arg = str(data_dir)\n"
            "else:\n"
            "    data_arg = str(ds)\n"
            "cmd = [\n"
            "    'autotrain', 'llm', '--train',\n"
            "    '--model', cfg['model'],\n"
            "    '--data-path', data_arg,\n"
            "    '--project-name', cfg['project_name'],\n"
            "    '--peft', '--quantization', 'int4',\n"
            "    '--lora-r', str(cfg['lora_r']),\n"
            "    '--trainer', 'sft',\n"
            "    '--block-size', str(cfg['block_size']),\n"
            "    '--epochs', str(cfg['epochs']),\n"
            "]\n"
            "rc = subprocess.call(cmd)\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'autotrain exited with code {rc}')\n"
            "src = Path(cfg['project_name'])\n"
            "dst = Path(cfg['output_dir'])\n"
            "if src.exists() and src.resolve() != dst.resolve():\n"
            "    dst.mkdir(parents=True, exist_ok=True)\n"
            "    for item in src.iterdir():\n"
            "        target = dst / item.name\n"
            "        if item.is_dir():\n"
            "            shutil.copytree(item, target, dirs_exist_ok=True)\n"
            "        else:\n"
            "            shutil.copy2(item, target)\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Fine-Tune (HF AutoTrain)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_autotrain.py"],
            files={"autotrain_config.json": json.dumps(cfg, indent=2), "run_autotrain.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=3 if smoke_test else 30,
        )
