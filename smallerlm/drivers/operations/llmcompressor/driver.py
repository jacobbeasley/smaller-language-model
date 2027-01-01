"""vLLM llm-compressor Driver — FP8, W4A16, and SparseGPT quantization."""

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
            "scheme": "FP8_DYNAMIC" if "vLLM" in project.target_runtime else "W4A16",
            "num_calibration_samples": 16 if smoke_test else 512,
        }
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "from datasets import Dataset\n"
            "from llmcompressor import oneshot\n"
            "from llmcompressor.modifiers.quantization import QuantizationModifier\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "cfg = json.loads(Path('llmcompressor_config.json').read_text(encoding='utf-8'))\n"
            "print(f\"[llm-compressor] Compressing {cfg['model_id']} with {cfg['scheme']}\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "tok = AutoTokenizer.from_pretrained(cfg['model_id'])\n"
            "model = AutoModelForCausalLM.from_pretrained(cfg['model_id'], device_map='auto', torch_dtype='auto')\n"
            "calib_texts = []\n"
            "ds_p = Path(cfg['dataset_path']) if cfg.get('dataset_path') else None\n"
            "if ds_p and ds_p.exists() and ds_p.is_file():\n"
            "    for raw_ln in ds_p.read_text(encoding='utf-8').splitlines():\n"
            "        if not raw_ln.strip(): continue\n"
            "        try:\n"
            "            obj = json.loads(raw_ln)\n"
            "            if 'messages' in obj:\n"
            "                calib_texts.append('\\n'.join(f\"{m.get('role','')}: {m.get('content','')}\" for m in obj['messages']))\n"
            "            elif 'prompt' in obj:\n"
            "                calib_texts.append(str(obj['prompt']) + ' ' + str(obj.get('chosen', '')))\n"
            "            elif 'text' in obj:\n"
            "                calib_texts.append(str(obj['text']))\n"
            "        except Exception:\n"
            "            calib_texts.append(raw_ln.strip())\n"
            "        if len(calib_texts) >= int(cfg['num_calibration_samples']): break\n"
            "if not calib_texts:\n"
            "    defaults = [\n"
            "        'Explain small language models and quantization trade-offs concisely.',\n"
            "        'Write a Python function to compute Fibonacci numbers iteratively.',\n"
            "        'Summarize the key differences between LoRA and full fine-tuning.',\n"
            "        'List three best practices for evaluating LLM accuracy and latency.',\n"
            "    ]\n"
            "    calib_texts = [defaults[i % len(defaults)] for i in range(int(cfg['num_calibration_samples']))]\n"
            "calib_ds = Dataset.from_dict({'text': calib_texts})\n"
            "recipe = QuantizationModifier(targets='Linear', scheme=cfg['scheme'], ignore=['lm_head'])\n"
            "oneshot(model=model, dataset=calib_ds, recipe=recipe, max_seq_length=256, num_calibration_samples=len(calib_texts))\n"
            "model.save_pretrained(out)\n"
            "tok.save_pretrained(out)\n"
        )
        return StageBundle(
            stage_id=stage_id,
            stage_name="Quantize (vLLM llm-compressor)",
            adapter_name=self.name,
            env_name=self.env_name,
            command=["python", "run_llmcompressor.py"],
            files={"llmcompressor_config.json": json.dumps(cfg, indent=2), "run_llmcompressor.py": script},
            input_model=input_model,
            output_dir=output_dir,
            requires_gpu=True,
            estimated_minutes=2 if smoke_test else 15,
        )
