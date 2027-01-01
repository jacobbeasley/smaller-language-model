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
            "import platform\n"
            "from pathlib import Path\n"
            "if platform.system() == 'Windows':\n"
            "    raise RuntimeError('NVIDIA NeMo requires Linux + NVIDIA GPU. Use a remote Linux daemon or Modal/RunPod/SkyPilot.')\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "import nemo\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "cfg = json.loads(Path('nemo_distill.json').read_text(encoding='utf-8'))\n"
            "print(f\"[NeMo {getattr(nemo, '__version__', '')}] Distilling {cfg['teacher_model']} -> {cfg['student_model']} (steps={cfg['max_steps']})\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "tok = AutoTokenizer.from_pretrained(cfg['student_model'])\n"
            "if tok.pad_token is None:\n"
            "    tok.pad_token = tok.eos_token\n"
            "teacher = AutoModelForCausalLM.from_pretrained(cfg['teacher_model'], device_map='auto', torch_dtype='auto').eval()\n"
            "student = AutoModelForCausalLM.from_pretrained(cfg['student_model'], device_map='auto', torch_dtype='auto').train()\n"
            "texts = []\n"
            "ds_p = Path(cfg['dataset_path']) if cfg.get('dataset_path') else None\n"
            "if ds_p and ds_p.exists() and ds_p.is_file():\n"
            "    for raw_ln in ds_p.read_text(encoding='utf-8').splitlines():\n"
            "        if not raw_ln.strip(): continue\n"
            "        try:\n"
            "            obj = json.loads(raw_ln)\n"
            "            if 'messages' in obj:\n"
            "                texts.append('\\n'.join(f\"{m.get('role','')}: {m.get('content','')}\" for m in obj['messages']))\n"
            "            elif 'prompt' in obj:\n"
            "                texts.append(str(obj['prompt']) + '\\n' + str(obj.get('chosen', '')))\n"
            "            elif 'text' in obj:\n"
            "                texts.append(str(obj['text']))\n"
            "        except Exception:\n"
            "            texts.append(raw_ln.strip())\n"
            "if not texts:\n"
            "    raise ValueError('[NeMo] dataset_path with at least 1 training example is required for distillation.')\n"
            "opt = torch.optim.AdamW(student.parameters(), lr=2e-5)\n"
            "temp = 2.0\n"
            "max_len = min(int(cfg.get('seq_length', 1024)), 2048)\n"
            "for step in range(int(cfg['max_steps'])):\n"
            "    sample_txt = texts[step % len(texts)]\n"
            "    enc = tok(sample_txt, return_tensors='pt', truncation=True, max_length=max_len)\n"
            "    enc = {k: v.to(student.device) for k, v in enc.items()}\n"
            "    with torch.no_grad():\n"
            "        t_logits = teacher(**{k: v.to(teacher.device) for k, v in enc.items()}).logits.to(student.device)\n"
            "    s_out = student(**enc, labels=enc['input_ids'])\n"
            "    s_logits = s_out.logits\n"
            "    vocab = min(s_logits.size(-1), t_logits.size(-1))\n"
            "    kl = F.kl_div(\n"
            "        F.log_softmax(s_logits[..., :vocab] / temp, dim=-1),\n"
            "        F.softmax(t_logits[..., :vocab] / temp, dim=-1),\n"
            "        reduction='batchmean',\n"
            "    ) * (temp * temp)\n"
            "    loss = 0.5 * s_out.loss + 0.5 * kl\n"
            "    opt.zero_grad()\n"
            "    loss.backward()\n"
            "    opt.step()\n"
            "    if step == 0 or (step + 1) % max(1, int(cfg['max_steps']) // 5) == 0:\n"
            "        print(f\"[NeMo] step {step + 1}/{cfg['max_steps']} loss={loss.item():.4f} kl={kl.item():.4f}\")\n"
            "student.save_pretrained(out)\n"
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
