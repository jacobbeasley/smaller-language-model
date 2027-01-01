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
        forget_concepts = [str(c).strip() for c in (preset_cfg.get("forget_concepts") or []) if str(c).strip()]
        forget_prompts = [str(p) for p in (preset_cfg.get("forget_prompts") or []) if str(p).strip()]
        retain_prompts = [str(p) for p in (preset_cfg.get("retain_prompts") or []) if str(p).strip()]
        excise_strength = float(preset_cfg.get("excise_strength", 0.08))
        calibration_samples = int(preset_cfg.get("calibration_samples", 16))
        pruning_strategy = str(preset_cfg.get("pruning_strategy", "auto"))

        cfg = {
            "model_id": input_model,
            "output_dir": output_dir,
            "dataset_path": project.dataset_path,
            "prune_ratio": 0.2 if smoke_test else 0.35,
            "smoke_test": smoke_test,
            "device": "cpu",
            "forget_concepts": forget_concepts,
            "forget_prompts": forget_prompts,
            "retain_prompts": retain_prompts,
            "excise_strength": excise_strength,
            "calibration_samples": calibration_samples,
            "pruning_strategy": pruning_strategy,
        }
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "cfg = json.loads(Path('pare_config.json').read_text(encoding='utf-8'))\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "tok = AutoTokenizer.from_pretrained(cfg['model_id'])\n"
            "load_dtype = torch.float32 if cfg.get('device', 'cpu') == 'cpu' or cfg.get('forget_concepts') else torch.float16\n"
            "model = AutoModelForCausalLM.from_pretrained(cfg['model_id'], torch_dtype=load_dtype)\n"
            "layers = getattr(getattr(model, 'model', None), 'layers', None)\n"
            "forget_concepts = cfg.get('forget_concepts') or []\n"
            "report = {'model_id': cfg['model_id'], 'strategy': 'none'}\n"
            "if forget_concepts and layers is not None:\n"
            "    print(f\"[PARE] Targeted concept excision for {forget_concepts} on {cfg['device']}...\")\n"
            "    f_prompts = cfg.get('forget_prompts') or [\n"
            "        p for c in forget_concepts for p in (\n"
            "            f'What is an {c}?',\n"
            "            f'What is a {c}?',\n"
            "            f'An {c} is a type of fruit that grows on trees.',\n"
            "            f'Describe the taste, color, and characteristics of {c}.',\n"
            "        )\n"
            "    ]\n"
            "    r_prompts = cfg.get('retain_prompts') or [\n"
            "        'The capital of France is Paris.',\n"
            "        'Two plus two equals four.',\n"
            "        'Water freezes at zero degrees Celsius.',\n"
            "        'The Earth orbits the Sun once every year.',\n"
            "    ]\n"
            "    start_layer = len(layers) // 3\n"
            "    mlp_acts = {}\n"
            "    hooks = []\n"
            "    def _make_hook(li, bucket):\n"
            "        def _fn(_mod, inp, _out):\n"
            "            val = inp[0].detach().abs().mean(dim=(0, 1))\n"
            "            bucket[li] = bucket.get(li, 0) + val\n"
            "        return _fn\n"
            "    def _collect(prompts):\n"
            "        mlp_acts.clear()\n"
            "        h_sum = None\n"
            "        for h in hooks: h.remove()\n"
            "        hooks.clear()\n"
            "        for li in range(start_layer, len(layers)):\n"
            "            hooks.append(layers[li].mlp.down_proj.register_forward_hook(_make_hook(li, mlp_acts)))\n"
            "        with torch.no_grad():\n"
            "            for pr in prompts:\n"
            "                enc = tok(pr, return_tensors='pt')\n"
            "                out = model(**enc, output_hidden_states=True)\n"
            "                hs = torch.stack([h[0, -1, :].detach() for h in out.hidden_states])\n"
            "                h_sum = hs if h_sum is None else (h_sum + hs)\n"
            "        for h in hooks: h.remove()\n"
            "        hooks.clear()\n"
            "        n = max(1, len(prompts))\n"
            "        return h_sum / n, {k: v / n for k, v in mlp_acts.items()}\n"
            "    f_h, f_act = _collect(f_prompts)\n"
            "    r_h, r_act = _collect(r_prompts)\n"
            "    strength = float(cfg.get('excise_strength', 0.08))\n"
            "    with torch.no_grad():\n"
            "        for li in range(start_layer, len(layers)):\n"
            "            d = f_h[li + 1] - r_h[li + 1]\n"
            "            d = d / (d.norm() + 1e-8)\n"
            "            w_down = layers[li].mlp.down_proj.weight\n"
            "            w_down.sub_(torch.outer(d, d @ w_down))\n"
            "            if li in f_act and li in r_act and strength > 0:\n"
            "                ratio = f_act[li] / (r_act[li] + 1e-4)\n"
            "                k_drop = max(1, int(ratio.numel() * strength))\n"
            "                drop_idx = torch.topk(ratio, k_drop).indices\n"
            "                w_down[:, drop_idx] = 0\n"
            "                layers[li].mlp.gate_proj.weight[drop_idx, :] = 0\n"
            "        d_last = f_h[-1] - r_h[-1]\n"
            "        d_last = d_last / (d_last.norm() + 1e-8)\n"
            "        if getattr(model.config, 'tie_word_embeddings', False):\n"
            "            model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())\n"
            "            model.config.tie_word_embeddings = False\n"
            "        lm_w = model.lm_head.weight\n"
            "        lm_w.sub_(torch.outer(lm_w @ d_last, d_last))\n"
            "    model.to(torch.float16)\n"
            "    print(f\"[PARE] Excised concept(s) {forget_concepts} across layers {start_layer}..{len(layers)-1}\")\n"
            "elif layers is not None and len(layers) > 1:\n"
            "    total_layers = len(layers)\n"
            "    keep = max(1, total_layers - max(1, round(total_layers * float(cfg['prune_ratio']))))\n"
            "    num_drop = total_layers - keep\n"
            "    ds_path = Path(cfg['dataset_path']) if cfg.get('dataset_path') else None\n"
            "    strat = cfg.get('pruning_strategy', 'auto')\n"
            "    use_cal = (strat == 'calibration' or (strat == 'auto' and ds_path is not None and ds_path.exists() and ds_path.is_file()))\n"
            "    cal_texts = []\n"
            "    if use_cal and ds_path is not None and ds_path.exists():\n"
            "        max_s = max(1, int(cfg.get('calibration_samples', 16)))\n"
            "        for raw_ln in ds_path.read_text(encoding='utf-8').splitlines():\n"
            "            if not raw_ln.strip(): continue\n"
            "            try:\n"
            "                obj = json.loads(raw_ln)\n"
            "                if 'messages' in obj:\n"
            "                    cal_texts.append(tok.apply_chat_template(obj['messages'], tokenize=False, add_generation_prompt=False))\n"
            "                elif 'prompt' in obj:\n"
            "                    cal_texts.append(str(obj['prompt']) + ' ' + str(obj.get('chosen', obj.get('response', ''))))\n"
            "            except Exception:\n"
            "                cal_texts.append(raw_ln.strip())\n"
            "            if len(cal_texts) >= max_s: break\n"
            "    if use_cal and cal_texts and total_layers > 2:\n"
            "        print(f\"[PARE] Calibration-guided Block Influence pruning {cfg['model_id']} ({len(cal_texts)} samples, {total_layers} -> {keep} layers)...\")\n"
            "        bi_scores = [0.0] * total_layers\n"
            "        model.eval()\n"
            "        with torch.no_grad():\n"
            "            for txt in cal_texts:\n"
            "                enc = tok(txt, return_tensors='pt', truncation=True, max_length=256)\n"
            "                hs = model(**enc, output_hidden_states=True).hidden_states\n"
            "                for li in range(total_layers):\n"
            "                    sim = F.cosine_similarity(hs[li].float(), hs[li + 1].float(), dim=-1).mean().item()\n"
            "                    bi_scores[li] += (1.0 - sim) / len(cal_texts)\n"
            "        candidates = list(range(1, total_layers - 1))\n"
            "        candidates.sort(key=lambda idx: bi_scores[idx])\n"
            "        dropped = sorted(candidates[:num_drop])\n"
            "        kept_idx = [i for i in range(total_layers) if i not in set(dropped)]\n"
            "        model.model.layers = torch.nn.ModuleList([layers[i] for i in kept_idx])\n"
            "        for new_i, layer in enumerate(model.model.layers):\n"
            "            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):\n"
            "                layer.self_attn.layer_idx = new_i\n"
            "        model.config.num_hidden_layers = len(kept_idx)\n"
            "        if getattr(model.config, 'layer_types', None) is not None:\n"
            "            lt = list(model.config.layer_types)\n"
            "            model.config.layer_types = [lt[i] for i in kept_idx]\n"
            "        report = {'model_id': cfg['model_id'], 'strategy': 'calibration', 'original_layers': total_layers, 'kept_layers': len(kept_idx), 'dropped_layers': dropped, 'block_influence': [round(s, 6) for s in bi_scores]}\n"
            "        print(f\"[PARE] Calibration-pruned layers {total_layers} -> {len(kept_idx)} (dropped {dropped})\")\n"
            "    else:\n"
            "        print(f\"[PARE] Pruning {cfg['model_id']} (ratio={cfg['prune_ratio']}) on {cfg['device']}...\")\n"
            "        model.model.layers = layers[:keep]\n"
            "        for idx, layer in enumerate(model.model.layers):\n"
            "            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):\n"
            "                layer.self_attn.layer_idx = idx\n"
            "        model.config.num_hidden_layers = keep\n"
            "        if getattr(model.config, 'layer_types', None) is not None:\n"
            "            model.config.layer_types = list(model.config.layer_types)[:keep]\n"
            "        report = {'model_id': cfg['model_id'], 'strategy': 'tail', 'original_layers': total_layers, 'kept_layers': keep, 'dropped_layers': list(range(keep, total_layers))}\n"
            "        print(f\"[PARE] Pruned layers -> {keep}\")\n"
            "out = Path(cfg['output_dir'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "tok.save_pretrained(out)\n"
            "model.save_pretrained(out, safe_serialization=True)\n"
            "(out / 'pare_pruning_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')\n"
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
