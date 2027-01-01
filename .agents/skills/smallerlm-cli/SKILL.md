---
name: smallerlm-cli
description: Build, fine-tune, prune, distill, quantize, evaluate, and serve custom LLMs entirely from the command line using `smallerlm` (or `python main.py`). Covers all operation, compute, and serving drivers, isolated environments, synthetic datasets, and remote daemon execution.
---

# SmallerLanguageModel (`smallerlm`) CLI Skill

Use this skill whenever the user wants to build, customize, compress, evaluate, or serve a language model from the repository CLI (`python main.py ...` or `smallerlm ...`).

## Core Rules for AI Coding Agents

1. **Always pass `--json`** on data/status/plan commands so you can parse structured output reliably (`stdout` is pure JSON; progress logs go to `stderr`).
2. **Validate with `--mock` first** before provisioning environments or spending cloud GPU / API budgets.
3. **Never hardcode API keys** in project files, recipes, or scripts. Use `smallerlm secrets set <KEY> <VALUE>` (stored in `~/.smallerlm/secrets.json`).
4. **Keep host code stdlib-only**: If editing `smallerlm/`, never import third-party packages at host level (enforced by `tests/test_mock_pipeline.py`). Heavy ML packages live in `~/.smallerlm/envs/<env_name>/` managed by `smallerlm env`.
5. **Use `smallerlm gui` / `smallerlm-gui`** only if the user explicitly asks to open the desktop UI.

---

## Step-by-Step End-to-End Workflow

### 1. Inspect Hardware & Available Drivers
```bash
python main.py hardware --json
python main.py drivers list --json
python main.py drivers info unsloth --json
python main.py drivers check local --json
```

### 2. Configure Credentials & Isolated Environments
```bash
# Check Hugging Face auth and stored secret keys
python main.py secrets check-hf --json
python main.py secrets list --json

# Store required keys (e.g., HF_TOKEN, OPENAI_API_KEY, MODAL_TOKEN_ID, RUNPOD_API_KEY)
python main.py secrets set HF_TOKEN hf_...

# Inspect and install isolated driver environments
python main.py env list --json
python main.py env install env_unsloth
```

### 3. Prepare a Dataset
Generate a synthetic dataset (with automatic regex PII scrubbing, judge filtering, and 90/10 train/val split) or split an existing JSONL file:
```bash
python main.py dataset generate \
  --recipe-type domain_series \
  --domain "Concise customer support assistant" \
  --rows 100 \
  --budget 2.0 \
  --format chatml \
  --out ./my_data \
  --json
```
Or split an existing file:
```bash
python main.py dataset split ./raw.jsonl --out ./my_data --format chatml --json
```

### 4. Initialize a Project & Plan the Pipeline
Choose one of the 4 goals:
- `teach_data` — Fine-tune / SFT / DPO (`unsloth`, `llamafactory`, `autotrain`)
- `shrink_rebuild` — Prune & heal (`pare`, `nemo`, `unsloth`)
- `clone_brain` — Knowledge distillation (`distillkit`, `unsloth`)
- `smaller_faster` — Quantization / compression (`llmcompressor`, `modelopt`, `nyuntam`)

```bash
python main.py project init \
  --name "MyCustomQwen" \
  --goal teach_data \
  --base-model Qwen/Qwen3-4B \
  --dataset ./my_data/train.jsonl \
  --val-dataset ./my_data/val.jsonl \
  --out ./out_model \
  --preset balanced \
  --runtime "GGUF / Ollama" \
  --compute-mode auto \
  --save ./project.smallerlm.json \
  --json

# Inspect the routed pipeline stages, drivers, and estimated cost
python main.py --project ./project.smallerlm.json plan --json
```

Override specific stage engines or compute backends if needed:
```bash
python main.py --project ./project.smallerlm.json project set \
  --engine-override stage_0=llamafactory \
  --stage-compute stage_0=modal \
  --gpu-tier pro \
  --json
```

### 5. Export Dry-Run Scripts & Execute
Always inspect or run a smoke test first:
```bash
# Export secret-free runnable scripts for review
python main.py --project ./project.smallerlm.json dry-run --json

# Fast 5-step smoke test
python main.py --project ./project.smallerlm.json run --smoke-test --json

# Full run
python main.py --project ./project.smallerlm.json run --json
```

### 6. Direct Single-Driver Execution (`op`)
To run a single operation driver directly without creating a project file:
```bash
python main.py op unsloth \
  --input-model Qwen/Qwen3-4B \
  --dataset ./my_data/train.jsonl \
  --out ./op_out \
  --compute local \
  --smoke-test \
  --json
```
Pass `--dry-run` to inspect the generated `StageBundle` scripts without executing.

### 7. Evaluate, Serve & Chat
```bash
# Before vs. After scorecard
python main.py eval \
  --teacher Qwen/Qwen3-4B \
  --student ./out_model \
  --val ./my_data/val.jsonl \
  --out ./scorecard.md \
  --json

# Check serving backends (llama_server, ollama, vllm)
python main.py serve health --json

# Start serving the built model (OpenAI-compatible /v1)
python main.py serve start ./out_model --backend llama_server --port 8080 --foreground

# Send a test prompt (with optional Qwen3 thinking mode)
python main.py chat \
  --url http://127.0.0.1:8080/v1 \
  --model ./out_model \
  --prompt "Summarize your capabilities." \
  --thinking \
  --json
```

### 8. Remote Daemon Mode (`--daemon-url`)
If a GPU workstation is running `smallerlm daemon --host 0.0.0.0 --port 8765`, pass `--daemon-url` (or set `SMALLERLM_DAEMON_URL` and `SMALLERLM_DAEMON_API_KEY`) to execute commands remotely:
```bash
python main.py --daemon-url http://192.168.1.50:8765 hardware --json
python main.py --daemon-url http://192.168.1.50:8765 --project ./project.smallerlm.json run --json
```

---

## Driver Reference

- **Operations (`smallerlm/drivers/operations/`)**: `unsloth`, `llamafactory`, `autotrain`, `pare`, `nemo`, `distillkit`, `llmcompressor`, `modelopt`, `nyuntam`
- **Compute (`smallerlm/drivers/compute/`)**: `local`, `hf_jobs`, `modal`, `runpod`, `skypilot`, `ssh`, `remote_daemon`
- **Serving (`smallerlm/drivers/serving/`)**: `llama_server`, `ollama`, `vllm`

Run `python main.py drivers info <driver_id> --json` for exact `env_packages`, `auth_env_vars`, `gpu_tiers`, and capability flags of any driver.
