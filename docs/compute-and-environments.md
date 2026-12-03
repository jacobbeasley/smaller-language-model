# Compute Backends, Secrets & Environments

Every ML Operation Driver produces a portable `StageBundle` ("WHAT" to run), which can be executed on any of 6 **Compute Backend Drivers** ("WHERE" to run) under `smallerlm/drivers/compute/`.

## Compute Modes & GPU Tiers (Step 3)

- **Compute Modes**:
  - **`Auto (Smart)`**: Runs CPU pruning locally if RAM ≥ 64 GB, single-GPU QLoRA locally if VRAM ≥ 12 GB, and routes heavy GPU stages to the cloud.
  - **`My Computer`**: Forces all stages to run in isolated local venvs or `docker run --gpus all`.
  - **`Cloud GPU`**: Routes all stages to your selected cloud provider.
  - **`Hybrid (CPU Local + Cloud GPU)`**: Runs CPU stages locally and GPU stages in the cloud.
- **Plain-English GPU Tiers**:
  - **`starter`** (`16–24 GB`): QLoRA fine-tuning & quantization of 0.6B–4B models (`a10g-small`, `A10G`, `RTX 4090`).
  - **`pro`** (`48–80 GB`): Full SFT, NeMo, and online logit distillation (`a100-large`, `A100-80GB`).
  - **`powerhouse`** (`4x–8x 80 GB+`): Multi-GPU cluster for giant model pruning & distillation (`a100x4`, `H100:4`).
- **Safety Guardrails**:
  - **Safety Timeout (min)**: Automatically terminates runaway jobs when the cap is reached.
  - **2-Minute Smoke Test**: Caps training/calibration to 5 steps / tiny calibration to verify the pipeline end-to-end before a full run.
  - **Export Scripts Only (Dry Run)**: Writes clean, secret-free scripts (`local_run.sh`, `local_run.ps1`, `hf_job.sh`, `modal_runner.py`, `runpod_job.py`, `skypilot_task.yaml`, `ssh_run.sh`) without executing anything.

## Supported Compute Drivers

| Driver ID | Platform | Dry-Run Artifact | Auth / CLI |
|---|---|---|---|
| `local` | My Computer (Local) | `local_run.sh`, `local_run.ps1` | Isolated `venv`/`uv` or Docker |
| `hf_jobs` | Hugging Face Jobs | `hf_job.sh` | `HF_TOKEN` / `hf auth login` |
| `modal` | Modal.com | `modal_runner.py` | `MODAL_TOKEN_ID` / `modal` |
| `runpod` | RunPod | `runpod_job.py` | `RUNPOD_API_KEY` |
| `skypilot` | SkyPilot (Multi-Cloud) | `skypilot_task.yaml` | `~/.aws`, `~/.config/gcloud` |
| `ssh` | Custom SSH Server | `ssh_run.sh` | `~/.ssh` keys (`rsync` + `ssh`) |

---

## Cloud Accounts & Secret Store

![Cloud Accounts](images/cloud_accounts.png)

API keys and cloud tokens are stored locally in `~/.smallerlm/secrets.json` (with `0o600` permissions on POSIX) and injected only into subprocesses at runtime. Secrets are automatically redacted from logs, dry-run scripts, and `.smallerlm.json` recipes.

- **GPU Compute Clouds tab**: Auto-populated from every compute driver's `manifest.json` (`HF_TOKEN`, `MODAL_TOKEN_ID`, `RUNPOD_API_KEY`, `SKYPILOT_CONFIG`, etc.).
- **LLM API Providers (LiteLLM) tab**: Configure `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY` for Dataset Studio.

---

## Isolated Environments Manager

![Environments Manager](images/environments.png)

All heavy packages are isolated under `~/.smallerlm/envs/<env_name>/` (using `uv` when available, falling back to `python -m venv` + `pip`) so the host desktop app stays 100% dependency-free. Click **Install / Repair** next to any environment (`env_datagen`, `env_cloud_*`, or `env_<toolkit>`) to provision it on demand.

---

## Remote Daemons (Multi-Computer Orchestration)

You can also run `smallerlm --daemon` on other machines on your LAN or cluster and register them under **System -> Daemon & API** as `remote_daemon` destination runners (with optional API key authentication). See [Daemon Mode, Remote Runners & MCP API](daemon-and-mcp-api.md) for setup details.
