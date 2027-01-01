# SmallerLanguageModel (`smallerlm`)

[![CI](https://github.com/jacobbeasley/smaller-language-model/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jacobbeasley/smaller-language-model/actions/workflows/ci.yml)
[![Coverage](https://raw.githubusercontent.com/jacobbeasley/smaller-language-model/badges/coverage.svg)](https://github.com/jacobbeasley/smaller-language-model/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)

Zero-Dependency Desktop GUI for Building Datasets, Training, Evaluating, Hosting, and Testing Custom LLMs.

> [!WARNING]
> **Alpha Software**: `smallerlm` is currently in alpha. APIs, CLI flags, and workflows may change, and you may encounter rough edges.

[![Download Latest Release](https://img.shields.io/badge/Download-Latest%20Release-brightgreen?style=for-the-badge&logo=github)](https://github.com/jacobbeasley/smaller-language-model/releases)

![SmallerLanguageModel — Step 1: Goal](docs/screenshot.png)

👉 **[Learn how it works — 5-minute visual tour & beginner guide →](docs/README.md)**

## Features

- **Zero-Dependency Host GUI**: Runs on Python 3.10+ standard library only (`tkinter` / `ttk` with HiDPI scaling) — no PyTorch, CUDA, LiteLLM, or cloud SDKs required on the host.
- **Recommended Starter Model**: Pre-configured with **`Qwen/Qwen3-4B`** (Apache 2.0, ungated, dense Transformer, `/think` & `/no_think` modes, native MCP tool calling) plus **`Qwen/Qwen3-0.6B`** for fast integration tests and curated 4B alternatives (`Qwen/Qwen3.5-4B`, `google/gemma-4-e4b`, `microsoft/Phi-4-mini-instruct`).
- **Synthetic Dataset Studio**: 4 plain-English dataset recipes via isolated `LiteLLM`, local regex PII scrubber, `.txt`/`.md`/`.csv`/`.docx`/`.pdf` chunking, Hard USD Budget Cap with `draft.jsonl` checkpointing, and 90/10 Train/Val split.
- **9 ML Operation Drivers & 7 Compute Backends**: Folder-per-driver plugin architecture (`smallerlm/drivers/`) covering PARE, NVIDIA NeMo, NVIDIA ModelOpt, Unsloth, LLaMA-Factory, Arcee DistillKit, vLLM `llm-compressor`, HF AutoTrain, and Nyuntam—runnable Locally, on **Remote Daemons**, or on Hugging Face Jobs, Modal, RunPod, SkyPilot, and Custom SSH.
- **Daemon Mode, MCP-Compatible API & Web API Explorer**: Run `smallerlm --daemon` to orchestrate multi-computer workflows across remote daemons, explore endpoints at `/explorer`, secure APIs with optional API key auth (`Bearer` / `X-API-Key`), or let an AI Coding Agent orchestrate everything via `POST /mcp`.
- **Local Playground, GGUF/Ollama & MCP Tools**: 1-click GGUF & Ollama export, Before vs. After Evaluation Scorecard, pure-Python JSON-RPC 2.0 MCP client, and a built-in zero-dependency Web Search MCP server (`web_search`, `fetch_webpage`).
- **Secret-Free Recipes**: Export and share `.smallerlm.json` recipes with automatic secret/key stripping.

![SmallerLanguageModel — Step 2: Model & Data](docs/screenshot_step2.png)

## Prerequisites & Platform Notes

- **Python 3.10+** (standard library only on the host; no `pip install` needed for core CLI/GUI).
- **Linux Desktop GUI**: `tkinter` is required for `smallerlm-gui` (`sudo apt install python3-tk` on Debian/Ubuntu). CLI and `--daemon` mode work headless without `tkinter`.
- **Isolated Driver Environments**: Heavy ML, cloud, and serving packages (PyTorch, Unsloth, NeMo, vLLM, LiteLLM, etc.) are installed on demand into isolated virtual environments under `~/.smallerlm/envs/`—keeping your host Python clean.

## Download & Install

### Option 1: Standalone Desktop App (No Python Required)
Download the latest pre-built bundle for **Windows**, **macOS**, or **Linux** from **[GitHub Releases](https://github.com/jacobbeasley/smaller-language-model/releases/latest)**:
- **Windows**: `SmallerLanguageModel-windows.zip` → unzip and run `SmallerLanguageModel.exe`
- **macOS**: `SmallerLanguageModel-macos.zip` → unzip and open `SmallerLanguageModel.app`
- **Linux**: `SmallerLanguageModel-linux.tar.gz` → extract and run `./SmallerLanguageModel`

### Option 2: Run from Source or Install CLI + GUI

```powershell
# CLI (all drivers, pipelines, datasets, eval, serving)
python main.py --help
python main.py drivers list
python main.py --mock hardware --json

# Launch the Desktop GUI in simulation mode
python main.py gui --mock
```

Or install as a CLI + GUI command via `pipx` / `uv` / `pip`:

```powershell
uv tool install .
smallerlm --help
smallerlm-gui --mock
```

### Building Models with AI Coding Agents
This repo includes an agent skill at [`.agents/skills/smallerlm-cli/SKILL.md`](.agents/skills/smallerlm-cli/SKILL.md) (and [`AGENTS.md`](AGENTS.md)) so AI coding agents can clone the repo and build, evaluate, and serve models entirely via the `smallerlm` CLI using `--json` and `--mock`.

## Supported Drivers & Capabilities Matrix

### ML Operation Drivers (`smallerlm/drivers/operations/`)

| Driver | Goal | Supported Methods / Features | Supported Model Architectures | Platform & Hardware |
|---|---|---|---|---|
| `unsloth` | `teach_data` | Fast 1-GPU QLoRA SFT/DPO, 16-bit merge, native GGUF export (`Q4_K_M`, `Q5_K_M`, `Q8_0`) | Dense & MoE (`Qwen3`, `Qwen3.5`, `Gemma-4`, `Phi-4`, `Llama`) | Windows + Linux · NVIDIA GPU |
| `llamafactory` | `teach_data` | Multi-GPU LoRA/QLoRA SFT/DPO, auto chat template (`qwen3`, `gemma`, `phi4`, `llama3`) | Dense & MoE (`Qwen3`, `Gemma-4`, `Phi-4`, `Llama`) | Windows + Linux · NVIDIA GPU |
| `autotrain` | `teach_data` | Hugging Face AutoTrain SFT/DPO | Pre-Qwen3 Dense (`Llama-3`, `Qwen2.5`, `Gemma-2`; `transformers==4.48.0` does not support `qwen3`) | Windows + Linux · NVIDIA GPU |
| `pare` | `shrink_rebuild` | Structural layer pruning (`tail` or calibration-guided **Block Influence**), **targeted concept excision** (`forget_concepts`) | Dense Transformers (`Qwen3`, `Llama`, `Phi-4`, etc.) | Windows + Linux · CPU (no GPU required) |
| `nemo` *(experimental)* | `shrink_rebuild` | NVIDIA NeMo KL+CE distillation & recovery training | Dense Transformers | Linux-only · NVIDIA GPU |
| `distillkit` *(experimental)* | `clone_brain` | Arcee DistillKit logit capture & knowledge distillation | Dense & Hybrid Transformers | Linux-only · NVIDIA GPU |
| `llmcompressor` | `smaller_faster` | vLLM `llm-compressor` quantization (FP8, W4A16, SparseGPT) | Dense & MoE | Windows + Linux · NVIDIA GPU |
| `modelopt` | `smaller_faster` | NVIDIA ModelOpt quantization (INT4, FP8, AWQ) | Dense & MoE | Windows + Linux · NVIDIA GPU |
| `nyuntam` *(experimental)* | `smaller_faster` | Lightweight quantization / compression | Dense Transformers (`nyuntam` not published on PyPI; requires custom wheel/git source) | Windows + Linux · NVIDIA GPU |

### Compute Backends (`smallerlm/drivers/compute/`) & Serving Runtimes (`smallerlm/drivers/serving/`)

| Category | Driver | Role / Features | Platform |
|---|---|---|---|
| **Compute** | `local` | Isolated `~/.smallerlm/envs/` venv & Docker execution, safety timeout watchdog, scoped secret injection & redaction | Windows + Linux + macOS |
| **Compute** | `remote_daemon` | Dispatches stages over HTTP REST/MCP to a remote `smallerlm --daemon` GPU host | Windows + Linux + macOS |
| **Compute** | `hf_jobs`, `modal`, `runpod`, `skypilot`, `ssh` *(experimental)* | Serverless cloud GPU & custom SSH runners (live execution + secret-free dry-run script export) | Windows + Linux + macOS |
| **Serving** | `llama_server` | Local `llama.cpp` GGUF server with `--jinja` MCP tool calling | Windows + Linux + macOS |
| **Serving** | `ollama` | Local Ollama OpenAI-compatible daemon (`/v1`) + automatic local GGUF `Modelfile` import | Windows + Linux + macOS |
| **Serving** | `vllm` *(experimental)* | High-throughput Safetensors / FP8 / AWQ serving with tool-call parser | Linux-only · NVIDIA GPU |

> [!NOTE]
> Drivers marked *(experimental)* include full implementations and dry-run script export, and are flagged with `"experimental": true` in their `manifest.json` until verified end-to-end by live integration test suites on target Linux/cloud infrastructure.

## Extending with New Drivers

Every ML operation, compute backend, and model serving runtime lives in its own self-contained folder under `smallerlm/drivers/{operations,compute,serving}/<driver_id>/` with a `manifest.json`, `driver.py`, and `test_driver.py`. See [CONTRIBUTING_DRIVERS.md](CONTRIBUTING_DRIVERS.md) for details.

## Documentation

Full guides with screenshots are available in the **[docs/](docs/README.md)** folder:
- [Getting Started](docs/getting-started.md) — Installation, CLI flags, UI tour, and 5-minute walkthrough
- [Models, Goals & Routing](docs/models-and-routing.md) — `Qwen/Qwen3-4B`, `Qwen/Qwen3-0.6B`, 4 Goals, 9 ML Drivers, Quality Presets
- [Dataset Studio](docs/dataset-studio.md) — 4 LiteLLM recipes, Local PII Scrubber, Budget Cap, 90/10 split
- [Compute & Environments](docs/compute-and-environments.md) — Local, Remote Daemons, HF Jobs, Modal, RunPod, SkyPilot, SSH, `secrets.json`, isolated venvs
- [Daemon Mode, Remote Runners & MCP API](docs/daemon-and-mcp-api.md) — `smallerlm --daemon`, API key auth, multi-computer orchestration, `/mcp`, and `/explorer`
- [Playground, Eval & MCP Tools](docs/playground-eval-mcp.md) — GGUF/Ollama export, Qwen3 `/think` mode, Eval Scorecard, Built-in Web Search MCP
- [Recipes, HF Hub & Custom Drivers](docs/recipes-hf-and-drivers.md) — `.smallerlm.json` recipes, HF Model Cards, Web UI Launcher, driver plugins

## Running Tests

```powershell
# Tier 0: Fast offline unit, conformance, and --mock end-to-end suite
python -m unittest discover -s tests -v

# Tier 1: Opt-in real integration test using ungated Qwen/Qwen3-0.6B
$env:RUN_REAL_TESTS="1"; python -m unittest tests/test_integration_real.py -v

# Tier 1: Opt-in real driver validation (all operation, compute, and serving drivers; no mocks)
$env:RUN_REAL_DRIVERS="1"; python -m unittest tests/test_drivers_real.py -v
# Optional flags: DRIVER_FILTER=pare,local,llama_server  RUN_GPU_DRIVERS=1  RUN_CLOUD_DRIVERS=1  REQUIRE_ALL_DRIVERS=1
# Env provisioning: SMALLERLM_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu124  SMALLERLM_NO_AUTO_INSTALL=1
```

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before getting started.

- **General Contributions**: See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, the zero-dependency host rule, testing, and PR guidelines.
- **Adding Drivers**: If you are adding a new ML operation, compute backend, or model serving runtime, copy `smallerlm/drivers/_template/` into its own folder and follow [CONTRIBUTING_DRIVERS.md](CONTRIBUTING_DRIVERS.md).
- **Security**: To report a vulnerability privately, see [SECURITY.md](SECURITY.md).

## Acknowledgements

`smallerlm` orchestrates and builds upon many open-source projects in the LLM ecosystem, including **Qwen3**, **Unsloth**, **LLaMA-Factory**, **NVIDIA NeMo & ModelOpt**, **Arcee DistillKit**, **vLLM & llm-compressor**, **HF AutoTrain**, **llama.cpp**, **Ollama**, **LiteLLM**, and **SkyPilot**.

## License

Licensed under the [Apache License 2.0](LICENSE).

