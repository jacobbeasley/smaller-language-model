# SmallerLanguageModel (`smallerlm`)

Zero-Dependency Desktop GUI for Building Datasets, Training, Evaluating, Hosting, and Testing Custom LLMs.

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

## Quick Start

```powershell
# Launch in simulation mode (zero downloads, mocked hardware & builds)
python main.py --mock
```

Or install as a CLI command via `pipx` / `uv`:

```powershell
uv tool install .
smallerlm --mock
```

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

Contributions are welcome! To contribute:

1. **Fork & Branch**: Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. **Keep the Host Dependency-Free**: Any code in `smallerlm/` outside isolated driver subprocesses must use **Python 3.10+ standard library only** (enforced automatically by `tests/test_mock_pipeline.py`).
3. **Adding Drivers**: If you are adding a new ML operation, compute backend, or model serving runtime, copy `smallerlm/drivers/_template/` into its own folder and follow [CONTRIBUTING_DRIVERS.md](CONTRIBUTING_DRIVERS.md).
4. **Test Locally**: Run the offline test suite and launch `--mock` mode before opening a PR:
   ```powershell
   python -m unittest discover -s tests -v
   python main.py --mock
   ```
5. **Open a Pull Request**: Describe your changes clearly and include test output. All contributions are licensed under the [Apache License 2.0](LICENSE).

## License

Licensed under the [Apache License 2.0](LICENSE).

