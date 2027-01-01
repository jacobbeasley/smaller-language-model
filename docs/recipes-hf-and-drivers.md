# Recipes, Hugging Face Hub, Launcher & Custom Drivers

## My Models & Hugging Face (`My Models & HF`)

![My Models & HF](images/models_hf.png)

- **Local Models & Publish**:
  - View models built in the current session, jump straight to **Test in Playground**, or publish any model folder to Hugging Face Hub (`hf upload` with automatic `hf upload-large-folder` fallback for folders ≥ 1.5 GB).
  - Publishing automatically generates a `README.md` Model Card embedding your **Before vs. After Evaluation Scorecard** and a **Built with SmallerLanguageModel** badge.
- **Download from Hugging Face**:
  - One-click **Use in Project** or **Download** for all 5 pinned Starter Models (`Qwen/Qwen3-4B`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-e4b`, `microsoft/Phi-4-mini-instruct`).
  - Live Hugging Face REST API search + **List HF Cache** (`hf cache list`) and **Clean Unused Cache** (`hf cache prune`).

---

## Projects & Secret-Free `.smallerlm.json` Recipes

- **Workspaces (`project.smallerlm.json`)**: Save and resume full projects from Step 1 (**Resume a Saved Project**).
- **Shareable Recipes (`.smallerlm.json`)**: Export via **Share Recipe** in Step 4 or **My Models & HF**, and load via **Import Recipe** in the header.
  - Captures goal, base model ID, quality preset, target runtime, adapters, hyperparameters, dataset prompt chain, and eval summary.
  - Automatically strips API keys, tokens, and private local paths.

---

## Native Web UI Launcher (`Tool Launcher`)

![Tool Launcher](images/tool_launcher.png)

Launch the native browser UIs of **LLaMA-Factory (LlamaBoard)** (`llamafactory-cli webui` on port `7860`) and **Hugging Face AutoTrain UI** (`autotrain app` on port `7861`) in one click, with a **Stop** button to cleanly terminate the background process.

---

## Standalone Packaging (`.exe` / `.app`)

Build a standalone desktop bundle via PyInstaller:
```powershell
python packaging/build_standalone.py
```

---

## Adding Custom Folder-Per-Driver Plugins

Every ML Operation, Compute Backend, and Model Serving runtime lives in its own folder under `smallerlm/drivers/{operations,compute,serving}/<driver_id>/` (or `~/.smallerlm/plugins/{operations,compute,serving}/<driver_id>/`).

To add a new driver without editing any core file:
1. Copy `smallerlm/drivers/_template/` to `smallerlm/drivers/<category>/<your_id>/`.
2. Update `manifest.json` (`id`, `display_name`, `category`, `operations`, `supported_goals`, `priority`, `env_packages`, `auth_env_vars`, `gpu_tiers`).
3. Implement `Driver` in `driver.py` and unit tests in `test_driver.py`.
4. Run `python -m unittest discover -s tests -v` to verify conformance.

See [CONTRIBUTING_DRIVERS.md](../CONTRIBUTING_DRIVERS.md) for the full guide.
