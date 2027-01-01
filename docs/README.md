# SmallerLanguageModel (`smallerlm`) Documentation

Welcome to **SmallerLanguageModel** (`smallerlm`), a zero-dependency Python 3.10+ desktop GUI for building synthetic datasets, shrinking, fine-tuning, distilling, quantizing, evaluating, publishing, and chatting with custom Large Language Models.

> **Try it risk-free in 30 seconds:** Run `python main.py --mock` to explore the full UI with simulated hardware, builds, and evaluations (zero downloads or API keys required). See the [5-Minute End-to-End Walkthrough (`--mock`)](getting-started.md#5-minute-end-to-end-walkthrough---mock).

---

## Quick Visual Tour: Your First Custom Model in 5 Steps

You don't need to know PyTorch, CUDA, or ML framework internals to build a custom model. Follow the guided 4-step wizard (plus optional Dataset Studio) from start to finish:

### 1. Pick a Plain-English Goal
Choose what you want to accomplish—like teaching a starter model your data, shrinking a giant model, cloning a teacher model's brain, or quantizing for speed—and `smallerlm` automatically picks the right ML toolkits for you.

![Step 1: Pick a Plain-English Goal](images/wizard_step1_goal.png)

- **Deep dive:** [Plain-English Goals & 9 ML Operation Drivers](models-and-routing.md#plain-english-goals--9-ml-operation-drivers) · [Window Layout & Navigation](getting-started.md#window-layout--navigation)

---

### 2. (Optional) Generate Clean Training Data in Dataset Studio
Need training data? Describe your domain in plain English or drop in `.txt`, `.md`, `.csv`, `.pdf`, or `.docx` files. `smallerlm` automatically scrubs sensitive PII locally before generating a 90/10 train/validation dataset under a hard USD budget cap.

![Dataset Studio](images/dataset_studio.png)

- **Deep dive:** [Dataset Studio](dataset-studio.md) · [Local PII Scrubber](dataset-studio.md#3-local-pii-scrubber-zero-dependency) · [Generator, Judge & Hard USD Budget Cap](dataset-studio.md#5-generator-judge--hard-usd-budget-cap)

---

### 3. Choose Your Starter Model & Dataset
`Qwen/Qwen3-4B` (ungated, Apache 2.0, works across all 9 toolkits) is pre-selected so you can get started in one click, or pick another curated starter model and point to your dataset.

![Step 2: Choose Your Starting Model & Data](images/wizard_step2_inputs.png)

- **Deep dive:** [Recommended Starter Models](models-and-routing.md#recommended-starter-models) · [Architecture Compatibility Warnings](models-and-routing.md#architecture-compatibility-warnings)

---

### 4. Pick Quality & Where to Run
Choose a quality preset (`Fast Draft`, `Balanced`, or `Max Quality`), pick your target runtime (`GGUF / Ollama`, `vLLM`, etc.), and run on **My Computer** or burst to serverless **Cloud GPUs** (Hugging Face Jobs, Modal, RunPod, SkyPilot, or SSH).

![Step 3: Compute, Quality & Pre-Flight Review](images/wizard_step3_review.png)

- **Deep dive:** [Quality Presets](models-and-routing.md#quality-presets) · [Compute Modes & GPU Tiers](compute-and-environments.md#compute-modes--gpu-tiers-step-3) · [Cloud Accounts & Secret Store](compute-and-environments.md#cloud-accounts--secret-store)

---

### 5. Build, Test in Playground & Share
Watch live build logs, compare your new model against the original teacher in the **Eval Scorecard**, chat with built-in **Web Search MCP Tools**, export to **GGUF / Ollama** in one click, or share a secret-free `.smallerlm.json` recipe.

![Step 4: Live Build Pipeline](images/wizard_step4_run.png)

![Playground & Eval](images/playground_chat.png)

- **Deep dive:** [Playground & Eval](playground-eval-mcp.md#playground--eval-playground--eval) · [1-Click GGUF & Ollama Export](playground-eval-mcp.md#1-click-gguf--ollama-export) · [MCP Tools & Servers](playground-eval-mcp.md#mcp-tools--servers-mcp-tools) · [Projects & Secret-Free Recipes](recipes-hf-and-drivers.md#projects--secret-free-smallerlmjson-recipes)

---

## Documentation Index

| Guide | What You Will Learn |
|---|---|
| [Getting Started](getting-started.md) | Installing and launching `smallerlm`, CLI flags (`--mock`, `--project`), window layout, and a 5-minute end-to-end walkthrough. |
| [Models, Goals & Routing](models-and-routing.md) | Recommended starter models (`Qwen/Qwen3-4B`, `Qwen/Qwen3-0.6B`), architecture compatibility checks, 4 plain-English Goals, 9 ML Operation Drivers, Quality Presets, and Target Runtimes. |
| [Dataset Studio](dataset-studio.md) | Turning prompts or documents into 90/10 train/validation `.jsonl` datasets via LiteLLM, Local PII Scrubber, Fit Check, and Hard USD Budget Caps. |
| [Compute & Environments](compute-and-environments.md) | Running locally, on Remote Daemons, serverless Cloud GPUs (HF Jobs, Modal, RunPod, SkyPilot, SSH), or Hybrid; managing API keys in `secrets.json` and isolated `~/.smallerlm/envs/` venvs. |
| [Daemon Mode, Remote Runners & MCP API](daemon-and-mcp-api.md) | Running `smallerlm --daemon`, API key auth (`Bearer` / `X-API-Key`), multi-computer orchestration, connecting AI Coding Agents via `/mcp`, and using the `/explorer` Web UI. |
| [Playground, Eval & MCP Tools](playground-eval-mcp.md) | Serving models locally (`llama_server`, `ollama`, `vllm`), GGUF/Ollama export, Qwen3 `/think` mode, Before vs. After Eval Scorecards, and MCP Web Search. |
| [Recipes, HF Hub & Custom Drivers](recipes-hf-and-drivers.md) | Saving `project.smallerlm.json`, sharing secret-free `.smallerlm.json` recipes, publishing to Hugging Face Hub, Native Web UI Launcher, and adding folder-per-driver plugins. |
