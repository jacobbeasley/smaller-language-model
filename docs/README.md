# SmallerLanguageModel (`smallerlm`) Documentation

Welcome to the official documentation for **SmallerLanguageModel** (`smallerlm`), a zero-dependency Python 3.10+ desktop GUI for building synthetic datasets, shrinking, fine-tuning, distilling, quantizing, evaluating, publishing, and chatting with custom Large Language Models.

![SmallerLanguageModel Overview](images/wizard_step1_goal.png)

## Documentation Index

| Guide | What You Will Learn |
|---|---|
| [Getting Started](getting-started.md) | Installing and launching `smallerlm`, CLI flags (`--mock`, `--project`), window layout, and a 5-minute end-to-end walkthrough. |
| [Models, Goals & Routing](models-and-routing.md) | Recommended starter models (`Qwen/Qwen3-4B`, `Qwen/Qwen3-0.6B`), architecture compatibility checks, 4 plain-English Goals, 9 ML Operation Drivers, Quality Presets, and Target Runtimes. |
| [Dataset Studio](dataset-studio.md) | Turning prompts or documents into 90/10 train/validation `.jsonl` datasets via LiteLLM, Local PII Scrubber, Fit Check, and Hard USD Budget Caps. |
| [Compute & Environments](compute-and-environments.md) | Running locally, on serverless Cloud GPUs (HF Jobs, Modal, RunPod, SkyPilot, SSH), or Hybrid; managing API keys in `secrets.json` and isolated `~/.smallerlm/envs/` venvs. |
| [Playground, Eval & MCP Tools](playground-eval-mcp.md) | Serving models locally (`llama_server`, `ollama`, `vllm`), GGUF/Ollama export, Qwen3 `/think` mode, Before vs. After Eval Scorecards, and MCP Web Search. |
| [Recipes, HF Hub & Custom Drivers](recipes-hf-and-drivers.md) | Saving `project.smallerlm.json`, sharing secret-free `.smallerlm.json` recipes, publishing to Hugging Face Hub, Native Web UI Launcher, and adding folder-per-driver plugins. |
