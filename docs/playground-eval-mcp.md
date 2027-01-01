# Playground, Eval Scorecard & MCP Tools

## Playground & Eval (`Playground / Eval`)

![Playground Chat](images/playground_chat.png)

### 1. Chat & MCP Tools Tab
- **Model & Endpoint**: Point to any OpenAI-compatible local endpoint (`http://localhost:11434/v1` for Ollama, `http://127.0.0.1:8080/v1` for `llama-server`, `http://127.0.0.1:8000/v1` for `vLLM`) or test in `--mock` mode.
- **Serving Runtime Selector**: Auto-populated from `SERVING_FACTORY` (`smallerlm/drivers/serving/`: `llama_server`, `ollama`, `vllm`).
- **Reasoning Mode (`Qwen3 /think`)**: Automatically applies Qwen3's recommended non-greedy sampling parameters:
  - **Think Mode ON**: `temperature=0.6`, `top_p=0.95`, `top_k=20`
  - **Think Mode OFF**: `temperature=0.7`, `top_p=0.8`, `top_k=20`
- **Enable MCP Tools (Web Search)** & **Ask before running tools**: Injects enabled MCP tool schemas into the OpenAI `tools` payload and optionally prompts before executing each tool call, displaying live `tok/s` and `TTFT` metrics.

### 2. A/B Teacher vs. Student Tab
Run any prompt side-by-side against the **Original Teacher** and your **New SmallerLanguageModel** with throughput badges.

### 3. Eval Scorecard Tab
Runs the 10% held-out validation split (`val.jsonl` or built-in prompts) through both models and generates a **Before vs. After Evaluation Scorecard** measuring Throughput (`tok/s`), Speedup Factor, TTFT (`ms`), Footprint (`GB`), and **Quality Retention %**. Export as Markdown or embed directly into your Hugging Face Model Card.

---

## 1-Click GGUF & Ollama Export

`smallerlm/core/inference/gguf_exporter.py` converts finished checkpoints to quantized GGUF (`Q4_K_M`, `Q5_K_M`, `Q8_0`) via `llama-quantize` or Unsloth, writes a tuned `Modelfile` respecting Qwen3 sampling defaults, and runs `ollama create <model_name>`.

---

## MCP Tools & Servers (`MCP Tools`)

![MCP Tools](images/mcp_tools.png)

- **Built-in Web Search (`builtin_web_search`)**: Ships enabled by default using pure Python stdlib (`smallerlm/core/mcp/builtin_search.py`), exposing `web_search(query, max_results=5)` and `fetch_webpage(url)` with zero API keys or external packages.
- **Preset Gallery & `+ Add MCP Server`**: Toggle presets (`Local Filesystem`, `SQLite Database`, `GitHub`, `Fetch URL`) or add custom `stdio` / Streamable HTTP MCP servers.
- **Test Tools Console & `mcp.json`**: Click **Test Tools** on any card to run an `initialize` → `tools/list` → `tools/call` check, and use **Import / Export `mcp.json`** (`~/.smallerlm/mcp.json`).
