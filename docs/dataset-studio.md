# Dataset Studio

**Dataset Studio** turns a plain-English domain description or local documents into a scrubbed, audited, 90% Train / 10% Validation `.jsonl` dataset using **LiteLLM** (`env_datagen`) across 100+ cloud and local LLM providers.

![Dataset Studio](images/dataset_studio.png)

## Tab 1: Create Dataset

### 1. Four Dataset Recipes
| Recipe | ID | What It Generates |
|---|---|---|
| **Domain Prompt Series (From Scratch)** | `domain_series` | 3-step prompt chain: Topic/Persona Expansion → Varied Instruction Generation → Frontier Expert Responses. |
| **Documents-to-Training Data** | `docs_to_qa` | Chunks `.txt`, `.md`, `.csv`, `.pdf`, or `.docx` files and extracts grounded Q&A / instruction pairs. |
| **Preference / Alignment Pairs (DPO / KTO)** | `dpo_pairs` | Generates `prompt`, `chosen` (frontier model), and `rejected` (smaller/constrained model) tuples. |
| **Tool-Use & MCP Traces (Agent Tuning)** | `mcp_traces` | Reads JSON schemas from enabled MCP servers (such as `web_search`) to synthesize multi-turn tool-calling trajectories. |

### 2. RAG vs. Fine-Tune Fit Check
Dataset Studio displays a Fit Check banner reminding you when to **fine-tune** (teaching style, format, or reasoning patterns) vs. when to **attach an MCP tool** (grounding in live or rapidly changing facts).

### 3. Local PII Scrubber (Zero-Dependency)
Before any prompt or document chunk is sent to LiteLLM, `smallerlm/core/dataset_studio/pii_scrubber.py` runs a local regex pass that detects and redacts:
- **Emails** → `[REDACTED_EMAIL]`
- **Phone numbers** → `[REDACTED_PHONE]`
- **SSNs** → `[REDACTED_SSN]`
- **Credit cards** (Luhn-validated) → `[REDACTED_CC]`
- **API keys** (`sk-...`, `hf_...`, `AIza...`, `AKIA...`, `ghp_...`) → `[REDACTED_API_KEY]`

Click **Test Scrubber** to preview redactions on your current domain prompt.

### 4. Document Chunking
- `.txt`, `.md`, `.csv`, and `.docx` are parsed and chunked in pure Python stdlib.
- `.pdf` extraction uses `pypdf` inside the isolated `env_datagen` environment.

### 5. Generator, Judge & Hard USD Budget Cap
- **Generator Model**: Any LiteLLM model string (e.g., `openai/gpt-4o-mini`, `anthropic/claude-3-5-sonnet-latest`, `gemini/gemini-2.5-flash`, `ollama/qwen3:4b`).
- **Target Rows**: Total rows to generate.
- **Hard Budget ($ USD)**: Automatically halts generation before exceeding your USD cap and checkpoints all completed rows to `draft.jsonl` so you can resume later without losing progress.

---

## Tab 2: Review & Export (90/10 Split)

- **Quality Auditor & Deduplication**: Filters rows by minimum `Judge Score` and removes exact/normalized duplicates.
- **Export Formats**: `chatml`, `sharegpt`, `dpo`, and `nemo`.
- **90/10 Split**: Automatically writes `train.jsonl` (90%) and `val.jsonl` (10%).
- **One-Click Handoff**: Click **Use in New Project →** to populate Step 2's Training Dataset and Validation Dataset paths and jump straight to the build wizard.
