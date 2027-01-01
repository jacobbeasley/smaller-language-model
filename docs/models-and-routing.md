# Models, Goals & Routing

## Recommended Starter Models

SmallerLanguageModel ships with a curated starter catalog in `smallerlm/config/defaults.json` so you never face a blank Hugging Face Repo ID box.

![Step 2: Model & Data](images/wizard_step2_inputs.png)

| Model ID | Size | License & Gating | Architecture | Role |
|---|---|---|---|---|
| **`Qwen/Qwen3-4B`** | 4.0B | Apache 2.0, Ungated | `dense_transformer` | **Recommended User Default** — 32K native context (131K YaRN), `/think` & `/no_think` modes, native MCP tool calling, ~2.5 GB at `Q4_K_M` GGUF, compatible with all 9 ML toolkits. |
| **`Qwen/Qwen3-0.6B`** | 0.6B | Apache 2.0, Ungated | `dense_transformer` | **CI Integration Model** — Same Qwen3 dense architecture & tool-calling template for fast CPU/cheap-GPU testing (`RUN_REAL_TESTS=1`). |
| **`Qwen/Qwen3.5-4B`** | 4.0B | Apache 2.0, Ungated | `hybrid_multimodal` | Next-gen hybrid architecture (Gated DeltaNet + Vision); ideal for Unsloth, vLLM, and `llama.cpp`. |
| **`google/gemma-4-e4b`** | 4.0B | Apache 2.0, Ungated | `dense_transformer` | Edge-optimized 4B model with native function calling and structured JSON output. |
| **`microsoft/Phi-4-mini-instruct`** | 3.8B | MIT, Ungated | `dense_transformer` | Compact reasoning specialist (131K context). |

### Architecture Compatibility Warnings
Dense-only pruners (**PARE** and **Nyuntam**) require `arch_type: "dense_transformer"`. If you pair a hybrid model like `Qwen/Qwen3.5-4B` with a dense-only pruner, Step 2 and Step 3 automatically display an **Architecture Warning** badge recommending `Qwen/Qwen3-4B` or switching engines.

---

## Plain-English Goals & 9 ML Operation Drivers

In Step 1, you choose a Goal; `smallerlm/core/router.py` queries `OPERATION_FACTORY` (`smallerlm/drivers/operations/`) and selects the best driver chain for your hardware:

| Goal ID | Plain-English Goal | Default Driver Chain | Alternative Swappable Drivers |
|---|---|---|---|
| `shrink_rebuild` | **1. Shrink & Rebuild a Giant Model** | **PARE** (CPU Prune) → **NVIDIA NeMo** (Distill) → **NVIDIA ModelOpt** (Quantize) | **Nyuntam**, **Arcee DistillKit**, **vLLM llm-compressor** |
| `teach_data` | **2. Teach an Existing Model My Data** | **Unsloth** (1x GPU ≤24 GB) or **LLaMA-Factory** (Multi-GPU) | **HF AutoTrain** |
| `clone_brain` | **3. Clone a Smart Model's Brain** | **Arcee DistillKit** (auto Offline Mode if VRAM < 48 GB) | **NVIDIA NeMo** |
| `smaller_faster` | **4. Make a Model Smaller & Faster** | **vLLM llm-compressor** | **NVIDIA ModelOpt**, **Nyuntam** |

---

## Quality Presets, Target Runtimes & Engine Overrides

![Step 3: Compute & Quality](images/wizard_step3_review.png)

### Quality Presets
| Preset | Epochs | LoRA Rank (`r`) | Max Seq Len | Quantization |
|---|---|---|---|---|
| **Fast Draft** (`fast_draft`) | 1 | 16 | 2048 | `Q4_K_M` |
| **Balanced (Recommended)** (`balanced`) | 2 | 32 | 4096 | `Q4_K_M` |
| **Max Quality** (`max_quality`) | 3 | 64 | 8192 | `Q5_K_M` |

### Target Runtimes
- **`GGUF / Ollama`**: Quantized GGUF output ready for `llama-server` and `ollama create`.
- **`vLLM (FP8 / AWQ / Safetensors)`**: High-throughput server format.
- **`Hugging Face Safetensors`**: Standard unquantized / merged HF checkpoint.

### Customize Engines (Advanced)
Expand **▸ Customize Engines (Advanced)** in Step 3 to override any stage's auto-selected ML driver with any installed operation driver.
