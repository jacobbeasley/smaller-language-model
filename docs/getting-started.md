# Getting Started

**SmallerLanguageModel** (`smallerlm`) runs on **Python 3.10+ standard library only** (`tkinter`, `ttk`, `urllib.request`, `subprocess`, `json`, `sqlite3`, `ctypes`). You do **not** need PyTorch, CUDA, LiteLLM, or cloud SDKs installed on your host machine to launch the app.

## Launching the Application

### Option 1: Run from Source
```powershell
# Normal mode
python main.py

# Simulation mode (zero downloads, mocked hardware & builds)
python main.py --mock

# Open an existing project directly
python main.py --project path/to/project.smallerlm.json
```

### Option 2: Install as a CLI Tool (`uv` or `pipx`)
```powershell
uv tool install .
smallerlm --mock
```

### CLI Options
| Flag | Description |
|---|---|
| `--mock` | Launches in Simulation Mode with mocked hardware (`24 GB` GPU, `64 GB` RAM), zero downloads, and simulated stage execution. Ideal for exploring the UI or testing pipelines offline. |
| `--project <path>` | Loads a saved `project.smallerlm.json` workspace immediately on startup. |

---

## Window Layout & Navigation

![Step 1: Goal Selection](images/wizard_step1_goal.png)

- **Header Bar**:
  - **Mode Selector (`Guided` / `Advanced`)**: Plain-English guided labels vs. advanced controls.
  - **`Import Recipe`**: Loads a shared, secret-free `.smallerlm.json` recipe into Step 2.
  - **`HF ● Connected` / `HF ○ Sign In`**: Shows your Hugging Face authentication status; click to open Cloud Accounts.
  - **`⚙ Settings`**: Toggle `--mock` simulation mode, Guided mode, and inspect detected hardware.
- **Left Sidebar (8 Views)**:
  1. `New Project` (4-Step Wizard)
  2. `Dataset Studio`
  3. `Playground / Eval`
  4. `MCP Tools`
  5. `My Models & HF`
  6. `Cloud Accounts`
  7. `Environments`
  8. `Tool Launcher`
- **Footer Bar**: Includes `? Help`, `← Back`, and `Next →` wizard navigation.

---

## 5-Minute End-to-End Walkthrough (`--mock`)

1. **Step 1 (Goal)**: Choose **2. Teach an Existing Model My Data** (or any of the 4 Goal Cards) and click **Next →**.
2. **Dataset Studio (Optional)**: Click **Dataset Studio** in the sidebar (or **Build a Dataset with AI →** in Step 2), enter a domain prompt, keep **Local PII Scrubber** checked, click **Generate Dataset**, and click **Use in New Project →**.
3. **Step 2 (Model & Data)**: Confirm **`Qwen/Qwen3-4B`** is selected, verify your dataset path and output folder, and click **Next →**.
4. **Step 3 (Compute & Quality)**: Pick **Balanced (Recommended)**, choose **My Computer**, **Cloud GPU**, or **Hybrid**, optionally check **2-Minute Smoke Test**, and click **Build My Model →** (or **Export Scripts Only (Dry Run)**).
5. **Step 4 (Live Run)**: Watch each stage execute with live logs, then click **Run Eval Scorecard**, **Test in Playground**, **Export GGUF / Ollama**, **Publish to HF**, or **Share Recipe (.smallerlm.json)**.

![Step 4: Live Build Pipeline](images/wizard_step4_run.png)
