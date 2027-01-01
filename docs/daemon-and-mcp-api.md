# Daemon Mode, Remote Runners & MCP-Compatible API

`smallerlm` can run headlessly as an HTTP/REST and **MCP-compatible** daemon (`smallerlm --daemon`), or be started directly from the **Daemon & API** sidebar view in the Desktop GUI. This enables two powerful workflows:

1. **Multi-Computer Orchestration**: Run `smallerlm --daemon` on multiple machines (for example, a high-RAM CPU box for pruning/data prep and a GPU workstation for fine-tuning) and register them as **Remote Daemon Runners**.
2. **AI Coding Agent Orchestration**: Connect any MCP-compatible AI Coding Agent (Antigravity, Claude Code, Cursor, Gemini CLI, etc.) to `POST /mcp` to plan pipelines, generate synthetic datasets, run training stages, evaluate models, and chat—all programmatically.

![Daemon, MCP API & Remote Runners](images/daemon_and_remote_runners.png)

---

## 1. Running as a Daemon (`--daemon`)

Launch the daemon from the CLI (or click **Start Daemon** in **System -> Daemon & API**):

```powershell
# Localhost only (default 127.0.0.1:8765)
python main.py --daemon

# Simulation mode for testing & dry runs
python main.py --daemon --mock

# Expose on LAN / cluster (auto-enables API key auth unless --no-auth is passed)
python main.py --daemon --host 0.0.0.0 --port 8765
```

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--daemon` | `false` | Run headless HTTP/REST/MCP daemon instead of the Desktop GUI. |
| `--host` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN/remote access). |
| `--port` | `8765` | TCP listen port. |
| `--require-api-key` | `false` (on loopback) | Require API key authentication even on `127.0.0.1`. |
| `--api-key <key>` | `SMALLERLM_DAEMON_API_KEY` | Explicit API key (falls back to env var or `SecretStore`). |
| `--no-auth` | `false` | Explicitly disable API key auth on non-loopback interfaces. |

---

## 2. API Key Authentication

When **Require API Key for Daemon APIs** is enabled (via `--require-api-key`, `--host 0.0.0.0`, or the Desktop GUI checkbox):

- If no key is provided, `smallerlm` generates a secure `slm_...` key and stores it in `~/.smallerlm/secrets.json` under `SMALLERLM_DAEMON_API_KEY`.
- All `/api/v1/*` and `/mcp` endpoints (except `/api/v1/health`, `/api/v1/openapi.json`, and `/explorer` shell) require either:
  - `Authorization: Bearer <api_key>`
  - `X-API-Key: <api_key>`
- In the Desktop GUI, you can generate, reveal, and save the API key, and **Copy `mcp.json` for AI Agents** automatically includes the `Authorization` header when enabled.

---

## 3. Remote Daemons & Multi-Computer Orchestration

1. Start `smallerlm --daemon --host 0.0.0.0 --port 8765` on each worker machine.
2. On your coordinator machine, open **System -> Daemon & API** and click **+ Add Remote Daemon** (providing the node name, URL such as `http://192.168.1.50:8765`, and optional API key).
   - Remote node metadata is saved in `~/.smallerlm/daemons.json`, while API keys are stored separately in `~/.smallerlm/secrets.json`.
3. Click **Ping All** to verify connectivity and inspect each node's detected GPU/VRAM/RAM.
4. In **Wizard Step 3 (Compute, Quality & Pre-Flight Review)**, select **Remote Daemon** and choose your **Target Daemon**—or set `stage_compute_overrides` (e.g., `{"stage_0": "remote_daemon:cpu-prep-node", "stage_1": "remote_daemon:gpu-workstation-1"}`) to route individual pipeline stages across different machines.

![Wizard Step 3 — Remote Daemon Selection](images/wizard_step3_review.png)

---

## 4. Built-in Web API & MCP Explorer (`/explorer`)

Every running daemon serves a zero-dependency interactive **API & MCP Explorer** at `http://<host>:<port>/explorer` (and `/`):

- Inspect live **Daemon Health**, **Hardware / GPUs**, **Remote Daemons**, and **Active Jobs**.
- Enter your **API Key** in the top bar (stored in browser `sessionStorage`) to authenticate requests.
- Browse and execute all **25 MCP Tools** (`POST /mcp`) and **REST Endpoints** (`/api/v1/*`), view formatted JSON responses, or copy ready-to-run `curl` and `mcp.json` snippets.

![Web API & MCP Explorer](images/api_explorer.png)

---

## 5. Connecting AI Coding Agents via MCP (`POST /mcp`)

The daemon implements **MCP Streamable HTTP (JSON-RPC 2.0)** at `/mcp` (`initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`).

Add this to your AI Coding Agent's `mcp.json` (or click **Copy mcp.json for AI Agents** in the GUI):

```json
{
  "mcpServers": {
    "smallerlm": {
      "url": "http://127.0.0.1:8765/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_API_KEY"
      }
    }
  }
}
```

### Exposed MCP Tools

- **Cluster & Hardware**: `get_daemon_status`, `get_hardware`, `list_drivers`, `list_environments`, `list_remote_daemons`, `register_remote_daemon`, `check_remote_daemon`
- **Models & Projects**: `list_models`, `search_hf_models`, `get_project`, `update_project`, `export_recipe`, `load_recipe`
- **Dataset Studio**: `generate_synthetic_dataset`
- **Pipelines & Jobs**: `plan_pipeline`, `run_pipeline`, `run_stage`, `list_jobs`, `get_job_status`, `get_job_logs`, `cancel_job`
- **Eval & Serving**: `run_evaluation`, `start_model_server`, `stop_model_server`, `chat_with_model`
