"""Self-contained zero-dependency Web API & MCP Explorer HTML page."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from smallerlm.core.daemon.mcp_api import MCP_TOOLS


REST_ENDPOINTS: List[Dict[str, Any]] = [
    {"method": "GET", "path": "/api/v1/health", "summary": "Daemon health & auth status", "body": None},
    {"method": "GET", "path": "/api/v1/hardware", "summary": "Local hardware & GPU profile", "body": None},
    {"method": "GET", "path": "/api/v1/models", "summary": "Starter & local models", "body": None},
    {"method": "GET", "path": "/api/v1/drivers", "summary": "Operation, compute & serving drivers", "body": None},
    {"method": "GET", "path": "/api/v1/envs", "summary": "Isolated Python environments", "body": None},
    {"method": "GET", "path": "/api/v1/project", "summary": "Get active ProjectConfig", "body": None},
    {"method": "PUT", "path": "/api/v1/project", "summary": "Update active ProjectConfig", "body": {"goal_id": "teach_data", "quality_preset": "balanced"}},
    {"method": "POST", "path": "/api/v1/pipeline/plan", "summary": "Build multi-stage PipelinePlan", "body": {}},
    {"method": "POST", "path": "/api/v1/pipeline/run", "summary": "Run full pipeline asynchronously", "body": {}},
    {"method": "GET", "path": "/api/v1/jobs", "summary": "List all daemon jobs", "body": None},
    {"method": "GET", "path": "/api/v1/daemons", "summary": "List registered remote daemons", "body": None},
    {"method": "POST", "path": "/api/v1/daemons", "summary": "Register a remote daemon runner", "body": {"name": "gpu-box-1", "url": "http://192.168.1.50:8765", "api_key": ""}},
    {"method": "POST", "path": "/api/v1/dataset/generate", "summary": "Generate synthetic dataset", "body": {"recipe": {"recipe_type": "domain_series", "domain_description": "Customer support assistant", "target_rows": 10}}},
    {"method": "POST", "path": "/api/v1/eval/run", "summary": "Run Before vs. After evaluation", "body": {"teacher_model": "Qwen/Qwen3-4B", "student_model": "My SmallerLM"}},
    {"method": "POST", "path": "/api/v1/serve/start", "summary": "Start local inference server", "body": {"backend_id": "_mock", "model_id": "Qwen/Qwen3-4B"}},
    {"method": "POST", "path": "/api/v1/chat", "summary": "Chat with active model server", "body": {"prompt": "Hello! What can you do?", "thinking_mode": False}},
]


def render_explorer_html(require_api_key: bool = False, host_label: str = "127.0.0.1:8765") -> str:
    """Return a self-contained HTML/CSS/JS Web API & MCP Explorer."""
    endpoints_json = json.dumps(REST_ENDPOINTS)
    tools_json = json.dumps(MCP_TOOLS)
    auth_badge = "API Key Required" if require_api_key else "Open (No API Key)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SmallerLanguageModel — Daemon API &amp; MCP Explorer</title>
  <style>
    :root {{
      --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #3b82f6; --accent-hover: #2563eb;
      --green: #10b981; --amber: #f59e0b; --red: #ef4444;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }}
    header {{
      display: flex; align-items: center; justify-content: space-between; gap: 16px;
      padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; }}
    .pill {{
      font-size: 11px; padding: 3px 9px; border-radius: 999px; font-weight: 600;
      background: rgba(59,130,246,0.18); color: #93c5fd; border: 1px solid rgba(59,130,246,0.35);
    }}
    .pill.warn {{ background: rgba(245,158,11,0.18); color: #fcd34d; border-color: rgba(245,158,11,0.35); }}
    .pill.ok {{ background: rgba(16,185,129,0.18); color: #6ee7b7; border-color: rgba(16,185,129,0.35); }}
    .auth-bar {{ display: flex; align-items: center; gap: 8px; }}
    input, textarea, select {{
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 7px 10px; font-family: var(--mono); font-size: 12px;
    }}
    button {{
      background: var(--accent); color: white; border: none; border-radius: 6px;
      padding: 7px 13px; font-weight: 600; font-size: 12px; cursor: pointer;
    }}
    button:hover {{ background: var(--accent-hover); }}
    button.secondary {{ background: #334155; }}
    button.secondary:hover {{ background: #475569; }}
    .main {{ display: grid; grid-template-columns: 310px 1fr; flex: 1; min-height: 0; }}
    aside {{
      background: var(--panel); border-right: 1px solid var(--border); overflow-y: auto; padding: 12px;
    }}
    .sec-title {{ font-size: 11px; font-weight: 700; color: var(--muted); letter-spacing: 0.06em; margin: 12px 6px 6px; text-transform: uppercase; }}
    .nav-item {{
      display: flex; align-items: center; gap: 8px; width: 100%; text-align: left;
      background: transparent; color: var(--text); padding: 7px 8px; border-radius: 6px; margin-bottom: 2px;
      font-size: 12px; font-weight: 500;
    }}
    .nav-item:hover {{ background: rgba(255,255,255,0.06); }}
    .nav-item.active {{ background: rgba(59,130,246,0.2); color: #93c5fd; }}
    .badge-m {{
      font-family: var(--mono); font-size: 10px; font-weight: 700; padding: 2px 5px; border-radius: 4px; min-width: 40px; text-align: center;
    }}
    .m-GET {{ background: rgba(16,185,129,0.2); color: #6ee7b7; }}
    .m-POST {{ background: rgba(59,130,246,0.2); color: #93c5fd; }}
    .m-PUT {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
    .m-MCP {{ background: rgba(168,85,247,0.22); color: #d8b4fe; }}
    .content {{ display: flex; flex-direction: column; overflow-y: auto; padding: 18px 22px; gap: 14px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
    .card h3 {{ margin: 0 0 6px; font-size: 13px; color: var(--muted); font-weight: 600; }}
    .card .val {{ font-size: 18px; font-weight: 700; }}
    .split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
    pre {{
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; margin: 0; overflow: auto; font-family: var(--mono); font-size: 12px; max-height: 360px;
    }}
    textarea.editor {{ width: 100%; min-height: 150px; resize: vertical; }}
    .row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>SmallerLanguageModel Daemon</span>
      <span class="pill">API &amp; MCP Explorer</span>
      <span id="authBadge" class="pill {'warn' if require_api_key else 'ok'}">{auth_badge}</span>
    </div>
    <div class="auth-bar">
      <input id="apiKeyInput" type="password" placeholder="API Key (Bearer / X-API-Key)" style="width: 240px;" />
      <button class="secondary" onclick="saveApiKey()">Apply Key</button>
      <button class="secondary" onclick="refreshCluster()">Refresh Status</button>
    </div>
  </header>

  <div class="main">
    <aside id="sidebar">
      <div class="sec-title">MCP Tools (POST /mcp)</div>
      <div id="mcpList"></div>
      <div class="sec-title">REST API (/api/v1)</div>
      <div id="restList"></div>
    </aside>

    <div class="content">
      <div class="cards">
        <div class="card"><h3>Daemon Health</h3><div id="statHealth" class="val">Checking...</div><div id="statHost" class="muted">{host_label}</div></div>
        <div class="card"><h3>Hardware / GPUs</h3><div id="statHw" class="val">—</div><div id="statHwSub" class="muted"></div></div>
        <div class="card"><h3>Remote Daemons</h3><div id="statNodes" class="val">—</div><div class="muted">Destination runners</div></div>
        <div class="card"><h3>Active &amp; Recent Jobs</h3><div id="statJobs" class="val">—</div><div class="muted">Async stages &amp; pipelines</div></div>
      </div>

      <div class="card">
        <div class="row" style="margin-bottom: 10px;">
          <div>
            <strong id="opTitle" style="font-size: 15px;">Select an MCP Tool or REST Endpoint</strong>
            <div id="opDesc" class="muted">Click any item on the left to inspect parameters, send live requests, or copy snippets for AI Coding Agents.</div>
          </div>
          <div style="display:flex; gap:8px;">
            <button class="secondary" onclick="copyCurl()">Copy curl</button>
            <button class="secondary" onclick="copyMcpConfig()">Copy mcp.json</button>
            <button onclick="executeSelected()">Execute Request</button>
          </div>
        </div>

        <div class="split">
          <div>
            <div class="row" style="margin-bottom:6px;"><span class="muted">Request Payload (JSON)</span><span id="opEndpoint" class="muted" style="font-family:var(--mono);"></span></div>
            <textarea id="reqEditor" class="editor" spellcheck="false">{{}}</textarea>
          </div>
          <div>
            <div class="row" style="margin-bottom:6px;"><span class="muted">Response</span><span id="respMeta" class="muted" style="font-family:var(--mono);">—</span></div>
            <pre id="respOut">// Response JSON will appear here...</pre>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const REST_ENDPOINTS = {endpoints_json};
    const MCP_TOOLS = {tools_json};
    let selected = null;

    function getApiKey() {{
      return sessionStorage.getItem("smallerlm_api_key") || document.getElementById("apiKeyInput").value.trim();
    }}
    function saveApiKey() {{
      const k = document.getElementById("apiKeyInput").value.trim();
      sessionStorage.setItem("smallerlm_api_key", k);
      refreshCluster();
    }}
    function authHeaders() {{
      const h = {{ "Content-Type": "application/json" }};
      const k = getApiKey();
      if (k) {{
        h["Authorization"] = "Bearer " + k;
        h["X-API-Key"] = k;
      }}
      return h;
    }}

    function buildSidebar() {{
      const mcpEl = document.getElementById("mcpList");
      MCP_TOOLS.forEach((t, idx) => {{
        const btn = document.createElement("button");
        btn.className = "nav-item";
        btn.innerHTML = `<span class="badge-m m-MCP">MCP</span><span>${{t.name}}</span>`;
        btn.onclick = () => selectMcp(t, btn);
        mcpEl.appendChild(btn);
        if (idx === 0) selectMcp(t, btn);
      }});

      const restEl = document.getElementById("restList");
      REST_ENDPOINTS.forEach((ep) => {{
        const btn = document.createElement("button");
        btn.className = "nav-item";
        btn.innerHTML = `<span class="badge-m m-${{ep.method}}">${{ep.method}}</span><span>${{ep.path}}</span>`;
        btn.onclick = () => selectRest(ep, btn);
        restEl.appendChild(btn);
      }});
    }}

    function clearActive() {{
      document.querySelectorAll(".nav-item.active").forEach(el => el.classList.remove("active"));
    }}

    function selectMcp(tool, btn) {{
      clearActive(); btn.classList.add("active");
      selected = {{ kind: "mcp", tool }};
      document.getElementById("opTitle").textContent = "MCP Tool: " + tool.name;
      document.getElementById("opDesc").textContent = tool.description || "";
      document.getElementById("opEndpoint").textContent = "POST /mcp (JSON-RPC 2.0)";
      const sampleArgs = {{}};
      const props = (tool.inputSchema && tool.inputSchema.properties) || {{}};
      Object.keys(props).forEach(k => {{
        if (props[k].default !== undefined) sampleArgs[k] = props[k].default;
      }});
      document.getElementById("reqEditor").value = JSON.stringify({{
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: {{ name: tool.name, arguments: sampleArgs }}
      }}, null, 2);
    }}

    function selectRest(ep, btn) {{
      clearActive(); btn.classList.add("active");
      selected = {{ kind: "rest", ep }};
      document.getElementById("opTitle").textContent = `${{ep.method}} ${{ep.path}}`;
      document.getElementById("opDesc").textContent = ep.summary || "";
      document.getElementById("opEndpoint").textContent = `${{ep.method}} ${{ep.path}}`;
      document.getElementById("reqEditor").value = ep.body ? JSON.stringify(ep.body, null, 2) : "";
    }}

    async function executeSelected() {{
      if (!selected) return;
      const t0 = performance.now();
      const url = selected.kind === "mcp" ? "/mcp" : selected.ep.path;
      const method = selected.kind === "mcp" ? "POST" : selected.ep.method;
      const opts = {{ method, headers: authHeaders() }};
      const bodyText = document.getElementById("reqEditor").value.trim();
      if (method !== "GET" && bodyText) opts.body = bodyText;

      try {{
        const res = await fetch(url, opts);
        const ms = Math.round(performance.now() - t0);
        const text = await res.text();
        document.getElementById("respMeta").textContent = `HTTP ${{res.status}} · ${{ms}} ms`;
        try {{
          document.getElementById("respOut").textContent = JSON.stringify(JSON.parse(text), null, 2);
        }} catch {{
          document.getElementById("respOut").textContent = text;
        }}
      }} catch (err) {{
        document.getElementById("respMeta").textContent = "Network Error";
        document.getElementById("respOut").textContent = String(err);
      }}
    }}

    async function refreshCluster() {{
      try {{
        const hRes = await fetch("/api/v1/health");
        const h = await hRes.json();
        document.getElementById("statHealth").textContent = h.status === "ok" ? (h.mock_mode ? "Online (Mock)" : "Online") : "Error";

        const hwRes = await fetch("/api/v1/hardware", {{ headers: authHeaders() }});
        if (hwRes.status === 401) {{
          document.getElementById("statHw").textContent = "401 Auth Required";
          document.getElementById("statHwSub").textContent = "Enter API Key above";
          return;
        }}
        const hwData = await hwRes.json();
        const hw = hwData.hardware || hwData;
        const gpus = (hw.gpus || []).length;
        document.getElementById("statHw").textContent = `${{gpus}} GPU(s) · ${{hw.total_vram_gb || 0}} GB VRAM`;
        document.getElementById("statHwSub").textContent = `${{hw.cpu_cores || 0}} cores · ${{hw.ram_gb || 0}} GB RAM`;

        const dRes = await fetch("/api/v1/daemons", {{ headers: authHeaders() }});
        const dData = await dRes.json();
        document.getElementById("statNodes").textContent = `${{(dData.daemons || []).length}} Node(s)`;

        const jRes = await fetch("/api/v1/jobs", {{ headers: authHeaders() }});
        const jData = await jRes.json();
        document.getElementById("statJobs").textContent = `${{(jData.jobs || []).length}} Job(s)`;
      }} catch (e) {{
        document.getElementById("statHealth").textContent = "Offline";
      }}
    }}

    function copyCurl() {{
      if (!selected) return;
      const url = location.origin + (selected.kind === "mcp" ? "/mcp" : selected.ep.path);
      const method = selected.kind === "mcp" ? "POST" : selected.ep.method;
      const k = getApiKey();
      const auth = k ? ` -H "Authorization: Bearer ${{k}}"` : "";
      const body = document.getElementById("reqEditor").value.trim();
      const dataFlag = (method !== "GET" && body) ? ` -d '${{body.replace(/\\n/g, " ")}}'` : "";
      navigator.clipboard.writeText(`curl -s -X ${{method}}${{auth}} -H "Content-Type: application/json"${{dataFlag}} "${{url}}"`);
    }}

    function copyMcpConfig() {{
      const k = getApiKey();
      const entry = {{ url: location.origin + "/mcp" }};
      if (k) entry.headers = {{ Authorization: "Bearer " + k }};
      const cfg = {{ mcpServers: {{ smallerlm: entry }} }};
      navigator.clipboard.writeText(JSON.stringify(cfg, null, 2));
    }}

    document.getElementById("apiKeyInput").value = sessionStorage.getItem("smallerlm_api_key") || "";
    buildSidebar();
    refreshCluster();
  </script>
</body>
</html>"""
