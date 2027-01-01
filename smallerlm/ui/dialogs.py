"""Help popovers, Settings modal, and Plain-English Error Translator."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, Optional, Tuple

from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, THEMES, set_theme


ERROR_TRANSLATIONS: tuple[tuple[str, str], ...] = (
    ("out of memory", "GPU ran out of memory (VRAM). Try a smaller batch size, enable QLoRA 4-bit, or switch to a Pro Cloud GPU."),
    ("cuda out of memory", "GPU ran out of memory (VRAM). Try Fast Draft preset or a Cloud Pro GPU."),
    ("401", "Hugging Face authentication required. Sign in under Cloud Accounts or choose an ungated starter model like Qwen/Qwen3-4B."),
    ("gated", "This Hugging Face model requires accepting its license on huggingface.co and setting an HF Token."),
    ("timed out", "The stage exceeded its safety timeout cap. Increase the timeout in Step 3 or run a 2-Minute Smoke Test first."),
    ("no module named", "An isolated toolkit environment is not installed yet. Open the Environments tab to install it with one click."),
)

ERROR_ACTIONS: tuple[tuple[str, str, str], ...] = (
    ("out of memory", "Enable 2-Min Smoke Test", "enable_smoke"),
    ("cuda out of memory", "Enable 2-Min Smoke Test", "enable_smoke"),
    ("401", "Open Cloud Accounts", "goto_cloud"),
    ("gated", "Switch to Qwen/Qwen3-4B", "use_starter_model"),
    ("timed out", "Enable 2-Min Smoke Test", "enable_smoke"),
    ("no module named", "Open Environments", "goto_envs"),
)

CONTEXT_HELP: Dict[str, Tuple[str, str, str]] = {
    "wizard:1": (
        "Step 1 — Pick Your Goal",
        "Choose what you want your custom model to do in plain English. SmallerLanguageModel automatically picks the right ML toolkits behind the scenes.",
        "Click any goal card (or 'Run Quick Demo →' to train Qwen/Qwen3-0.6B on the Jacob Beasley career dataset), then click 'Next →'.",
    ),
    "wizard:2": (
        "Step 2 — Starting Model & Training Data",
        "Pick the base model to customize (Qwen/Qwen3-4B works out of the box with no gated login) and point to your training dataset (.jsonl, .csv, or .txt).",
        "No dataset yet? Click 'Use Sample Dataset' to try immediately, or 'Build a Dataset with AI →' to generate one.",
    ),
    "wizard:3": (
        "Step 3 — Compute, Quality & Pre-Flight Check",
        "Choose how fast vs. thorough to train, and where to run (your computer or a cloud GPU). Pre-Flight Check verifies everything before you spend time or money.",
        "Turn on '2-Minute Smoke Test' for a quick sanity check, or click 'Build My Model →' to start.",
    ),
    "wizard:4": (
        "Step 4 — Live Build Pipeline",
        "Watch each stage run with live logs. When finished, Post-Build Actions unlock so you can test, evaluate, or export your model.",
        "Click 'Test in Playground' or 'Run Eval Scorecard' once the build completes.",
    ),
    "projects": (
        "Projects",
        "Browse all saved and built projects, inspect disk usage and GGUF artifacts, resume a build, open in Playground, or delete old outputs.",
        "Click Details ▾ to inspect a project's files, or Playground to test it.",
    ),
    "dataset_studio": (
        "Dataset Studio",
        "Generate clean training data from a plain-English description or local documents (.txt, .md, .csv, .docx, .pdf). Sensitive info is scrubbed locally before any API call.",
        "Generate rows in Tab 1, review & export the 90/10 split in Tab 2, then click 'Use This Dataset in Wizard →'.",
    ),
    "playground": (
        "Playground & Eval",
        "Chat with your model, compare Base vs. Fine-tuned outputs side-by-side (A/B), or run an automated Eval Scorecard.",
        "Enable 'MCP Tools (Web Search)' to let the model search the web, or 'Reasoning Mode' for Qwen3 /think.",
    ),
    "mcp": (
        "MCP Tools",
        "Connect external tools (like the built-in Web Search server) using the Model Context Protocol so your model can look up live facts.",
        "Test a tool right here, or toggle MCP Tools on in Playground.",
    ),
    "models_hf": (
        "My Models & Hugging Face",
        "Search Hugging Face models, convert trained models to GGUF for Ollama/llama.cpp, or publish your model with an auto-generated Model Card.",
        "Select an output folder to export GGUF or push to Hugging Face.",
    ),
    "cloud": (
        "Cloud Accounts & API Keys",
        "Store your Hugging Face token, GPU cloud keys (Modal, RunPod, HF Jobs), and LLM API keys locally in ~/.smallerlm/secrets.json.",
        "Paste a key and click Save. Keys are never included in exported recipes.",
    ),
    "daemon": (
        "Daemon, MCP API & Remote Runners",
        "Run SmallerLanguageModel as a headless background server or connect to another machine on your network with a GPU.",
        "Start the local daemon to browse /explorer or connect AI coding agents via /mcp.",
    ),
    "envs": (
        "Isolated Environments",
        "Each ML toolkit (Unsloth, NeMo, LiteLLM, etc.) lives in its own isolated virtual environment under ~/.smallerlm/envs/.",
        "Click 'Install / Repair' on any toolkit you want to run locally.",
    ),
    "launcher": (
        "Tool Launcher",
        "Quick-launch companion web UIs (like Ollama, vLLM, or Open WebUI) installed on your machine.",
        "Click Launch on any detected local tool.",
    ),
}


def get_context_help(active_view: str, wizard_step: int = 1) -> Tuple[str, str, str]:
    key = f"wizard:{wizard_step}" if active_view == "wizard" else active_view
    return CONTEXT_HELP.get(
        key,
        (
            "How SmallerLanguageModel Works",
            "Follow the 4-step wizard (Goal → Model & Data → Compute & Quality → Build & Export) to customize and test a smaller LLM.",
            "Switch to 'Guided' mode in the top bar for plain-English defaults and simplified controls.",
        ),
    )


def match_error_action(raw_error: str) -> Optional[Tuple[str, str]]:
    low = (raw_error or "").lower()
    for needle, label, action_key in ERROR_ACTIONS:
        if needle in low:
            return label, action_key
    return None


def translate_error(raw_error: str) -> str:
    low = (raw_error or "").lower()
    for needle, friendly in ERROR_TRANSLATIONS:
        if needle in low:
            return f"{friendly}\n\nTechnical detail: {raw_error}"
    return raw_error or "An unexpected error occurred. Check the collapsible log drawer for details."


def _run_error_action(state: AppState, action_key: str) -> None:
    if action_key == "goto_cloud":
        state.set_active_view("cloud")
    elif action_key == "goto_envs":
        state.set_active_view("envs")
    elif action_key == "use_starter_model":
        state.update_project(base_model_id="Qwen/Qwen3-4B")
        state.set_active_view("wizard")
        state.set_wizard_step(2)
    elif action_key == "enable_smoke":
        spec = state.project.compute_spec
        spec.smoke_test = True
        state.update_project(compute_spec=spec)
        state.set_active_view("wizard")
        state.set_wizard_step(3)


def show_actionable_error(parent: tk.Misc, state: AppState, title: str, raw_error: str) -> None:
    """Show a plain-English error dialog with a 1-click recovery button when available."""
    win = tk.Toplevel(parent)
    win.title(title)
    win.geometry("540x280")
    win.minsize(420, 220)
    win.configure(bg=PALETTE["bg_canvas"])
    win.transient(parent.winfo_toplevel())
    win.bind("<Escape>", lambda _e: win.destroy())
    try:
        win.grab_set()
    except tk.TclError:
        pass

    body = tk.Frame(win, bg=PALETTE["bg_canvas"], padx=20, pady=16)
    body.pack(fill="both", expand=True)

    tk.Label(
        body,
        text=title,
        bg=PALETTE["bg_canvas"],
        fg=PALETTE["danger"],
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w", pady=(0, 8))

    msg = translate_error(raw_error)
    tk.Label(
        body,
        text=msg,
        bg=PALETTE["bg_canvas"],
        fg=PALETTE["text_primary"],
        wraplength=475,
        justify="left",
    ).pack(anchor="w", fill="x", expand=True)

    btns = tk.Frame(body, bg=PALETTE["bg_canvas"])
    btns.pack(fill="x", pady=(14, 0))
    ttk.Button(btns, text="Close", style="Secondary.TButton", command=win.destroy).pack(side="right")

    action = match_error_action(raw_error)
    if action is not None:
        label, action_key = action

        def _fix() -> None:
            win.destroy()
            _run_error_action(state, action_key)

        ttk.Button(btns, text=label, style="Accent.TButton", command=_fix).pack(side="right", padx=(0, 8))


def show_help_dialog(parent: tk.Misc, state: AppState) -> None:
    win = tk.Toplevel(parent)
    win.title("SmallerLanguageModel — Contextual Help")
    win.geometry("560x460")
    win.minsize(460, 360)
    win.configure(bg=PALETTE["bg_canvas"])
    win.transient(parent.winfo_toplevel())
    win.bind("<Escape>", lambda _e: win.destroy())
    try:
        win.grab_set()
    except tk.TclError:
        pass

    body = tk.Frame(win, bg=PALETTE["bg_canvas"], padx=20, pady=18)
    body.pack(fill="both", expand=True)

    ctx_title, ctx_desc, ctx_next = get_context_help(state.active_view, state.wizard_step)
    tk.Label(body, text=ctx_title, bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 6))
    tk.Label(body, text=ctx_desc, bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], wraplength=510, justify="left").pack(anchor="w", pady=(0, 8))

    next_box = tk.Frame(body, bg=PALETTE["accent_soft"], padx=10, pady=8)
    next_box.pack(fill="x", pady=(0, 12))
    tk.Label(next_box, text=f"Next step: {ctx_next}", bg=PALETTE["accent_soft"], fg=PALETTE["accent"], font=("Segoe UI", 9, "bold"), wraplength=490, justify="left").pack(anchor="w")

    tk.Label(body, text="Full 5-Step Overview", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 4))
    tips = [
        "1. Pick a plain-English Goal in Step 1 (or try the Jacob Beasley Career Quick Demo to train career facts into Qwen/Qwen3-0.6B).",
        "2. Use Qwen/Qwen3-4B (Recommended Starter) — ungated, Apache 2.0, works across all 9 toolkits.",
        "3. Need training data? Use the Sample Dataset button or Dataset Studio (with automatic local PII scrubbing).",
        "4. Run on your own computer, on serverless Cloud GPUs, or export clean scripts only.",
        "5. Test your finished model in Playground with live tok/s, Eval Scorecard, and Built-in Web Search.",
    ]
    for t in tips:
        tk.Label(body, text=t, bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"], wraplength=500, justify="left", font=("Segoe UI", 9)).pack(anchor="w", pady=2)

    ttk.Button(body, text="Got It", style="Accent.TButton", command=win.destroy).pack(anchor="e", pady=(14, 0))


def _center_on_parent(win: tk.Toplevel, parent: tk.Misc, width: int, height: int) -> None:
    """Position a dialog centered over its parent top-level window."""
    parent_win = parent.winfo_toplevel()
    parent_win.update_idletasks()
    pw = parent_win.winfo_width()
    ph = parent_win.winfo_height()
    if pw > 1 and ph > 1:
        x = max(0, parent_win.winfo_rootx() + (pw - width) // 2)
        y = max(0, parent_win.winfo_rooty() + (ph - height) // 2)
        win.geometry(f"{width}x{height}+{x}+{y}")
    else:
        win.geometry(f"{width}x{height}")


def show_settings_dialog(parent: tk.Misc, state: AppState) -> None:
    win = tk.Toplevel(parent)
    win.title("Settings")
    win.configure(bg=PALETTE["bg_canvas"])
    win.transient(parent.winfo_toplevel())
    _center_on_parent(win, parent, 500, 380)
    win.bind("<Escape>", lambda _e: win.destroy())
    win.lift()
    win.focus_set()
    try:
        win.grab_set()
    except tk.TclError:
        pass

    body = tk.Frame(win, bg=PALETTE["bg_canvas"], padx=20, pady=18)
    body.pack(fill="both", expand=True)

    tk.Label(body, text="Application Settings", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 12))

    # Theme selector
    theme_row = tk.Frame(body, bg=PALETTE["bg_canvas"])
    theme_row.pack(fill="x", pady=(0, 10))
    tk.Label(theme_row, text="Color Theme:", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
    theme_ids = list(THEMES.keys())
    label_to_id = {THEMES[tid]["label"]: tid for tid in theme_ids}
    current_label = THEMES.get(state.theme, THEMES["light"])["label"]
    theme_var = tk.StringVar(value=current_label)
    theme_cb = ttk.Combobox(
        theme_row,
        textvariable=theme_var,
        values=[THEMES[tid]["label"] for tid in theme_ids],
        state="readonly",
        width=26,
    )
    theme_cb.pack(side="left", padx=(10, 0))

    mock_var = tk.BooleanVar(value=state.mock_mode)
    tk.Checkbutton(
        body,
        text="Simulation Mode (--mock) — zero downloads, simulated builds & evals",
        variable=mock_var,
        bg=PALETTE["bg_canvas"],
        fg=PALETTE["text_primary"],
        activebackground=PALETTE["bg_canvas"],
        activeforeground=PALETTE["text_primary"],
        selectcolor=PALETTE["select_bg"],
    ).pack(anchor="w", pady=4)

    guided_var = tk.BooleanVar(value=state.guided_mode)
    tk.Checkbutton(
        body,
        text="Guided Mode (plain-English labels & recommended defaults)",
        variable=guided_var,
        bg=PALETTE["bg_canvas"],
        fg=PALETTE["text_primary"],
        activebackground=PALETTE["bg_canvas"],
        activeforeground=PALETTE["text_primary"],
        selectcolor=PALETTE["select_bg"],
    ).pack(anchor="w", pady=4)

    hw: Dict[str, object] = state.hardware.to_dict()
    hw_text = f"Detected Hardware: {hw.get('cpu_cores')} CPU cores | {hw.get('ram_gb')} GB RAM | {hw.get('total_vram_gb')} GB VRAM"
    tk.Label(body, text=hw_text, bg=PALETTE["bg_card"], fg=PALETTE["text_muted"], padx=10, pady=8).pack(fill="x", pady=(14, 10))

    def _save() -> None:
        prev_theme = state.theme
        new_theme = label_to_id.get(theme_var.get(), "light")
        state.mock_mode = mock_var.get()
        state.guided_mode = guided_var.get()
        state.theme = new_theme
        state.save_settings()
        win.destroy()
        if new_theme != prev_theme:
            set_theme(new_theme)
            state.bus.publish("theme_changed", new_theme)
        state.bus.publish("settings_changed", None)

    btns = tk.Frame(body, bg=PALETTE["bg_canvas"])
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Cancel", style="Secondary.TButton", command=win.destroy).pack(side="right", padx=(8, 0))
    ttk.Button(btns, text="Save", style="Accent.TButton", command=_save).pack(side="right")
