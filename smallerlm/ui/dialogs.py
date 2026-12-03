"""Help popovers, Settings modal, and Plain-English Error Translator."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict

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


def translate_error(raw_error: str) -> str:
    low = (raw_error or "").lower()
    for needle, friendly in ERROR_TRANSLATIONS:
        if needle in low:
            return f"{friendly}\n\nTechnical detail: {raw_error}"
    return raw_error or "An unexpected error occurred. Check the collapsible log drawer for details."


def show_help_dialog(parent: tk.Misc, state: AppState) -> None:
    win = tk.Toplevel(parent)
    win.title("SmallerLanguageModel — Quick Help")
    win.geometry("540x420")
    win.configure(bg=PALETTE["bg_canvas"])
    win.transient(parent)

    body = tk.Frame(win, bg=PALETTE["bg_canvas"], padx=20, pady=18)
    body.pack(fill="both", expand=True)

    tk.Label(body, text="How SmallerLanguageModel Works", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 8))
    tips = [
        "1. Pick a plain-English Goal in Step 1 (or resume a saved .smallerlm project).",
        "2. Use Qwen/Qwen3-4B (Recommended Starter) — ungated, Apache 2.0, works across all 9 toolkits.",
        "3. Need training data? Open Dataset Studio to turn a prompt or documents into clean JSONL (with automatic local PII scrubbing).",
        "4. Run on your own computer, on serverless Cloud GPUs (HF Jobs, Modal, RunPod, SkyPilot), or export clean scripts only.",
        "5. Test your finished model in Playground with live tok/s, Before vs. After Eval Scorecard, and Built-in Web Search MCP tools.",
    ]
    for t in tips:
        tk.Label(body, text=t, bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"], wraplength=480, justify="left").pack(anchor="w", pady=4)

    ttk.Button(body, text="Close", style="Accent.TButton", command=win.destroy).pack(anchor="e", pady=(16, 0))


def show_settings_dialog(parent: tk.Misc, state: AppState) -> None:
    win = tk.Toplevel(parent)
    win.title("Settings")
    win.geometry("500x370")
    win.configure(bg=PALETTE["bg_canvas"])
    win.transient(parent)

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
