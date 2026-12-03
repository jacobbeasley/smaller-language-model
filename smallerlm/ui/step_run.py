"""Wizard Step 4: Live Run Stage Cards, Logs, Stop & Post-Build Actions."""

from __future__ import annotations

import queue
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional
import webbrowser

from smallerlm.config.schema import StageResult
from smallerlm.core.recipes_io import export_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
from smallerlm.ui.dialogs import match_error_action, show_actionable_error, translate_error
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class StepRunView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState, runner: PipelineRunner) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.runner = runner
        self._stage_widgets: Dict[int, Dict[str, tk.Widget]] = {}
        self._logs_open = True
        self._start_ts = 0.0
        self._dashboard_url: Optional[str] = None
        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=24, pady=18)
        root.pack(fill="both", expand=True)

        top = tk.Frame(root, bg=PALETTE["bg_canvas"])
        top.pack(fill="x")
        tk.Label(
            top,
            text="Live Build Pipeline",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")

        self.status_lbl = tk.Label(top, text="Ready", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"], font=("Segoe UI", 10, "bold"))
        self.status_lbl.pack(side="right")

        ctrl = tk.Frame(root, bg=PALETTE["bg_canvas"])
        ctrl.pack(fill="x", pady=(10, 10))
        self.stop_btn = ttk.Button(ctrl, text="Stop & Terminate", style="Danger.TButton", command=self.runner.stop)
        self.stop_btn.pack(side="left")
        self.stop_btn.configure(state="disabled")
        self.dash_btn = ttk.Button(ctrl, text="Open Cloud Dashboard", style="Secondary.TButton", command=self._open_dashboard)
        self.dash_btn.pack(side="left", padx=(8, 0))
        self.dash_btn.configure(state="disabled")

        self.stages_box = tk.Frame(root, bg=PALETTE["bg_canvas"])
        self.stages_box.pack(fill="x", pady=6)

        # Collapsible Log Drawer
        self.log_toggle = ttk.Button(root, text="▾ Execution Logs", style="Secondary.TButton", command=self._toggle_logs)
        self.log_toggle.pack(anchor="w", pady=(10, 4))
        self.log_frame = tk.Frame(root, bg=PALETTE["bg_log"], padx=8, pady=8)
        self.log_frame.pack(fill="x")
        self.log_text = tk.Text(
            self.log_frame,
            height=10,
            bg=PALETTE["bg_log"],
            fg=PALETTE["fg_log"],
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
        )
        self.log_text.pack(fill="x")
        self.log_text.insert("1.0", "Waiting to start build. Click 'Build My Model →' in Step 3 to stream live logs here...\n")

        # Post-Build Actions
        self.post_card = CardFrame(root)
        self.post_card.pack(fill="x", pady=(14, 0))
        tk.Label(self.post_card, text="Post-Build Actions", bg=self.post_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))
        btns = tk.Frame(self.post_card, bg=self.post_card["bg"])
        btns.pack(fill="x")
        self._post_build_btns: List[ttk.Button] = []
        for label, style_name, cmd in (
            ("Run Eval Scorecard", "Accent.TButton", lambda: self.state.set_active_view("playground")),
            ("Test in Playground", "Secondary.TButton", lambda: self.state.set_active_view("playground")),
            ("Export GGUF / Ollama", "Secondary.TButton", lambda: self.state.set_active_view("models_hf")),
            ("Publish to HF", "Secondary.TButton", lambda: self.state.set_active_view("models_hf")),
        ):
            b = ttk.Button(btns, text=label, style=style_name, command=cmd)
            b.pack(side="left", padx=(0, 6))
            b.configure(state="disabled")
            self._post_build_btns.append(b)
        ttk.Button(btns, text="Share Recipe (.smallerlm.json)", style="Secondary.TButton", command=self._share_recipe).pack(side="left")

    def _toggle_logs(self) -> None:
        self._logs_open = not self._logs_open
        if self._logs_open:
            self.log_toggle.configure(text="▾ Execution Logs")
            self.log_frame.pack(fill="x", before=self.post_card)
        else:
            self.log_toggle.configure(text="▸ Execution Logs")
            self.log_frame.pack_forget()

    def _open_dashboard(self) -> None:
        if self._dashboard_url:
            webbrowser.open(self._dashboard_url)

    def _share_recipe(self) -> None:
        dest = filedialog.asksaveasfilename(
            title="Export Secret-Free SmallerLM Recipe",
            defaultextension=".smallerlm.json",
            initialfile=f"{self.state.project.name.lower().replace(' ', '_')}.smallerlm.json",
            filetypes=[("SmallerLM Recipe", "*.smallerlm.json"), ("JSON", "*.json")],
        )
        if dest:
            export_recipe(self.state.project, dest)
            messagebox.showinfo("Recipe Exported", f"Saved secret-free recipe to:\n{dest}")

    def start_pipeline(self) -> None:
        for w in self.stages_box.winfo_children():
            w.destroy()
        self._stage_widgets.clear()
        self.log_text.delete("1.0", "end")
        self._start_ts = time.monotonic()

        entry = self.state.get_model_entry(self.state.project.base_model_id)
        plan = build_pipeline_plan(self.state.project, self.state.hardware, entry)

        for idx, ps in enumerate(plan.stages):
            card = CardFrame(self.stages_box)
            card.pack(fill="x", pady=4)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=f"Stage {idx + 1}: {ps.bundle.stage_name}", bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
            st_lbl = make_badge(hdr, "pending", tone="neutral")
            st_lbl.pack(side="right")
            sub = tk.Label(card, text=f"{ps.adapter.display_name}  •  {ps.provider.display_name}", bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9))
            sub.pack(anchor="w", pady=(2, 6))
            pbar = ttk.Progressbar(card, style="Orange.Horizontal.TProgressbar", mode="indeterminate")
            pbar.pack(fill="x")
            self._stage_widgets[idx] = {"card": card, "badge": st_lbl, "pbar": pbar, "sub": sub}

        def on_stage_update(idx: int, res: StageResult) -> None:
            self.after(0, lambda: self._apply_stage_result(idx, res))

        def on_complete(results: List[StageResult]) -> None:
            self.after(0, lambda: self._apply_complete(results))

        self.status_lbl.configure(text="Running...", fg=PALETTE["accent"])
        self.stop_btn.configure(state="normal")
        for b in self._post_build_btns:
            b.configure(state="disabled")
        self.runner.start(plan, on_stage_update=on_stage_update, on_complete=on_complete)
        self._poll_logs()

    def _poll_logs(self) -> None:
        while True:
            try:
                line = self.runner.log_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert("end", line + "\n")
            self.log_text.see("end")
        if self.state.is_running:
            elapsed = round(time.monotonic() - self._start_ts, 1)
            self.status_lbl.configure(text=f"Running • {elapsed}s")
            self.after(120, self._poll_logs)

    def _apply_stage_result(self, idx: int, res: StageResult) -> None:
        w = self._stage_widgets.get(idx)
        if not w:
            return
        badge: tk.Label = w["badge"]  # type: ignore[assignment]
        pbar: ttk.Progressbar = w["pbar"]  # type: ignore[assignment]
        if res.status == "running":
            badge.configure(text="running", bg=PALETTE["accent_soft"], fg=PALETTE["accent"])
            pbar.start(12)
        else:
            pbar.stop()
            pbar.configure(mode="determinate", value=100 if res.status == "completed" else 0)
            tone_map = {
                "completed": (PALETTE["success_soft"], PALETTE["success"]),
                "failed": (PALETTE["danger_soft"], PALETTE["danger"]),
                "cancelled": (PALETTE["warning_soft"], PALETTE["warning"]),
            }
            bg, fg = tone_map.get(res.status, (PALETTE["bg_card"], PALETTE["text_muted"]))
            badge.configure(text=f"{res.status} ({res.elapsed_seconds:.1f}s)", bg=bg, fg=fg)
            if res.dashboard_url:
                self._dashboard_url = res.dashboard_url
                self.dash_btn.configure(state="normal")
            if res.status == "failed" and res.error_message:
                self.log_text.insert("end", f"\n[Friendly Error] {translate_error(res.error_message)}\n")
                if match_error_action(res.error_message) is not None:
                    show_actionable_error(self, self.state, "Stage Failed — Quick Fix Available", res.error_message)

    def _apply_complete(self, results: List[StageResult]) -> None:
        self.stop_btn.configure(state="disabled")
        all_ok = bool(results) and all(r.status == "completed" for r in results)
        elapsed = round(time.monotonic() - self._start_ts, 1)
        total_cost = sum(r.estimated_cost_usd for r in results)
        if all_ok:
            self.status_lbl.configure(text=f"Completed in {elapsed}s • Est. ${total_cost:.2f}", fg=PALETTE["success"])
            for b in self._post_build_btns:
                b.configure(state="normal")
            self.state.save_project()
        else:
            self.status_lbl.configure(text=f"Finished with issues ({elapsed}s)", fg=PALETTE["danger"])

    def refresh(self) -> None:
        pass
