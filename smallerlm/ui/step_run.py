"""Wizard Step 4: Live Run Stage Cards, Logs, Stop & Post-Build Actions."""

from __future__ import annotations

import queue
import re
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple
import webbrowser

from smallerlm.config.schema import StageResult
from smallerlm.core.recipes_io import export_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
from smallerlm.ui.dialogs import match_error_action, show_actionable_error, translate_error
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


_PROGRESS_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Loading weights:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)"), "Loading weights"),
    (re.compile(r"Fetching\s+\d+\s+files?:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)"), "Downloading files"),
    (re.compile(r"^\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)"), "Step"),
    (re.compile(r"\bStep\s+(\d+)\s*(?:/|of)\s*(\d+)\b", re.IGNORECASE), "Step"),
)


def _parse_progress_line(line: str) -> Optional[Tuple[str, int, int]]:
    """Extract (phase_label, current, total) from tqdm/Trainer/stage log lines."""
    for pattern, label in _PROGRESS_PATTERNS:
        m = pattern.search(line)
        if m:
            cur, total = int(m.group(1)), int(m.group(2))
            if total > 0 and 0 <= cur <= total:
                return (label, cur, total)
    return None


def _fmt_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable duration (e.g. '1m 24s')."""
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem_s:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m:02d}m"


def _compute_eta_seconds(elapsed_s: float, cur: int, total: int) -> Optional[float]:
    """Estimate remaining seconds from current progress ratio."""
    if cur <= 0 or total <= 0 or cur >= total or elapsed_s <= 0.5:
        return None
    rate = elapsed_s / cur
    return max(0.0, rate * (total - cur))


class StepRunView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState, runner: PipelineRunner) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.runner = runner
        self._stage_widgets: Dict[int, Dict[str, tk.Widget]] = {}
        self._logs_open = True
        self._start_ts = 0.0
        self._stage_start_ts = 0.0
        self._total_est_seconds = 0.0
        self._stage_est_minutes: Dict[int, int] = {}
        self._stage_eta_text = ""
        self._total_stages = 0
        self._active_stage_idx: Optional[int] = None
        self._stage_progress_text = ""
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
        self.demo_prompts_lbl = tk.Label(
            self.post_card,
            text="Jacob Beasley Career Demo — Try these in Playground (A/B Compare Base vs. Fine-tuned):\n"
            "• 'Who is Jacob Beasley?'   • 'What company did Jacob Beasley co-found and exit?'   • 'What open-source project does Jacob Beasley maintain?'",
            bg=PALETTE["accent_soft"],
            fg=PALETTE["accent"],
            font=("Segoe UI", 9),
            justify="left",
            wraplength=760,
            padx=10,
            pady=6,
        )
        btns = tk.Frame(self.post_card, bg=self.post_card["bg"])
        self._btns_frame = btns
        btns.pack(fill="x")
        self._post_build_btns: List[ttk.Button] = []
        for label, style_name, cmd in (
            ("Run Eval Scorecard", "Accent.TButton", self._open_eval_tab),
            ("Test in Playground", "Secondary.TButton", lambda: self.state.set_active_view("playground")),
            ("Export GGUF / Ollama", "Secondary.TButton", lambda: self.state.set_active_view("models_hf")),
            ("Publish to HF", "Secondary.TButton", lambda: self.state.set_active_view("models_hf")),
        ):
            b = ttk.Button(btns, text=label, style=style_name, command=cmd)
            b.pack(side="left", padx=(0, 6))
            b.configure(state="disabled")
            self._post_build_btns.append(b)
        ttk.Button(btns, text="Share Recipe (.smallerlm.json)", style="Secondary.TButton", command=self._share_recipe).pack(side="left")

    def _open_eval_tab(self) -> None:
        self.state.set_active_view("playground")
        self.state.bus.publish("open_playground_tab", "eval")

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
        if self.state.is_running:
            return
        for w in self.stages_box.winfo_children():
            w.destroy()
        self._stage_widgets.clear()
        self.log_text.delete("1.0", "end")
        self._start_ts = time.monotonic()

        entry = self.state.get_model_entry(self.state.project.base_model_id)
        plan = build_pipeline_plan(self.state.project, self.state.hardware, entry)
        self._total_stages = len(plan.stages)
        self._total_est_seconds = max(0, plan.total_estimated_minutes) * 60.0
        self._stage_est_minutes = {idx: ps.bundle.estimated_minutes for idx, ps in enumerate(plan.stages)}
        self._stage_start_ts = self._start_ts
        self._active_stage_idx = None
        self._stage_progress_text = ""
        self._stage_eta_text = ""

        for idx, ps in enumerate(plan.stages):
            card = CardFrame(self.stages_box)
            card.pack(fill="x", pady=4)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=f"Stage {idx + 1} of {self._total_stages}: {ps.bundle.stage_name}", bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
            st_lbl = make_badge(hdr, "pending", tone="neutral")
            st_lbl.pack(side="right")
            sub_row = tk.Frame(card, bg=card["bg"])
            sub_row.pack(fill="x", pady=(2, 6))
            sub = tk.Label(sub_row, text=f"{ps.adapter.display_name}  •  {ps.provider.display_name}", bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9))
            sub.pack(side="left")
            prog_lbl = tk.Label(sub_row, text=f"Est. ~{ps.bundle.estimated_minutes}m", bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9, "bold"))
            prog_lbl.pack(side="right")
            pbar = ttk.Progressbar(card, style="Orange.Horizontal.TProgressbar", mode="indeterminate")
            pbar.pack(fill="x")
            self._stage_widgets[idx] = {"card": card, "badge": st_lbl, "pbar": pbar, "sub": sub, "progress": prog_lbl}

        def on_stage_update(idx: int, res: StageResult) -> None:
            try:
                if self.winfo_exists():
                    self.after(0, lambda i=idx, r=res: self.winfo_exists() and self._apply_stage_result(i, r))
            except (tk.TclError, RuntimeError):
                pass

        def on_complete(results: List[StageResult]) -> None:
            try:
                if self.winfo_exists():
                    self.after(0, lambda r=results: self.winfo_exists() and self._apply_complete(r))
            except (tk.TclError, RuntimeError):
                pass

        self.status_lbl.configure(text="Running...", fg=PALETTE["accent"])
        self.stop_btn.configure(state="normal")
        for b in self._post_build_btns:
            b.configure(state="disabled")
        self.runner.start(plan, on_stage_update=on_stage_update, on_complete=on_complete)
        self._poll_logs()

    def _poll_logs(self) -> None:
        if not self.winfo_exists():
            return
        while True:
            try:
                line = self.runner.log_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert("end", line + "\n")
            self.log_text.see("end")
            parsed = _parse_progress_line(line)
            if parsed and self._active_stage_idx is not None:
                label, cur, total = parsed
                pct = int(round((cur / total) * 100))
                txt = f"{label} {cur} of {total} ({pct}%)"
                self._stage_progress_text = txt
                stage_elapsed = time.monotonic() - self._stage_start_ts
                eta_s = _compute_eta_seconds(stage_elapsed, cur, total)
                self._stage_eta_text = f" • ETA ~{_fmt_duration(eta_s)}" if eta_s is not None else ""
                w = self._stage_widgets.get(self._active_stage_idx)
                if w:
                    pbar: ttk.Progressbar = w["pbar"]  # type: ignore[assignment]
                    prog_lbl: tk.Label = w["progress"]  # type: ignore[assignment]
                    pbar.stop()
                    pbar.configure(mode="determinate", maximum=total, value=cur)
                    prog_lbl.configure(text=txt, fg=PALETTE["accent"])
        if self.state.is_running:
            elapsed = time.monotonic() - self._start_ts
            stage_prefix = (
                f"Stage {self._active_stage_idx + 1} of {self._total_stages}"
                if self._active_stage_idx is not None and self._total_stages > 0
                else "Running"
            )
            detail = f" • {self._stage_progress_text}" if self._stage_progress_text else ""
            est_part = f" / Est. ~{_fmt_duration(self._total_est_seconds)}" if self._total_est_seconds > 0 else ""
            self.status_lbl.configure(
                text=f"{stage_prefix}{detail} • Elapsed: {_fmt_duration(elapsed)}{est_part}{self._stage_eta_text}",
                fg=PALETTE["accent"],
            )
            self.after(120, self._poll_logs)

    def _apply_stage_result(self, idx: int, res: StageResult) -> None:
        if not self.winfo_exists():
            return
        w = self._stage_widgets.get(idx)
        if not w:
            return
        badge: tk.Label = w["badge"]  # type: ignore[assignment]
        pbar: ttk.Progressbar = w["pbar"]  # type: ignore[assignment]
        prog_lbl: tk.Label = w["progress"]  # type: ignore[assignment]
        est_min = self._stage_est_minutes.get(idx, 0)
        if res.status == "running":
            self._active_stage_idx = idx
            self._stage_start_ts = time.monotonic()
            self._stage_progress_text = ""
            self._stage_eta_text = ""
            badge.configure(text="running", bg=PALETTE["accent_soft"], fg=PALETTE["accent"])
            prog_lbl.configure(text=f"Starting... (Est. ~{est_min}m)" if est_min > 0 else "Starting...", fg=PALETTE["accent"])
            pbar.configure(mode="indeterminate")
            pbar.start(12)
        else:
            pbar.stop()
            pbar.configure(mode="determinate", maximum=100, value=100 if res.status == "completed" else 0)
            if res.status == "completed":
                est_note = f" vs ~{est_min}m est" if est_min > 0 else ""
                prog_lbl.configure(text=f"Done (100% • {_fmt_duration(res.elapsed_seconds)}{est_note})", fg=PALETTE["success"])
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
        if not self.winfo_exists():
            return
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
        is_demo = "Jacob Beasley" in self.state.project.name or "sample_jacob_beasley.jsonl" in self.state.project.dataset_path
        if is_demo:
            self.demo_prompts_lbl.pack(fill="x", pady=(0, 8), before=self._btns_frame)
        else:
            self.demo_prompts_lbl.pack_forget()
