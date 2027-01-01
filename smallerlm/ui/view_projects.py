"""Projects View: List all projects, disk sizes, expandable details, quick actions, and deletion."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Set

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.inference.server_manager import stop_ollama_models_if_running
from smallerlm.core.state import AppState, format_size_bytes
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class ProjectsView(tk.Frame):
    """Manage saved and built projects, inspect disk usage/details, and launch actions."""

    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self._expanded: Set[str] = set()
        self._build()
        self._unsub = state.bus.subscribe("projects_changed", lambda _p: self.winfo_exists() and self.refresh())
        self.bind("<Destroy>", self._on_destroy)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            self.cleanup()

    def cleanup(self) -> None:
        if getattr(self, "_unsub", None) is not None:
            try:
                self._unsub()
            except Exception:
                pass
            self._unsub = None

    def _build(self) -> None:
        hdr = tk.Frame(self, bg=PALETTE["bg_canvas"], padx=24, pady=16)
        hdr.pack(fill="x")

        left = tk.Frame(hdr, bg=PALETTE["bg_canvas"])
        left.pack(side="left", fill="x", expand=True)
        tk.Label(
            left,
            text="Projects",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            text="Inspect saved projects and built model outputs, view disk usage, open in Playground, or clean up old builds.",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(hdr, bg=PALETTE["bg_canvas"])
        right.pack(side="right")
        self.summary_badge = make_badge(right, "0 projects", tone="neutral")
        self.summary_badge.pack(side="left", padx=(0, 8))
        ttk.Button(right, text="Open .smallerlm.json...", style="Secondary.TButton", command=self._open_project_file).pack(side="left", padx=(0, 6))
        ttk.Button(right, text="Refresh", style="Secondary.TButton", command=self.refresh).pack(side="left")

        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        self.list_frame = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"])
        self.list_frame.pack(fill="both", expand=True)
        self.refresh()

    @staticmethod
    def _project_key(item: Dict[str, Any]) -> str:
        return str(item.get("output_dir") or item.get("project_file") or item.get("name", ""))

    def _load_into_state(self, item: Dict[str, Any]) -> None:
        pf = item.get("project_file", "")
        if pf and Path(pf).exists():
            self.state.load_project(pf)
            return
        proj = ProjectConfig(
            name=item.get("name", "Untitled"),
            base_model_id=item.get("base_model_id") or "Qwen/Qwen3-4B",
            output_dir=item.get("output_dir", ""),
            goal_id=item.get("goal_id") or "teach_data",
            dataset_path=item.get("dataset_path", ""),
            quality_preset=item.get("quality_preset") or "balanced",
            target_runtime=item.get("target_runtime") or "GGUF / Ollama",
        )
        self.state.set_project(proj)

    def _open_project_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open SmallerLanguageModel Project",
            filetypes=[("SmallerLM Project", "*.smallerlm.json"), ("JSON", "*.json")],
        )
        if not path:
            return
        try:
            self.state.load_project(path)
            self.refresh()
        except Exception as exc:
            messagebox.showerror("Load Failed", str(exc))

    def _toggle_details(self, key: str) -> None:
        if key in self._expanded:
            self._expanded.remove(key)
        else:
            self._expanded.add(key)
        self.refresh()

    def _resume_wizard(self, item: Dict[str, Any]) -> None:
        self._load_into_state(item)
        self.state.set_active_view("wizard")
        self.state.set_wizard_step(3)

    def _open_playground(self, item: Dict[str, Any]) -> None:
        self._load_into_state(item)
        self.state.set_active_view("playground")

    def _open_export(self, item: Dict[str, Any]) -> None:
        self._load_into_state(item)
        self.state.set_active_view("models_hf")

    def _open_folder(self, folder: str) -> None:
        p = Path(folder)
        if not p.exists():
            messagebox.showinfo("Folder Missing", f"Folder does not exist:\n{folder}")
            return
        if platform.system() == "Windows":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])

    def _delete_item(self, item: Dict[str, Any]) -> None:
        name = item.get("name", "Untitled")
        size_human = item.get("size_human", "0 B")
        out_dir = item.get("output_dir", "")
        pf = item.get("project_file", "")
        if out_dir and Path(out_dir).exists():
            ans = messagebox.askyesnocancel(
                "Delete Project",
                f"Delete '{name}'?\n\n"
                f"Any running model (including Ollama) will be stopped first.\n\n"
                f"• Yes: Stop model, remove from list, AND delete {size_human} of output files on disk.\n"
                f"• No: Remove from recent list only (keep files on disk).\n"
                f"• Cancel: Keep everything.",
            )
            if ans is None:
                return
            delete_files = bool(ans)
        else:
            if not messagebox.askyesno("Remove Project", f"Remove '{name}' from your projects list?"):
                return
            delete_files = False
        self.state.bus.publish("stop_serving_requested", None)
        if not self.state.mock_mode:
            stop_ollama_models_if_running()
        try:
            self.state.delete_project(project_file=pf, output_dir=out_dir, delete_files=delete_files)
        except ValueError as exc:
            messagebox.showerror("Cannot Delete", str(exc))
        self.refresh()

    def refresh(self) -> None:
        if not self.winfo_exists():
            return
        for w in self.list_frame.winfo_children():
            w.destroy()

        projects = self.state.list_all_projects()
        total_bytes = sum(int(p.get("size_bytes", 0)) for p in projects)
        self.summary_badge.configure(
            text=f"{len(projects)} project{'s' if len(projects) != 1 else ''} • {format_size_bytes(total_bytes)} on disk"
        )

        if not projects:
            empty = CardFrame(self.list_frame, padx=16, pady=16)
            empty.pack(fill="x", pady=6)
            tk.Label(
                empty,
                text="No projects found yet.",
                bg=empty["bg"],
                fg=PALETTE["text_primary"],
                font=("Segoe UI", 10, "bold"),
            ).pack(anchor="w")
            tk.Label(
                empty,
                text="Start a build in New Project (or run the Jacob Beasley Career Quick Demo) and your saved projects will appear here.",
                bg=empty["bg"],
                fg=PALETTE["text_muted"],
                font=("Segoe UI", 9),
            ).pack(anchor="w", pady=(4, 0))
            return

        for item in projects:
            key = self._project_key(item)
            is_open = key in self._expanded
            card = CardFrame(self.list_frame, padx=14, pady=12)
            card.pack(fill="x", pady=5)

            top = tk.Frame(card, bg=card["bg"])
            top.pack(fill="x")

            info = tk.Frame(top, bg=card["bg"])
            info.pack(side="left", fill="x", expand=True)

            title_row = tk.Frame(info, bg=card["bg"])
            title_row.pack(anchor="w")
            tk.Label(
                title_row,
                text=item.get("name", "Untitled"),
                bg=card["bg"],
                fg=PALETTE["text_primary"],
                font=("Segoe UI", 11, "bold"),
            ).pack(side="left", padx=(0, 8))

            ggufs = item.get("gguf_files") or []
            if ggufs:
                make_badge(title_row, "GGUF Ready", tone="success").pack(side="left", padx=(0, 6))
            elif item.get("has_weights"):
                make_badge(title_row, "Trained", tone="accent").pack(side="left", padx=(0, 6))
            else:
                make_badge(title_row, "Draft", tone="neutral").pack(side="left", padx=(0, 6))

            make_badge(title_row, str(item.get("size_human", "0 B")), tone="neutral").pack(side="left")

            meta_parts = []
            if item.get("base_model_id"):
                meta_parts.append(f"Base: {item['base_model_id']}")
            if item.get("goal_id"):
                meta_parts.append(f"Goal: {item['goal_id']}")
            if item.get("quality_preset"):
                meta_parts.append(f"Preset: {item['quality_preset']}")
            if meta_parts:
                tk.Label(
                    info,
                    text="  •  ".join(meta_parts),
                    bg=card["bg"],
                    fg=PALETTE["text_muted"],
                    font=("Segoe UI", 9),
                ).pack(anchor="w", pady=(3, 0))

            actions = tk.Frame(top, bg=card["bg"])
            actions.pack(side="right")
            ttk.Button(
                actions,
                text="Details ▴" if is_open else "Details ▾",
                style="Secondary.TButton",
                command=lambda k=key: self._toggle_details(k),
            ).pack(side="left", padx=(0, 4))
            ttk.Button(
                actions,
                text="Resume",
                style="Secondary.TButton",
                command=lambda it=item: self._resume_wizard(it),
            ).pack(side="left", padx=(0, 4))
            ttk.Button(
                actions,
                text="Playground",
                style="Accent.TButton",
                command=lambda it=item: self._open_playground(it),
            ).pack(side="left", padx=(0, 4))
            ttk.Button(
                actions,
                text="Export / HF",
                style="Secondary.TButton",
                command=lambda it=item: self._open_export(it),
            ).pack(side="left", padx=(0, 4))
            ttk.Button(
                actions,
                text="Delete",
                style="Danger.TButton",
                command=lambda it=item: self._delete_item(it),
            ).pack(side="left")

            if is_open:
                det = tk.Frame(card, bg=PALETTE["bg_canvas"], padx=10, pady=8)
                det.pack(fill="x", pady=(10, 0))
                rows = [
                    ("Project File:", item.get("project_file") or "(none)"),
                    ("Output Folder:", item.get("output_dir") or "(none)"),
                    ("Dataset:", item.get("dataset_path") or "(none)"),
                    ("GGUF Files:", ", ".join(ggufs) if ggufs else "None exported yet"),
                ]
                ev = item.get("eval_report")
                if isinstance(ev, dict) and ev:
                    rows.append((
                        "Eval Scorecard:",
                        f"Student {ev.get('student_tok_s', '?')} tok/s • Retention {ev.get('quality_retention_pct', '?')}%",
                    ))
                for label, val in rows:
                    r = tk.Frame(det, bg=det["bg"])
                    r.pack(fill="x", pady=1)
                    tk.Label(r, text=label, width=14, anchor="w", bg=det["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 8, "bold")).pack(side="left")
                    tk.Label(r, text=str(val), anchor="w", bg=det["bg"], fg=PALETTE["text_primary"], font=("Consolas", 8)).pack(side="left", fill="x", expand=True)
                if item.get("output_dir") and Path(str(item["output_dir"])).exists():
                    ttk.Button(
                        det,
                        text="Open Output Folder",
                        style="Secondary.TButton",
                        command=lambda d=str(item["output_dir"]): self._open_folder(d),
                    ).pack(anchor="w", pady=(6, 0))
