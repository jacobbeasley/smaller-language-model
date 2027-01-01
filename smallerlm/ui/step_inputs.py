"""Wizard Step 2: Base Model (Qwen3-4B default), Custom Data & Output Folder."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import Dict

from smallerlm.core.data_prep import ensure_sample_dataset
from smallerlm.core.drivers import OPERATION_FACTORY
from smallerlm.core.router import check_model_compatibility
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, InfoHint, ScrollableFrame, attach_tooltip, make_badge


class StepInputsView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.name_var = tk.StringVar(value=state.project.name)
        self.model_var = tk.StringVar(value=state.project.base_model_id or "Qwen/Qwen3-4B")
        self.dataset_var = tk.StringVar(value=state.project.dataset_path)
        self.output_var = tk.StringVar(value=state.project.output_dir)
        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=24, pady=18)
        root.pack(fill="both", expand=True)

        tk.Label(
            root,
            text="Choose Your Starting Model & Data",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            root,
            text="Qwen/Qwen3-4B is pre-selected as the recommended starter: ungated, Apache 2.0, native MCP tool calling, and compatible with all 9 toolkits.",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=(4, 14))

        # Project Name
        name_card = CardFrame(root)
        name_card.pack(fill="x", pady=6)
        tk.Label(name_card, text="Project Name", bg=name_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        name_entry = ttk.Entry(name_card, textvariable=self.name_var)
        name_entry.pack(fill="x", pady=(6, 0))
        name_entry.bind("<FocusOut>", lambda _e: self.state.update_project(name=self.name_var.get().strip() or "My Custom SmallerLM"))

        # Base Model Picker
        model_card = CardFrame(root)
        model_card.pack(fill="x", pady=6)
        hdr = tk.Frame(model_card, bg=model_card["bg"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Base Model (Hugging Face ID or Local Folder)", bg=model_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
        InfoHint(hdr, "The pre-trained model you will customize. Qwen/Qwen3-4B is recommended: free, ungated, and fast.").pack(side="left", padx=(4, 0))
        self.compat_badge_holder = tk.Frame(hdr, bg=model_card["bg"])
        self.compat_badge_holder.pack(side="right")

        starter_ids = [m.id for m in self.state.models]
        combo_row = tk.Frame(model_card, bg=model_card["bg"])
        combo_row.pack(fill="x", pady=(8, 6))
        self.model_combo = ttk.Combobox(combo_row, textvariable=self.model_var, values=starter_ids)
        self.model_combo.pack(side="left", fill="x", expand=True)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_model_changed())
        self.model_combo.bind("<FocusOut>", lambda _e: self._on_model_changed())
        ttk.Button(combo_row, text="Browse Folder...", style="Secondary.TButton", command=self._browse_model_folder).pack(side="left", padx=(8, 0))

        # Quick-Pick Starter Pills
        pills = tk.Frame(model_card, bg=model_card["bg"])
        pills.pack(fill="x", pady=(2, 4))
        tk.Label(pills, text="Quick-Pick:", bg=model_card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 8)).pack(side="left", padx=(0, 6))
        self._quick_pick_btns: Dict[str, ttk.Button] = {}
        for m in self.state.models:
            short = m.id.split("/")[-1]
            btn = ttk.Button(
                pills,
                text=short,
                style="Secondary.TButton",
                command=lambda mid=m.id: self._set_model(mid),
            )
            btn.pack(side="left", padx=2)
            self._quick_pick_btns[m.id] = btn

        self.model_info_lbl = tk.Label(
            model_card,
            text="",
            bg=model_card["bg"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 9),
            wraplength=720,
            justify="left",
        )
        self.model_info_lbl.pack(anchor="w", pady=(4, 0))

        # Dataset Picker
        data_card = CardFrame(root)
        data_card.pack(fill="x", pady=6)
        dhdr = tk.Frame(data_card, bg=data_card["bg"])
        dhdr.pack(fill="x")
        tk.Label(dhdr, text="Training Dataset (.jsonl, .csv, .txt, or HF Dataset ID)", bg=data_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
        InfoHint(dhdr, "Examples that teach your model how to respond. Supports .jsonl (ChatML), .csv, .txt, or a Hugging Face dataset ID.").pack(side="left", padx=(4, 0))
        build_ds_btn = ttk.Button(
            dhdr,
            text="Build a Dataset with AI →",
            style="Accent.TButton",
            command=lambda: self.state.set_active_view("dataset_studio"),
        )
        build_ds_btn.pack(side="right")
        attach_tooltip(build_ds_btn, "Open Dataset Studio to turn a prompt or local documents into a clean training dataset.")
        sample_btn = ttk.Button(
            dhdr,
            text="Use Sample Dataset",
            style="Secondary.TButton",
            command=self._use_sample_dataset,
        )
        sample_btn.pack(side="right", padx=(0, 8))
        attach_tooltip(sample_btn, "Creates a built-in 56-row Jacob Beasley career sample dataset so you can test the pipeline right away.")

        drow = tk.Frame(data_card, bg=data_card["bg"])
        drow.pack(fill="x", pady=(8, 0))
        d_entry = ttk.Entry(drow, textvariable=self.dataset_var)
        d_entry.pack(side="left", fill="x", expand=True)
        d_entry.bind("<FocusOut>", lambda _e: self.state.update_project(dataset_path=self.dataset_var.get().strip()))
        ttk.Button(drow, text="Browse File...", style="Secondary.TButton", command=self._browse_dataset).pack(side="left", padx=(8, 0))
        tk.Label(
            data_card,
            text="Paste a local file path, a Hugging Face dataset ID (e.g. tatsu-lab/alpaca), or generate one in Dataset Studio.",
            bg=data_card["bg"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(5, 0))

        # Output Folder
        out_card = CardFrame(root)
        out_card.pack(fill="x", pady=6)
        tk.Label(out_card, text="Output Folder", bg=out_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        orow = tk.Frame(out_card, bg=out_card["bg"])
        orow.pack(fill="x", pady=(6, 0))
        o_entry = ttk.Entry(orow, textvariable=self.output_var)
        o_entry.pack(side="left", fill="x", expand=True)
        o_entry.bind("<FocusOut>", lambda _e: self.state.update_project(output_dir=self.output_var.get().strip()))
        ttk.Button(orow, text="Choose Folder...", style="Secondary.TButton", command=self._browse_output).pack(side="left", padx=(8, 0))

        self.refresh()

    def _use_sample_dataset(self) -> None:
        sample_path = ensure_sample_dataset()
        self.dataset_var.set(sample_path)
        self.state.update_project(dataset_path=sample_path)

    def _set_model(self, model_id: str) -> None:
        self.model_var.set(model_id)
        self._on_model_changed()

    def _on_model_changed(self) -> None:
        mid = self.model_var.get().strip() or "Qwen/Qwen3-4B"
        self.state.update_project(base_model_id=mid)
        self._update_model_badges()

    def _update_model_badges(self) -> None:
        for w in self.compat_badge_holder.winfo_children():
            w.destroy()
        mid = self.model_var.get().strip()
        for q_id, q_btn in getattr(self, "_quick_pick_btns", {}).items():
            q_btn.configure(style="Accent.TButton" if q_id == mid else "Secondary.TButton")
        entry = self.state.get_model_entry(mid)
        if entry:
            make_badge(self.compat_badge_holder, f"{entry.license} | {'Gated' if entry.gated else 'Ungated'}", tone="success").pack(side="left", padx=3)
            make_badge(self.compat_badge_holder, entry.arch_type, tone="accent" if entry.arch_type == "dense_transformer" else "warning").pack(side="left", padx=3)
            self.model_info_lbl.configure(text=entry.description)
        else:
            make_badge(self.compat_badge_holder, "Custom / Local", tone="neutral").pack(side="left", padx=3)
            self.model_info_lbl.configure(text="Custom Hugging Face repo ID or local checkpoint directory.")

        # Check engine compatibility for current goal
        engines = [m.id for m in OPERATION_FACTORY.by_goal(self.state.project.goal_id)]
        checks = check_model_compatibility(entry, engines)
        warns = [c["message"] for c in checks if not c["compatible"]]
        if warns:
            make_badge(self.compat_badge_holder, "Architecture Warning", tone="warning").pack(side="left", padx=3)
            self.model_info_lbl.configure(text=warns[0], fg=PALETTE["warning"])
        else:
            self.model_info_lbl.configure(fg=PALETTE["text_muted"])

    def _browse_model_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select Local Model Folder")
        if folder:
            self._set_model(folder)

    def _browse_dataset(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Training Dataset",
            filetypes=[("Datasets", "*.jsonl *.csv *.txt *.md"), ("All Files", "*.*")],
        )
        if path:
            self.dataset_var.set(path)
            self.state.update_project(dataset_path=path)

    def _browse_output(self) -> None:
        folder = filedialog.askdirectory(title="Select Output Folder")
        if folder:
            self.output_var.set(folder)
            self.state.update_project(output_dir=folder)

    def commit(self) -> None:
        """Flush any in-progress text entry edits into AppState before step navigation."""
        self.state.update_project(
            name=self.name_var.get().strip() or self.state.project.name,
            base_model_id=self.model_var.get().strip() or self.state.project.base_model_id,
            dataset_path=self.dataset_var.get().strip(),
            output_dir=self.output_var.get().strip(),
        )

    def refresh(self) -> None:
        self.name_var.set(self.state.project.name)
        self.model_var.set(self.state.project.base_model_id or "Qwen/Qwen3-4B")
        self.dataset_var.set(self.state.project.dataset_path)
        self.output_var.set(self.state.project.output_dir)
        self._update_model_badges()
