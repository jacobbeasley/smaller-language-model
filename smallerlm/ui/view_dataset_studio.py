"""Dataset Studio View: Create Dataset (4 recipes, PII scrubber, Fit Check, LiteLLM) & Review/Export."""

from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List

from smallerlm.config.schema import DatasetRecipeConfig
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.formatter import split_and_export
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.dataset_studio.pii_scrubber import scrub_pii
from smallerlm.core.dataset_studio.recipes import RECIPE_METADATA
from smallerlm.core.state import AppState, get_app_home
from smallerlm.ui.theme import PALETTE, CardFrame, InfoHint, ScrollableFrame, attach_tooltip, make_badge


class DatasetStudioView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self._rows: List[Dict[str, Any]] = []
        self._source_files: List[str] = []
        self._cancel_flag = False

        self.recipe_var = tk.StringVar(value="domain_series")
        self.domain_var = tk.StringVar(value="Customer support specialist for a technical SaaS product")
        self.target_rows_var = tk.IntVar(value=30)
        self.gen_model_var = tk.StringVar(value="openai/gpt-4o-mini")
        self.judge_model_var = tk.StringVar(value="openai/gpt-4o-mini")
        self.budget_var = tk.DoubleVar(value=5.0)
        self.scrub_pii_var = tk.BooleanVar(value=True)
        self.format_var = tk.StringVar(value="chatml")
        self.min_score_var = tk.DoubleVar(value=3.5)

        self._build()

    def _build(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=12)

        self.tab_create = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        self.tab_review = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        nb.add(self.tab_create, text="1. Create Dataset")
        nb.add(self.tab_review, text="2. Review & Export (90/10 Split)")
        self.nb = nb

        self._build_create_tab()
        self._build_review_tab()

    def _build_create_tab(self) -> None:
        scroll = ScrollableFrame(self.tab_create)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=16, pady=10)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Synthetic Dataset Studio (LiteLLM)", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(root, text="Turn a domain prompt or local documents into a scrubbed, audited 90/10 train/validation dataset.", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(anchor="w", pady=(2, 8))

        # Recipe Selector
        rec_card = CardFrame(root, padx=14, pady=9)
        rec_card.pack(fill="x", pady=4)
        tk.Label(rec_card, text="Choose Dataset Recipe", bg=rec_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        rgrid = tk.Frame(rec_card, bg=rec_card["bg"])
        rgrid.pack(fill="x", pady=(4, 0))
        for rid, meta in RECIPE_METADATA.items():
            tk.Radiobutton(
                rgrid,
                text=meta["title"],
                variable=self.recipe_var,
                value=rid,
                bg=rec_card["bg"],
                fg=PALETTE["text_primary"],
                selectcolor=PALETTE["select_bg"],
                command=self._on_recipe_changed,
            ).pack(anchor="w", pady=1)

        # RAG vs Fine-Tune Fit Check Banner
        self.fit_banner = tk.Label(
            root,
            text="💡 Fit Check: Fine-tune for style, format, or reasoning. Attach an MCP tool (e.g. Web Search) for live or rapidly changing facts.",
            bg=PALETTE["accent_soft"],
            fg=PALETTE["accent"],
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=8,
            anchor="w",
            wraplength=760,
            justify="left",
        )
        self.fit_banner.pack(fill="x", pady=4)

        # Domain + Documents + PII Scrubber
        in_card = CardFrame(root, padx=14, pady=9)
        in_card.pack(fill="x", pady=4)
        tk.Label(in_card, text="Domain Description / Prompt", bg=in_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Entry(in_card, textvariable=self.domain_var).pack(fill="x", pady=(6, 8))

        doc_row = tk.Frame(in_card, bg=in_card["bg"])
        doc_row.pack(fill="x", pady=(0, 6))
        ttk.Button(doc_row, text="Add Documents (.txt, .md, .csv, .pdf, .docx)", style="Secondary.TButton", command=self._add_docs).pack(side="left")
        self.docs_lbl = tk.Label(doc_row, text="No documents attached", bg=in_card["bg"], fg=PALETTE["text_muted"])
        self.docs_lbl.pack(side="left", padx=(10, 0))

        pii_row = tk.Frame(in_card, bg=in_card["bg"])
        pii_row.pack(fill="x")
        tk.Checkbutton(
            pii_row,
            text="Local PII Scrubber (redact emails, phones, SSNs, credit cards, API keys before sending to LiteLLM)",
            variable=self.scrub_pii_var,
            bg=in_card["bg"],
            fg=PALETTE["text_primary"],
            selectcolor=in_card["bg"],
        ).pack(side="left")
        ttk.Button(pii_row, text="Test Scrubber", style="Secondary.TButton", command=self._test_scrubber).pack(side="right")

        # LiteLLM & Budget Settings
        cfg_card = CardFrame(root, padx=14, pady=9)
        cfg_card.pack(fill="x", pady=4)
        tk.Label(cfg_card, text="Generator, Judge & Safety Budget", bg=cfg_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))

        row1 = tk.Frame(cfg_card, bg=cfg_card["bg"])
        row1.pack(fill="x", pady=3)
        tk.Label(row1, text="Generator Model:", bg=cfg_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Combobox(row1, textvariable=self.gen_model_var, values=["openai/gpt-4o-mini", "anthropic/claude-3-5-sonnet-latest", "gemini/gemini-2.5-flash", "ollama/qwen3:4b"], width=28).pack(side="left", padx=(6, 14))
        tk.Label(row1, text="Target Rows:", bg=cfg_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Spinbox(row1, from_=5, to=5000, textvariable=self.target_rows_var, width=7).pack(side="left", padx=(6, 14))
        tk.Label(row1, text="Hard Budget ($ USD):", bg=cfg_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Spinbox(row1, from_=0.1, to=500.0, increment=0.5, textvariable=self.budget_var, width=7).pack(side="left", padx=(6, 0))

        # Generate Controls
        act = tk.Frame(root, bg=PALETTE["bg_canvas"])
        act.pack(fill="x", pady=(10, 6))
        self.gen_btn = ttk.Button(act, text="Generate Dataset", style="Accent.TButton", command=self._start_generation)
        self.gen_btn.pack(side="left")
        ttk.Button(act, text="Stop", style="Secondary.TButton", command=lambda: setattr(self, "_cancel_flag", True)).pack(side="left", padx=(8, 0))
        self.gen_status_lbl = tk.Label(act, text="Ready", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"])
        self.gen_status_lbl.pack(side="left", padx=(12, 0))

        self.gen_pbar = ttk.Progressbar(root, style="Orange.Horizontal.TProgressbar", mode="determinate")
        self.gen_pbar.pack(fill="x", pady=(4, 16))

    def _build_review_tab(self) -> None:
        root = tk.Frame(self.tab_review, bg=PALETTE["bg_canvas"], padx=16, pady=14)
        root.pack(fill="both", expand=True)

        top = tk.Frame(root, bg=PALETTE["bg_canvas"])
        top.pack(fill="x", pady=(0, 8))
        tk.Label(top, text="Min Judge Score:", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(side="left")
        InfoHint(top, "Each generated example is scored 0–5 by an LLM judge. Raise this to keep only high-quality rows.", bg=PALETTE["bg_canvas"]).pack(side="left")
        ttk.Spinbox(top, from_=0.0, to=5.0, increment=0.5, textvariable=self.min_score_var, width=5, command=self._refresh_table).pack(side="left", padx=(6, 14))
        tk.Label(top, text="Export Format:", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(side="left")
        fmt_cb = ttk.Combobox(top, textvariable=self.format_var, values=["chatml", "sharegpt", "dpo", "nemo"], state="readonly", width=12)
        fmt_cb.pack(side="left", padx=(6, 14))
        attach_tooltip(fmt_cb, "ChatML is the standard format for Qwen3 and most trainers. Use DPO for preference pairs.")
        self.split_lbl = tk.Label(top, text="0 rows", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 9, "bold"))
        self.split_lbl.pack(side="right")

        cols = ("idx", "score", "user", "assistant")
        tree_wrap = tk.Frame(root, bg=PALETTE["bg_canvas"])
        tree_wrap.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", height=14)
        self.tree.heading("idx", text="#")
        self.tree.heading("score", text="Judge")
        self.tree.heading("user", text="Prompt / User")
        self.tree.heading("assistant", text="Response / Chosen")
        self.tree.column("idx", width=45, stretch=False)
        self.tree.column("score", width=65, stretch=False)
        self.tree.column("user", width=340)
        self.tree.column("assistant", width=420)
        tree_sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        tree_sb.pack(side="right", fill="y")
        self.bind("<Destroy>", lambda e: self.cleanup() if e.widget is self else None)

        btm = tk.Frame(root, bg=PALETTE["bg_canvas"])
        btm.pack(fill="x", pady=(10, 0))
        ttk.Button(btm, text="Export 90/10 Train & Val", style="Secondary.TButton", command=self._export_split).pack(side="left")
        use_btn = ttk.Button(btm, text="Use in New Project →", style="Accent.TButton", command=self._use_in_project)
        use_btn.pack(side="right")
        attach_tooltip(use_btn, "Exports the 90/10 split and returns you to Step 2 of the wizard with this dataset pre-selected.")

    def _on_recipe_changed(self) -> None:
        rid = self.recipe_var.get()
        meta = RECIPE_METADATA.get(rid, {})
        if meta.get("default_format"):
            self.format_var.set(meta["default_format"])

    def _add_docs(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select Source Documents",
            filetypes=[("Documents", "*.txt *.md *.csv *.pdf *.docx"), ("All Files", "*.*")],
        )
        if paths:
            self._source_files = list(paths)
            self.docs_lbl.configure(text=f"{len(self._source_files)} file(s) attached")
            self.recipe_var.set("docs_to_qa")

    def _test_scrubber(self) -> None:
        res = scrub_pii(self.domain_var.get())
        messagebox.showinfo(
            "Local PII Scrubber Check",
            f"Redactions found: {res.total_redactions}\nPreview:\n{res.text}",
        )

    def _start_generation(self) -> None:
        self._cancel_flag = False
        cfg = DatasetRecipeConfig(
            recipe_type=self.recipe_var.get(),
            domain_description=self.domain_var.get(),
            source_files=list(self._source_files),
            target_rows=int(self.target_rows_var.get() or 20),
            generator_model=self.gen_model_var.get(),
            judge_model=self.judge_model_var.get(),
            scrub_pii=bool(self.scrub_pii_var.get()),
            hard_budget_usd=float(self.budget_var.get() or 5.0),
            output_format=self.format_var.get(),
        )
        self.state.update_project(dataset_recipe=cfg)
        workdir = get_app_home() / "datasets" / "current_studio"
        # Clean previous draft for fresh studio run
        draft = workdir / "draft.jsonl"
        if draft.exists():
            draft.unlink()

        self.gen_btn.configure(state="disabled")
        self.gen_pbar.configure(value=0, maximum=cfg.target_rows)

        def _worker() -> None:
            def _sched(fn: Any) -> None:
                try:
                    if self.winfo_exists():
                        self.after(0, lambda: self.winfo_exists() and fn())
                except (tk.TclError, RuntimeError):
                    pass

            try:
                res = generate_dataset(
                    cfg=cfg,
                    workdir=workdir,
                    mock=self.state.mock_mode,
                    progress_cb=lambda cur, tot, usd, msg: _sched(lambda c=cur, t=tot, u=usd, m=msg: self._on_progress(c, t, u, m)),
                    cancel_check=lambda: self._cancel_flag,
                )
                _sched(lambda r=res: self._on_done(r))
            except Exception as exc:
                err_msg = str(exc)
                _sched(lambda e=err_msg: self._on_error(e))

        threading.Thread(target=_worker, daemon=True).start()

    def cleanup(self) -> None:
        self._cancel_flag = True

    def _on_progress(self, cur: int, tot: int, usd: float, msg: str) -> None:
        if not self.winfo_exists():
            return
        self.gen_pbar.configure(maximum=max(1, tot), value=cur)
        self.gen_status_lbl.configure(text=f"{cur}/{tot} rows • ${usd:.3f} • {msg}")

    def _on_done(self, res: Dict[str, Any]) -> None:
        if not self.winfo_exists():
            return
        self.gen_btn.configure(state="normal")
        self._rows = res.get("rows", [])
        self._refresh_table()
        self.nb.select(self.tab_review)
        red = res.get("redactions", 0)
        self.gen_status_lbl.configure(text=f"Done: {len(self._rows)} rows (${res.get('spent_usd', 0):.3f}, {red} PII redacted)")

    def _on_error(self, err: str) -> None:
        if not self.winfo_exists():
            return
        self.gen_btn.configure(state="normal")
        messagebox.showerror("Generation Error", err)

    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        filtered, stats = audit_and_filter_rows(self._rows, min_judge_score=float(self.min_score_var.get() or 0.0))
        for idx, r in enumerate(filtered, start=1):
            score = r.get("judge_score", 4.5)
            if "messages" in r:
                msgs = r["messages"]
                u = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            else:
                u = r.get("prompt", "")
                a = r.get("chosen", "")
            self.tree.insert("", "end", values=(idx, f"{score:.1f}", str(u)[:120], str(a)[:140]))
        val_n = max(1, int(round(len(filtered) * 0.1))) if len(filtered) > 1 else 0
        self.split_lbl.configure(text=f"{len(filtered)} kept ({len(filtered) - val_n} train / {val_n} val) • {stats['duplicates']} dupes dropped")

    def _export_split(self) -> Dict[str, Any] | None:
        filtered, _ = audit_and_filter_rows(self._rows, min_judge_score=float(self.min_score_var.get() or 0.0))
        if not filtered:
            messagebox.showwarning("No Rows", "Generate or load dataset rows first.")
            return None
        out_dir = get_app_home() / "datasets" / "exported"
        info = split_and_export(filtered, out_dir, fmt=self.format_var.get())
        self.state.local_datasets.append({"name": self.domain_var.get()[:32] or "Studio Dataset", **info})
        messagebox.showinfo("Exported 90/10 Split", f"Train ({info['train_count']}): {info['train_path']}\nVal ({info['val_count']}): {info['val_path']}")
        return info

    def _use_in_project(self) -> None:
        filtered, _ = audit_and_filter_rows(self._rows, min_judge_score=float(self.min_score_var.get() or 0.0))
        if not filtered:
            messagebox.showwarning("No Rows", "Generate dataset rows first.")
            return
        out_dir = get_app_home() / "datasets" / "exported"
        info = split_and_export(filtered, out_dir, fmt=self.format_var.get())
        self.state.update_project(dataset_path=info["train_path"], val_dataset_path=info["val_path"])
        self.state.set_active_view("wizard")
        self.state.set_wizard_step(2)

    def refresh(self) -> None:
        pass
