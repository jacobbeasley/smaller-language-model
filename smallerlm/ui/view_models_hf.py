"""My Models & Hugging Face View: Local Models/Datasets + Download & Cache Manager."""

from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict

from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.recipes_io import export_recipe
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class ModelsHFView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.hf = HFHubClient()
        self.search_var = tk.StringVar(value="Qwen3")
        self.repo_id_var = tk.StringVar(value="username/my-smallerlm")
        self.private_var = tk.BooleanVar(value=True)
        self._build()

    def _build(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=12)

        self.tab_local = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        self.tab_hf = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        nb.add(self.tab_local, text="Local Models & Datasets")
        nb.add(self.tab_hf, text="Download from Hugging Face")

        self._build_local_tab()
        self._build_hf_tab()

    def _build_local_tab(self) -> None:
        scroll = ScrollableFrame(self.tab_local)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=16, pady=14)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Local Models & Publish to Hugging Face", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(anchor="w")

        pub_card = CardFrame(root)
        pub_card.pack(fill="x", pady=8)
        tk.Label(pub_card, text="Publish Current Project Output to Hugging Face Hub", bg=pub_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        prow = tk.Frame(pub_card, bg=pub_card["bg"])
        prow.pack(fill="x", pady=(6, 4))
        tk.Label(prow, text="Target Repo ID:", bg=pub_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Entry(prow, textvariable=self.repo_id_var, width=32).pack(side="left", padx=(6, 10))
        tk.Checkbutton(prow, text="Private Repo", variable=self.private_var, bg=pub_card["bg"], fg=PALETTE["text_primary"], selectcolor=pub_card["bg"]).pack(side="left", padx=(0, 10))
        ttk.Button(prow, text="Publish Model", style="Accent.TButton", command=lambda: self._publish("model")).pack(side="left", padx=(0, 6))
        ttk.Button(prow, text="Share Recipe", style="Secondary.TButton", command=self._share_recipe).pack(side="left")

        self.local_list_frame = tk.Frame(root, bg=PALETTE["bg_canvas"])
        self.local_list_frame.pack(fill="x", pady=8)
        self.refresh()

    def _build_hf_tab(self) -> None:
        scroll = ScrollableFrame(self.tab_hf)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=16, pady=14)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Starter Models & Hugging Face Search", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(anchor="w")

        # Pinned Starter Models
        for m in self.hf.get_starter_models():
            card = CardFrame(root, padx=12, pady=8)
            card.pack(fill="x", pady=4)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=m.label, bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
            make_badge(hdr, f"{m.license} • {m.params_b}B", tone="accent" if m.tier == "recommended_default" else "neutral").pack(side="left", padx=8)
            ttk.Button(hdr, text="Use in Project", style="Secondary.TButton", command=lambda mid=m.id: self._use_model(mid)).pack(side="right", padx=(6, 0))
            ttk.Button(hdr, text="Download", style="Accent.TButton", command=lambda mid=m.id: self._download(mid)).pack(side="right")
            tk.Label(card, text=m.description, bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9), wraplength=740, justify="left").pack(anchor="w", pady=(3, 0))

        # Live Search + Cache Manager
        srow = tk.Frame(root, bg=PALETTE["bg_canvas"])
        srow.pack(fill="x", pady=(12, 6))
        ttk.Entry(srow, textvariable=self.search_var, width=36).pack(side="left")
        ttk.Button(srow, text="Search HF Hub", style="Accent.TButton", command=self._search).pack(side="left", padx=(8, 8))
        ttk.Button(srow, text="List HF Cache", style="Secondary.TButton", command=self._list_cache).pack(side="left", padx=(0, 6))
        ttk.Button(srow, text="Clean Unused Cache", style="Secondary.TButton", command=self._prune_cache).pack(side="left")

        self.search_results_frame = tk.Frame(root, bg=PALETTE["bg_canvas"])
        self.search_results_frame.pack(fill="x", pady=6)

    def _use_model(self, model_id: str) -> None:
        self.state.update_project(base_model_id=model_id)
        self.state.set_active_view("wizard")
        self.state.set_wizard_step(2)

    def _download(self, repo_id: str) -> None:
        def _run() -> None:
            res = self.hf.download_model(repo_id, mock=self.state.mock_mode)
            self.after(0, lambda: messagebox.showinfo("HF Download", f"Downloaded {repo_id} -> {res.get('local_dir')}" if res.get("ok") else str(res.get("error"))))

        threading.Thread(target=_run, daemon=True).start()

    def _search(self) -> None:
        for w in self.search_results_frame.winfo_children():
            w.destroy()
        try:
            items = self.hf.search_models(self.search_var.get(), mock=self.state.mock_mode)
        except Exception as exc:
            tk.Label(self.search_results_frame, text=f"Search error: {exc}", bg=PALETTE["bg_canvas"], fg=PALETTE["danger"]).pack(anchor="w")
            return
        for item in items:
            row = CardFrame(self.search_results_frame, padx=10, pady=6)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=item["id"], bg=row["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Button(row, text="Download", style="Secondary.TButton", command=lambda r=item["id"]: self._download(r)).pack(side="right")

    def _publish(self, repo_type: str) -> None:
        folder = self.state.project.output_dir or str(Path.home() / ".smallerlm" / "outputs")
        res = self.hf.publish_folder(
            local_folder=folder,
            repo_id=self.repo_id_var.get().strip(),
            repo_type=repo_type,
            private=self.private_var.get(),
            base_model_id=self.state.project.base_model_id,
            eval_report=self.state.project.eval_report,
            mock=self.state.mock_mode,
        )
        if res.get("ok"):
            messagebox.showinfo("Published", f"Published to {res.get('url')}\nCard: {res.get('readme_path', 'README.md')}")
        else:
            messagebox.showerror("Publish Failed", str(res.get("error")))

    def _share_recipe(self) -> None:
        dest = filedialog.asksaveasfilename(defaultextension=".smallerlm.json", filetypes=[("SmallerLM Recipe", "*.smallerlm.json")])
        if dest:
            export_recipe(self.state.project, dest)
            messagebox.showinfo("Recipe Saved", f"Saved secret-free recipe to {dest}")

    def _list_cache(self) -> None:
        messagebox.showinfo("HF Cache", self.hf.list_cache(mock=self.state.mock_mode))

    def _prune_cache(self) -> None:
        messagebox.showinfo("HF Cache Pruned", self.hf.prune_cache(mock=self.state.mock_mode))

    def refresh(self) -> None:
        for w in self.local_list_frame.winfo_children():
            w.destroy()
        if not self.state.local_models:
            tk.Label(self.local_list_frame, text="No built models in this session yet. Run a project in New Project or download a Starter Model.", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(anchor="w")
            return
        for m in self.state.local_models:
            c = CardFrame(self.local_list_frame, padx=10, pady=8)
            c.pack(fill="x", pady=3)
            tk.Label(c, text=f"{m.get('name')} ({m.get('base_model')})", bg=c["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Button(c, text="Test in Playground", style="Accent.TButton", command=lambda: self.state.set_active_view("playground")).pack(side="right")
