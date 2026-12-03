"""Wizard Step 1: Plain-English Goal Cards & Resume Recent Project."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict

from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class StepGoalView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self._cards: Dict[str, CardFrame] = {}
        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=24, pady=18)
        root.pack(fill="both", expand=True)

        tk.Label(
            root,
            text="What do you want to build today?",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            root,
            text="Pick a plain-English goal. SmallerLanguageModel automatically chooses the best ML toolkits and compute plan.",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
        ).pack(anchor="w", pady=(4, 16))

        goals = self.state.defaults.get("goals", [])
        grid = tk.Frame(root, bg=PALETTE["bg_canvas"])
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        for idx, g in enumerate(goals):
            gid = g["id"]
            selected = self.state.project.goal_id == gid
            card = CardFrame(grid, selected=selected)
            card.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=(0 if idx % 2 == 0 else 8, 8 if idx % 2 == 0 else 0), pady=6)
            self._cards[gid] = card

            title_lbl = tk.Label(
                card,
                text=g["title"],
                bg=card["bg"],
                fg=PALETTE["text_primary"],
                font=("Segoe UI", 11, "bold"),
                anchor="w",
            )
            title_lbl.pack(fill="x")
            sub_lbl = tk.Label(
                card,
                text=g["subtitle"],
                bg=card["bg"],
                fg=PALETTE["text_muted"],
                wraplength=360,
                justify="left",
                anchor="w",
            )
            sub_lbl.pack(fill="x", pady=(4, 8))

            stages_row = tk.Frame(card, bg=card["bg"])
            stages_row.pack(fill="x")
            for s in g.get("stages", []):
                make_badge(stages_row, s, tone="accent" if selected else "neutral").pack(side="left", padx=(0, 6))

            for w in (card, title_lbl, sub_lbl, stages_row):
                w.bind("<Button-1>", lambda _e, goal_id=gid: self._select_goal(goal_id))

        # Recent / Resume Project section
        sep = tk.Frame(root, bg=PALETTE["border"], height=1)
        sep.pack(fill="x", pady=(20, 14))

        rec_hdr = tk.Frame(root, bg=PALETTE["bg_canvas"])
        rec_hdr.pack(fill="x")
        tk.Label(
            rec_hdr,
            text="Resume a Saved Project",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")
        ttk.Button(
            rec_hdr,
            text="Open project.smallerlm.json...",
            style="Secondary.TButton",
            command=self._open_project_dialog,
        ).pack(side="right")

        self.recent_frame = tk.Frame(root, bg=PALETTE["bg_canvas"])
        self.recent_frame.pack(fill="x", pady=(8, 0))
        self.refresh()

    def _select_goal(self, goal_id: str) -> None:
        self.state.update_project(goal_id=goal_id)
        self.refresh()

    def _open_project_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Open SmallerLanguageModel Project",
            filetypes=[("SmallerLM Project", "*.smallerlm.json"), ("JSON", "*.json")],
        )
        if path:
            try:
                self.state.load_project(path)
                self.refresh()
                messagebox.showinfo("Project Loaded", f"Loaded '{self.state.project.name}'.")
            except Exception as exc:
                messagebox.showerror("Load Failed", str(exc))

    def refresh(self) -> None:
        active = self.state.project.goal_id
        for gid, card in self._cards.items():
            is_sel = gid == active
            card.set_selected(is_sel)
            new_bg = card["bg"]
            for child in card.winfo_children():
                if isinstance(child, (tk.Label, tk.Frame)):
                    child.configure(bg=new_bg)

        for w in self.recent_frame.winfo_children():
            w.destroy()
        recents = self.state.get_recent_projects()
        if not recents:
            empty_card = CardFrame(self.recent_frame, padx=12, pady=10)
            empty_card.pack(fill="x")
            tk.Label(
                empty_card,
                text="No recent projects saved yet. Projects save automatically as project.smallerlm.json once you run or save a build.",
                bg=empty_card["bg"],
                fg=PALETTE["text_muted"],
                font=("Segoe UI", 9),
            ).pack(anchor="w")
        else:
            for item in recents[:4]:
                row = CardFrame(self.recent_frame, padx=10, pady=8)
                row.pack(fill="x", pady=3)
                tk.Label(row, text=item.get("name", "Untitled"), bg=row["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 9, "bold")).pack(side="left")
                tk.Label(row, text=f"  {item.get('path', '')}", bg=row["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 8)).pack(side="left")
                ttk.Button(
                    row,
                    text="Resume",
                    style="Secondary.TButton",
                    command=lambda p=item["path"]: self.state.load_project(p),
                ).pack(side="right")
