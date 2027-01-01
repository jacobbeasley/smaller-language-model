"""4-Step Wizard Container with top stepper bar."""

from __future__ import annotations

import tkinter as tk
from typing import List

from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
from smallerlm.ui.step_goal import StepGoalView
from smallerlm.ui.step_inputs import StepInputsView
from smallerlm.ui.step_review import StepReviewView
from smallerlm.ui.step_run import StepRunView
from smallerlm.ui.theme import PALETTE


class WizardContainer(tk.Frame):
    STEP_TITLES = [
        "1. Goal",
        "2. Model & Data",
        "3. Compute & Quality",
        "4. Build & Export",
    ]

    def __init__(self, parent: tk.Misc, state: AppState, runner: PipelineRunner) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.runner = runner
        self._step_labels: List[tk.Label] = []

        self._build_stepper()
        self.body = tk.Frame(self, bg=PALETTE["bg_canvas"])
        self.body.pack(fill="both", expand=True)

        self.step1 = StepGoalView(self.body, state)
        self.step2 = StepInputsView(self.body, state)
        self.step3 = StepReviewView(self.body, state, runner, on_start_build=self._start_build)
        self.step4 = StepRunView(self.body, state, runner)
        self._views = {1: self.step1, 2: self.step2, 3: self.step3, 4: self.step4}

        self._unsubs = [
            self.state.bus.subscribe("wizard_step_changed", lambda s: self.show_step(int(s))),
            self.state.bus.subscribe("project_updated", lambda _p: self._refresh_active()),
        ]
        self.bind("<Destroy>", self._on_destroy)
        self.show_step(self.state.wizard_step)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            for unsub in self._unsubs:
                unsub()
            self._unsubs.clear()

    def _build_stepper(self) -> None:
        bar = tk.Frame(self, bg=PALETTE["bg_card"], padx=20, pady=10)
        bar.pack(fill="x")
        tk.Frame(self, bg=PALETTE["border"], height=1).pack(fill="x")
        for idx, title in enumerate(self.STEP_TITLES, start=1):
            lbl = tk.Label(
                bar,
                text=title,
                bg=PALETTE["bg_card"],
                fg=PALETTE["text_muted"],
                font=("Segoe UI", 10, "bold"),
                padx=12,
                pady=4,
                cursor="hand2",
                takefocus=1,
            )
            lbl.pack(side="left", padx=(0, 8))
            lbl.bind("<Button-1>", lambda _e, s=idx: self._navigate_to(s))
            lbl.bind("<Return>", lambda _e, s=idx: self._navigate_to(s))
            lbl.bind("<space>", lambda _e, s=idx: self._navigate_to(s))
            self._step_labels.append(lbl)

    def _navigate_to(self, step: int) -> None:
        cur = self._views.get(self.state.wizard_step)
        if cur is not None and hasattr(cur, "commit"):
            try:
                cur.commit()  # type: ignore[attr-defined]
            except Exception:
                pass
        self.state.set_wizard_step(step)

    def show_step(self, step: int) -> None:
        for s, view in self._views.items():
            if s == step:
                view.pack(fill="both", expand=True)
                view.refresh()
            else:
                view.pack_forget()
        for idx, lbl in enumerate(self._step_labels, start=1):
            if idx == step:
                lbl.configure(bg=PALETTE["accent"], fg=PALETTE["on_accent"])
            elif idx < step:
                lbl.configure(bg=PALETTE["accent_soft"], fg=PALETTE["accent"])
            else:
                lbl.configure(bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])

    def _refresh_active(self) -> None:
        v = self._views.get(self.state.wizard_step)
        if v:
            v.refresh()

    def _start_build(self) -> None:
        self.state.set_wizard_step(4)
        self.step4.start_pipeline()
