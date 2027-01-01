"""Environments View: Isolated venv status & 1-click installer across all 5 tiers."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict

from smallerlm.core.env_manager import EnvManager, get_all_env_specs
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class EnvironmentsView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.mgr = EnvManager()
        self._badges: Dict[str, tk.Label] = {}
        self._buttons: Dict[str, ttk.Button] = {}
        self._installing: set[str] = set()
        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=20, pady=16)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Isolated Environments Manager", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(root, text="Each toolkit runs in its own isolated venv under ~/.smallerlm/envs/ — keeping the host GUI 100% dependency-free.", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(anchor="w", pady=(2, 12))

        for name, spec in get_all_env_specs().items():
            card = CardFrame(root, padx=12, pady=8)
            card.pack(fill="x", pady=4)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=f"{name}  ({spec.tier})", bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
            st = self.mgr.probe_env(name)
            installed = st["status"] == "installed"
            badge = make_badge(hdr, "Installed" if installed else "Not Installed", tone="success" if installed else "neutral")
            badge.pack(side="right", padx=(8, 0))
            self._badges[name] = badge
            btn = ttk.Button(hdr, text="Install / Repair", style="Secondary.TButton", command=lambda n=name: self._install(n))
            btn.pack(side="right")
            self._buttons[name] = btn

            desc = spec.description.replace("`", "")
            tk.Label(card, text=f"{desc}  •  Packages: {', '.join(spec.packages)}", bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 8)).pack(anchor="w", pady=(3, 0))

    def _install(self, env_name: str) -> None:
        if env_name in self._installing:
            return
        if self.state.mock_mode:
            messagebox.showinfo("Mock Mode", f"Simulated install of isolated environment '{env_name}'.")
            return

        self._installing.add(env_name)
        btn = self._buttons.get(env_name)
        if btn is not None and btn.winfo_exists():
            btn.configure(state="disabled", text="Installing...")
        badge = self._badges.get(env_name)
        if badge is not None and badge.winfo_exists():
            badge.configure(text="Installing...", bg=PALETTE["accent_soft"], fg=PALETTE["accent"])

        def _worker() -> None:
            ok = False
            try:
                ok = self.mgr.create_and_install(env_name)
            except Exception:
                ok = False
            try:
                if self.winfo_exists():
                    self.after(0, lambda: self.winfo_exists() and self._on_done(env_name, ok))
            except (tk.TclError, RuntimeError):
                self._installing.discard(env_name)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, env_name: str, ok: bool) -> None:
        self._installing.discard(env_name)
        if not self.winfo_exists():
            return
        btn = self._buttons.get(env_name)
        if btn is not None and btn.winfo_exists():
            btn.configure(state="normal", text="Install / Repair")
        self.refresh()
        if ok:
            messagebox.showinfo("Environment Ready", f"Successfully installed '{env_name}'.")
        else:
            messagebox.showerror("Install Failed", f"Failed to install '{env_name}'. Check network or Python version.")

    def refresh(self) -> None:
        if not self.winfo_exists():
            return
        for name, badge in self._badges.items():
            if not badge.winfo_exists():
                continue
            if name in self._installing:
                continue
            st = self.mgr.probe_env(name)
            inst = st["status"] == "installed"
            badge.configure(
                text="Installed" if inst else "Not Installed",
                bg=PALETTE["success_soft"] if inst else PALETTE["bg_card"],
                fg=PALETTE["success"] if inst else PALETTE["text_muted"],
            )
