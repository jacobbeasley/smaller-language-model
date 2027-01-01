"""Tool Launcher View: one-click browser launchers for LLaMA-Factory LlamaBoard and HF AutoTrain."""

from __future__ import annotations

import subprocess
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Optional
import webbrowser

from smallerlm.core.env_manager import EnvManager
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, make_badge


class LauncherView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.mgr = EnvManager()
        self._procs: Dict[str, subprocess.Popen[str]] = {}
        self._build()

    def _build(self) -> None:
        root = tk.Frame(self, bg=PALETTE["bg_canvas"], padx=24, pady=18)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Native Web UI Launcher", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(root, text="Launch the native browser UIs of installed ML toolkits in one click.", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(anchor="w", pady=(2, 14))

        self._badges: Dict[str, tuple[tk.Label, str]] = {}
        tools = [
            ("llamafactory", "LLaMA-Factory (LlamaBoard)", "env_llamafactory", ["llamafactory-cli", "webui"], "http://127.0.0.1:7860"),
            ("autotrain", "Hugging Face AutoTrain UI", "env_autotrain", ["autotrain", "app", "--port", "7861"], "http://127.0.0.1:7861"),
        ]
        for tid, title, env_name, cmd, url in tools:
            card = CardFrame(root)
            card.pack(fill="x", pady=6)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=title, bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 11, "bold")).pack(side="left")
            st = self.mgr.probe_env(env_name)
            badge = make_badge(hdr, "Ready" if st["status"] == "installed" else "Not Installed", tone="success" if st["status"] == "installed" else "neutral")
            badge.pack(side="left", padx=10)
            self._badges[tid] = (badge, env_name)
            ttk.Button(hdr, text="Stop", style="Secondary.TButton", command=lambda t=tid: self._stop(t)).pack(side="right", padx=(6, 0))
            ttk.Button(hdr, text="Launch in Browser →", style="Accent.TButton", command=lambda t=tid, e=env_name, c=cmd, u=url: self._launch(t, e, c, u)).pack(side="right")

    def _launch(self, tid: str, env_name: str, cmd: list[str], url: str) -> None:
        if self.state.mock_mode:
            messagebox.showinfo("Mock Mode", f"Simulated launch of {tid} at {url}")
            return
        self._stop(tid)
        resolved = [self.mgr.resolve_cli(env_name, cmd[0]), *cmd[1:]]
        try:
            self._procs[tid] = subprocess.Popen(resolved, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            webbrowser.open(url)
        except Exception as exc:
            messagebox.showerror("Launch Failed", f"Could not start {tid}: {exc}\nInstall '{env_name}' in Environments first.")

    def _stop(self, tid: str) -> None:
        proc: Optional[subprocess.Popen[str]] = self._procs.pop(tid, None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def cleanup(self) -> None:
        for tid in list(self._procs.keys()):
            self._stop(tid)

    def refresh(self) -> None:
        for badge, env_name in self._badges.values():
            if not badge.winfo_exists():
                continue
            st = self.mgr.probe_env(env_name)
            installed = st["status"] == "installed"
            badge.configure(
                text="Ready" if installed else "Not Installed",
                bg=PALETTE["success_soft"] if installed else PALETTE["bg_card"],
                fg=PALETTE["success"] if installed else PALETTE["text_muted"],
            )
