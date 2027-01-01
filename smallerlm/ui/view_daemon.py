"""Daemon & Remote Runners View: Local Daemon Control, API Key Auth, Web Explorer, and Remote Nodes."""

from __future__ import annotations

import json
import secrets as py_secrets
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Optional
import webbrowser

from smallerlm.core.daemon.registry import RemoteDaemonNode, RemoteDaemonStore
from smallerlm.core.daemon.server import DaemonConfig, DaemonServer
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class DaemonView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.secrets = SecretStore()
        self.registry = RemoteDaemonStore(secrets=self.secrets)
        self._daemon: Optional[DaemonServer] = None

        self.host_var = tk.StringVar(value="127.0.0.1")
        self.port_var = tk.IntVar(value=8765)
        self.require_key_var = tk.BooleanVar(value=bool(self.secrets.get("SMALLERLM_DAEMON_API_KEY")))
        self.api_key_var = tk.StringVar(value=self.secrets.get("SMALLERLM_DAEMON_API_KEY"))
        self._show_key = False

        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=20, pady=16)
        root.pack(fill="both", expand=True)

        tk.Label(
            root,
            text="Daemon, MCP API & Remote Runners",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            root,
            text="Run smallerlm as an HTTP/MCP daemon for AI Coding Agents, or register remote daemon machines to orchestrate multi-computer workflows.",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
        ).pack(anchor="w", pady=(2, 12))

        # --- Local Daemon Control Card ---
        d_card = CardFrame(root)
        d_card.pack(fill="x", pady=(0, 10))
        hdr = tk.Frame(d_card, bg=d_card["bg"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Local Daemon Server", bg=d_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 11, "bold")).pack(side="left")
        self.status_badge = make_badge(hdr, "Stopped", tone="neutral")
        self.status_badge.pack(side="right")

        row1 = tk.Frame(d_card, bg=d_card["bg"])
        row1.pack(fill="x", pady=(10, 6))
        tk.Label(row1, text="Bind Host:", bg=d_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Entry(row1, textvariable=self.host_var, width=16).pack(side="left", padx=(6, 14))
        tk.Label(row1, text="Port:", bg=d_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Spinbox(row1, from_=1024, to=65535, textvariable=self.port_var, width=8).pack(side="left", padx=(6, 14))

        self.start_btn = ttk.Button(row1, text="Start Daemon", style="Accent.TButton", command=self._toggle_daemon)
        self.start_btn.pack(side="right")

        # API Key Auth row
        row2 = tk.Frame(d_card, bg=d_card["bg"])
        row2.pack(fill="x", pady=(4, 6))
        tk.Checkbutton(
            row2,
            text="Require API Key for Daemon APIs",
            variable=self.require_key_var,
            bg=d_card["bg"],
            fg=PALETTE["text_primary"],
            selectcolor=d_card["bg"],
        ).pack(side="left", padx=(0, 12))

        self.key_entry = ttk.Entry(row2, textvariable=self.api_key_var, show="*", width=28)
        self.key_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(row2, text="Show", style="Secondary.TButton", command=self._toggle_show_key).pack(side="left", padx=(6, 0))
        ttk.Button(row2, text="Generate Key", style="Secondary.TButton", command=self._generate_api_key).pack(side="left", padx=(6, 0))
        ttk.Button(row2, text="Save", style="Secondary.TButton", command=self._save_api_key).pack(side="left", padx=(6, 0))

        row3 = tk.Frame(d_card, bg=d_card["bg"])
        row3.pack(fill="x", pady=(6, 0))
        self.explorer_btn = ttk.Button(row3, text="Open Web API Explorer", style="Secondary.TButton", command=self._open_explorer)
        self.explorer_btn.pack(side="left", padx=(0, 8))
        ttk.Button(row3, text="Copy mcp.json for AI Agents", style="Secondary.TButton", command=self._copy_mcp_json).pack(side="left")
        self.url_lbl = tk.Label(row3, text="Not running", bg=d_card["bg"], fg=PALETTE["text_muted"], font=("Consolas", 9))
        self.url_lbl.pack(side="right")

        # --- Remote Daemons Card ---
        r_card = CardFrame(root)
        r_card.pack(fill="x", pady=(0, 10))
        rhdr = tk.Frame(r_card, bg=r_card["bg"])
        rhdr.pack(fill="x", pady=(0, 8))
        tk.Label(rhdr, text="Remote Daemon Runners (Multi-Computer Orchestration)", bg=r_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(rhdr, text="+ Add Remote Daemon", style="Accent.TButton", command=self._add_remote_modal).pack(side="right", padx=(6, 0))
        ttk.Button(rhdr, text="Ping All", style="Secondary.TButton", command=self._ping_all).pack(side="right")

        self.nodes_frame = tk.Frame(r_card, bg=r_card["bg"])
        self.nodes_frame.pack(fill="x")

        # --- Live Daemon Log ---
        l_card = CardFrame(root)
        l_card.pack(fill="x")
        tk.Label(l_card, text="Daemon Request & Job Log", bg=l_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.log_box = tk.Text(l_card, height=7, bg=PALETTE["bg_log"], fg=PALETTE["fg_log"], font=("Consolas", 9), relief="flat")
        self.log_box.pack(fill="x", pady=(6, 0))
        self.log_box.insert("1.0", "Start the local daemon to accept REST (/api/v1/*) and MCP (/mcp) requests.\n")
        self.log_box.configure(state="disabled")

        self.refresh()

    def _append_log(self, line: str) -> None:
        def _do() -> None:
            if not self.winfo_exists():
                return
            self.log_box.configure(state="normal")
            self.log_box.insert("end", line + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        try:
            if self.winfo_exists():
                self.after(0, _do)
        except Exception:
            pass

    def _toggle_show_key(self) -> None:
        self._show_key = not self._show_key
        self.key_entry.configure(show="" if self._show_key else "*")

    def _generate_api_key(self) -> None:
        key = f"slm_{py_secrets.token_urlsafe(24)}"
        self.api_key_var.set(key)
        self.require_key_var.set(True)
        self.secrets.set("SMALLERLM_DAEMON_API_KEY", key)
        self._append_log("[Daemon] Generated and saved new API key to SecretStore.")

    def _save_api_key(self) -> None:
        key = self.api_key_var.get().strip()
        if key:
            self.secrets.set("SMALLERLM_DAEMON_API_KEY", key)
            messagebox.showinfo("Saved", "Saved SMALLERLM_DAEMON_API_KEY to SecretStore.")
        else:
            self.secrets.delete("SMALLERLM_DAEMON_API_KEY")
            messagebox.showinfo("Cleared", "Cleared SMALLERLM_DAEMON_API_KEY from SecretStore.")

    def _toggle_daemon(self) -> None:
        if self._daemon is not None and self._daemon.is_running:
            self._daemon.stop()
            self._daemon = None
            self.start_btn.configure(text="Start Daemon")
            self.status_badge.configure(text="Stopped", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])
            self.url_lbl.configure(text="Not running")
            return

        host = self.host_var.get().strip() or "127.0.0.1"
        port = int(self.port_var.get() or 8765)
        req_key = bool(self.require_key_var.get())
        api_key = self.api_key_var.get().strip()
        if req_key and not api_key:
            api_key = f"slm_{py_secrets.token_urlsafe(24)}"
            self.api_key_var.set(api_key)
        if api_key:
            self.secrets.set("SMALLERLM_DAEMON_API_KEY", api_key)

        cfg = DaemonConfig(host=host, port=port, require_api_key=req_key, api_key=api_key)
        self._daemon = DaemonServer(self.state, config=cfg, registry=self.registry, log_cb=self._append_log)
        url = self._daemon.start()
        self.start_btn.configure(text="Stop Daemon")
        self.status_badge.configure(text="Running", bg=PALETTE["success_soft"], fg=PALETTE["success"])
        self.url_lbl.configure(text=f"{url}/explorer")

    def _open_explorer(self) -> None:
        if self._daemon is None or not self._daemon.is_running:
            self._toggle_daemon()
        if self._daemon is not None:
            webbrowser.open(f"{self._daemon.base_url}/explorer")

    def _copy_mcp_json(self) -> None:
        host = self.host_var.get().strip() or "127.0.0.1"
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        port = int(self.port_var.get() or 8765)
        entry: dict = {"url": f"http://{host}:{port}/mcp"}
        if self.require_key_var.get() and self.api_key_var.get().strip():
            entry["headers"] = {"Authorization": f"Bearer {self.api_key_var.get().strip()}"}
        snippet = json.dumps({"mcpServers": {"smallerlm": entry}}, indent=2)
        self.clipboard_clear()
        self.clipboard_append(snippet)
        messagebox.showinfo("Copied", "Copied MCP client config (mcp.json) to clipboard.")

    def _add_remote_modal(self) -> None:
        name = simpledialog.askstring("Add Remote Daemon", "Node Name (e.g. gpu-workstation):", parent=self)
        if not name:
            return
        url = simpledialog.askstring("Add Remote Daemon", "Daemon URL (e.g. http://192.168.1.50:8765):", parent=self)
        if not url:
            return
        api_key = simpledialog.askstring("Add Remote Daemon", "API Key (leave blank if none):", parent=self, show="*") or ""
        node = self.registry.upsert_node(name=name, url=url, api_key=api_key)
        self.refresh()
        self._ping_one(node.id)

    def _run_bg_refresh(self, fn: object) -> None:
        import threading as _threading

        def _work() -> None:
            try:
                fn()  # type: ignore[operator]
            except Exception:
                pass
            try:
                if self.winfo_exists():
                    self.after(0, lambda: self.winfo_exists() and self.refresh())
            except Exception:
                pass

        _threading.Thread(target=_work, daemon=True).start()

    def _ping_all(self) -> None:
        self._run_bg_refresh(lambda: self.registry.ping_all(timeout=2.5))

    def _ping_one(self, node_id: str) -> None:
        self._run_bg_refresh(lambda: self.registry.ping_node(node_id, timeout=2.5))

    def _remove_one(self, node_id: str) -> None:
        if not messagebox.askyesno("Remove Remote Daemon", f"Remove remote daemon '{node_id}'?", parent=self):
            return
        self.registry.remove_node(node_id)
        self.refresh()

    def cleanup(self) -> None:
        if self._daemon is not None:
            try:
                self._daemon.stop()
            except Exception:
                pass
            self._daemon = None

    def refresh(self) -> None:
        for w in self.nodes_frame.winfo_children():
            w.destroy()
        nodes = self.registry.list_nodes()
        if not nodes:
            tk.Label(
                self.nodes_frame,
                text="No remote daemons registered yet. Click '+ Add Remote Daemon' to connect another computer.",
                bg=self.nodes_frame["bg"],
                fg=PALETTE["text_muted"],
            ).pack(anchor="w", pady=4)
            return

        for node in nodes:
            self._render_node_row(node)

    def _render_node_row(self, node: RemoteDaemonNode) -> None:
        row = tk.Frame(self.nodes_frame, bg=PALETTE["bg_card"], padx=10, pady=8, highlightbackground=PALETTE["border"], highlightthickness=1)
        row.pack(fill="x", pady=4)

        left = tk.Frame(row, bg=row["bg"])
        left.pack(side="left", fill="x", expand=True)
        hw = node.last_hardware or {}
        gpu_count = len(hw.get("gpus") or [])
        vram = hw.get("total_vram_gb", 0)
        ram = hw.get("ram_gb", 0)
        hw_txt = f"{gpu_count} GPU(s), {vram} GB VRAM, {ram} GB RAM" if hw else "Hardware not probed yet"
        key_txt = " · API Key Set" if node.api_key_secret_key else ""
        tk.Label(left, text=f"{node.name}  ({node.url}){key_txt}", bg=row["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        tk.Label(left, text=hw_txt + (f" · {node.last_error}" if node.last_error else ""), bg=row["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9)).pack(anchor="w")

        right = tk.Frame(row, bg=row["bg"])
        right.pack(side="right")
        tone = "success" if node.last_status == "online" else ("warning" if node.last_status == "unauthorized" else "neutral")
        make_badge(right, node.last_status.upper(), tone=tone).pack(side="left", padx=(0, 8))
        ttk.Button(right, text="Ping", style="Secondary.TButton", command=lambda nid=node.id: self._ping_one(nid)).pack(side="left", padx=(0, 4))
        ttk.Button(right, text="Remove", style="Secondary.TButton", command=lambda nid=node.id: self._remove_one(nid)).pack(side="left")
