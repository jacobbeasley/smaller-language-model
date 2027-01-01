"""MCP Tools Manager View: toggle cards, Built-in Web Search, + Add Server, Test Tools, Import/Export."""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Dict

from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.mcp.config_store import MCPConfigStore
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


class MCPView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.store = MCPConfigStore()
        self._build()

    def _build(self) -> None:
        root = tk.Frame(self, bg=PALETTE["bg_canvas"], padx=20, pady=16)
        root.pack(fill="both", expand=True)

        hdr = tk.Frame(root, bg=PALETTE["bg_canvas"])
        hdr.pack(fill="x", pady=(0, 10))
        tk.Label(hdr, text="MCP Tools & Servers", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Button(hdr, text="+ Add MCP Server", style="Accent.TButton", command=self._add_server_modal).pack(side="right", padx=(6, 0))
        ttk.Button(hdr, text="Export mcp.json", style="Secondary.TButton", command=self._export_json).pack(side="right", padx=(6, 0))
        ttk.Button(hdr, text="Import mcp.json", style="Secondary.TButton", command=self._import_json).pack(side="right")

        tk.Label(
            root,
            text="Give your local SmallerLanguageModel live tools. Built-in Web Search ships enabled with zero external packages or API keys.",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
        ).pack(anchor="w", pady=(0, 10))

        self.cards_scroll = ScrollableFrame(root)
        self.cards_scroll.pack(fill="both", expand=True)

        # Test Tools Console
        console_card = CardFrame(root)
        console_card.pack(fill="x", pady=(10, 0))
        tk.Label(console_card, text="Test Tools Console", bg=console_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.console_out = tk.Text(console_card, height=6, bg=PALETTE["bg_log"], fg=PALETTE["fg_log"], font=("Consolas", 9), relief="flat")
        self.console_out.pack(fill="x", pady=(6, 0))
        self.console_out.insert("1.0", "Click 'Test Tools' on any server above to inspect its live MCP tool schema...\n")
        self.console_out.configure(state="disabled")

        self.refresh()

    def _set_console(self, text: str, append: bool = False) -> None:
        if not self.winfo_exists():
            return
        self.console_out.configure(state="normal")
        if not append:
            self.console_out.delete("1.0", "end")
        self.console_out.insert("end", text)
        self.console_out.see("end")
        self.console_out.configure(state="disabled")

    def _toggle_server(self, sid: str, var: tk.BooleanVar) -> None:
        self.store.set_enabled(sid, var.get())
        self.refresh()

    def _test_server(self, sid: str, cfg: Dict[str, Any]) -> None:
        import threading as _threading

        self._set_console(f"Connecting to '{cfg.get('name', sid)}'...\n", append=False)

        def _worker() -> None:
            lines: list[str] = []
            client = MCPClient(cfg)
            try:
                client.connect()
                tools = client.list_tools()
                lines.append(f"Discovered {len(tools)} tool(s): {[t['name'] for t in tools]}\n")
                if sid == "builtin_web_search" and any(t["name"] == "web_search" for t in tools):
                    res = client.call_tool("web_search", {"query": "Qwen3-4B Hugging Face", "max_results": 2})
                    lines.append(f"Sample web_search output:\n{res[:400]}\n")
            except Exception as exc:
                lines.append(f"Error: {exc}\n")
            finally:
                client.close()
            out_txt = "".join(lines)
            try:
                if self.winfo_exists():
                    self.after(0, lambda t=out_txt: self._set_console(t, append=True))
            except (tk.TclError, RuntimeError):
                pass

        _threading.Thread(target=_worker, daemon=True).start()

    def _add_server_modal(self) -> None:
        name = simpledialog.askstring("Add MCP Server", "Server Name (e.g. my_sqlite):", parent=self)
        if not name:
            return
        cmd = simpledialog.askstring("Add MCP Server", "Command (e.g. uvx or npx):", parent=self)
        if not cmd:
            return
        args_str = simpledialog.askstring("Add MCP Server", "Space-separated arguments:", parent=self) or ""
        sid = name.lower().replace(" ", "_")
        self.store.upsert_server(
            sid,
            {
                "id": sid,
                "name": name,
                "description": f"Custom stdio server: {cmd} {args_str}",
                "transport": "stdio",
                "command": cmd,
                "args": args_str.split(),
                "builtin": False,
                "enabled": True,
            },
        )
        self.refresh()

    def _export_json(self) -> None:
        dest = filedialog.asksaveasfilename(defaultextension=".json", initialfile="mcp.json")
        if dest:
            self.store.export_json(dest)
            messagebox.showinfo("Exported", f"Exported MCP config to {dest}")

    def _import_json(self) -> None:
        src = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if src:
            self.store.import_json(src)
            self.refresh()

    def refresh(self) -> None:
        for w in self.cards_scroll.inner.winfo_children():
            w.destroy()
        servers = self.store.load_all()
        for sid, cfg in servers.items():
            enabled = bool(cfg.get("enabled"))
            card = CardFrame(self.cards_scroll.inner, selected=enabled, padx=12, pady=10)
            card.pack(fill="x", pady=4)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            var = tk.BooleanVar(value=enabled)
            tk.Checkbutton(
                hdr,
                text=cfg.get("name", sid),
                variable=var,
                bg=card["bg"],
                fg=PALETTE["text_primary"],
                selectcolor=card["bg"],
                font=("Segoe UI", 10, "bold"),
                command=lambda s=sid, v=var: self._toggle_server(s, v),
            ).pack(side="left")
            if cfg.get("builtin"):
                make_badge(hdr, "Built-In • Zero Deps", tone="accent").pack(side="left", padx=8)
            ttk.Button(hdr, text="Test Tools", style="Secondary.TButton", command=lambda s=sid, c=cfg: self._test_server(s, c)).pack(side="right")
            tk.Label(card, text=cfg.get("description", ""), bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9)).pack(anchor="w", pady=(3, 0))
