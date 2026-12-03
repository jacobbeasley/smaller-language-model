"""Playground & Eval View: Chat (Qwen3 Think toggle + MCP tool pills), A/B Compare, Eval Scorecard."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List

from smallerlm.config.schema import EvalReport
from smallerlm.core.drivers import SERVING_FACTORY
from smallerlm.core.eval.evaluator import render_scorecard_markdown, run_evaluation
from smallerlm.core.inference.chat_loop import ChatResponse, run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.mcp.config_store import MCPConfigStore
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, attach_tooltip, make_badge


class PlaygroundView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.server_mgr = LocalServerManager()
        self.mcp_store = MCPConfigStore()
        self._messages: List[Dict[str, Any]] = []

        self.model_var = tk.StringVar(value=state.project.base_model_id or "Qwen/Qwen3-4B")
        self.serving_var = tk.StringVar(value="ollama")
        self.url_var = tk.StringVar(value="http://localhost:11434/v1")
        self.think_var = tk.BooleanVar(value=False)
        self.ask_tools_var = tk.BooleanVar(value=False)
        self.use_mcp_var = tk.BooleanVar(value=True)
        self.prompt_var = tk.StringVar()
        self.ab_prompt_var = tk.StringVar(value="Explain why Qwen3-4B is ideal for local tool calling.")
        self._build()

    def _build(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=12)

        self.tab_chat = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        self.tab_ab = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        self.tab_eval = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        nb.add(self.tab_chat, text="Chat & MCP Tools")
        nb.add(self.tab_ab, text="A/B Teacher vs. Student")
        nb.add(self.tab_eval, text="Eval Scorecard")

        self._build_chat_tab()
        self._build_ab_tab()
        self._build_eval_tab()

    def _build_chat_tab(self) -> None:
        root = tk.Frame(self.tab_chat, bg=PALETTE["bg_canvas"], padx=14, pady=12)
        root.pack(fill="both", expand=True)

        top = CardFrame(root, padx=12, pady=8)
        top.pack(fill="x", pady=(0, 8))
        r1 = tk.Frame(top, bg=top["bg"])
        r1.pack(fill="x")
        tk.Label(r1, text="Model:", bg=top["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Entry(r1, textvariable=self.model_var, width=22).pack(side="left", padx=(6, 10))
        tk.Label(r1, text="Runtime:", bg=top["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Combobox(r1, textvariable=self.serving_var, values=[m.id for m in SERVING_FACTORY.manifests()], state="readonly", width=13).pack(side="left", padx=(6, 10))
        tk.Label(r1, text="Endpoint:", bg=top["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        ttk.Entry(r1, textvariable=self.url_var, width=24).pack(side="left", padx=(6, 10))
        self.perf_badge = make_badge(r1, "Ready", tone="neutral")
        self.perf_badge.pack(side="right")

        r2 = tk.Frame(top, bg=top["bg"])
        r2.pack(fill="x", pady=(6, 0))
        think_cb = tk.Checkbutton(r2, text="Reasoning Mode (Qwen3 /think)", variable=self.think_var, bg=top["bg"], fg=PALETTE["text_primary"], selectcolor=PALETTE["select_bg"])
        think_cb.pack(side="left", padx=(0, 14))
        attach_tooltip(think_cb, "Lets Qwen3 show step-by-step thinking before answering. Great for math, coding, and logic.")
        mcp_cb = tk.Checkbutton(r2, text="Enable MCP Tools (Web Search)", variable=self.use_mcp_var, bg=top["bg"], fg=PALETTE["text_primary"], selectcolor=PALETTE["select_bg"])
        mcp_cb.pack(side="left", padx=(0, 14))
        attach_tooltip(mcp_cb, "Allows the model to call connected MCP tools (like Web Search) to fetch live facts.")
        ask_cb = tk.Checkbutton(r2, text="Ask before running tools", variable=self.ask_tools_var, bg=top["bg"], fg=PALETTE["text_primary"], selectcolor=PALETTE["select_bg"])
        ask_cb.pack(side="left")
        attach_tooltip(ask_cb, "Prompts for your confirmation before the model executes any external MCP tool call.")

        self.chat_box = tk.Text(root, bg=PALETTE["bg_card"], fg=PALETTE["text_primary"], font=("Segoe UI", 10), relief="flat", wrap="word", padx=12, pady=10)
        self.chat_box.pack(fill="both", expand=True, pady=(0, 8))
        self.chat_box.tag_configure("user", foreground=PALETTE["text_primary"], font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_configure("tool", background=PALETTE["accent_soft"], foreground=PALETTE["accent"], font=("Consolas", 9))
        self.chat_box.tag_configure("assistant", foreground=PALETTE["text_primary"])
        self.chat_box.tag_configure("muted", foreground=PALETTE["text_muted"], font=("Segoe UI", 9))
        self._has_welcome = True
        self.chat_box.insert("end", "Welcome to Playground! Type a message below to chat with your local model, test Qwen3 /think mode, or run live MCP tools.\n", "muted")

        inp = tk.Frame(root, bg=PALETTE["bg_canvas"])
        inp.pack(fill="x")
        entry = ttk.Entry(inp, textvariable=self.prompt_var)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda _e: self._send_chat())
        ttk.Button(inp, text="Clear", style="Secondary.TButton", command=self._clear_chat).pack(side="left", padx=(8, 0))
        ttk.Button(inp, text="Send", style="Accent.TButton", command=self._send_chat).pack(side="left", padx=(6, 0))

    def _build_ab_tab(self) -> None:
        root = tk.Frame(self.tab_ab, bg=PALETTE["bg_canvas"], padx=14, pady=12)
        root.pack(fill="both", expand=True)

        bar = tk.Frame(root, bg=PALETTE["bg_canvas"])
        bar.pack(fill="x", pady=(0, 10))
        ttk.Entry(bar, textvariable=self.ab_prompt_var).pack(side="left", fill="x", expand=True)
        ttk.Button(bar, text="Run A/B Compare", style="Accent.TButton", command=self._run_ab).pack(side="left", padx=(8, 0))

        cols = tk.Frame(root, bg=PALETTE["bg_canvas"])
        cols.pack(fill="both", expand=True)
        cols.columnconfigure(0, weight=1)
        cols.columnconfigure(1, weight=1)

        left = CardFrame(cols)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(left, text="Original Teacher", bg=left["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.ab_left = tk.Text(left, height=16, bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], relief="flat", wrap="word")
        self.ab_left.pack(fill="both", expand=True, pady=(6, 0))

        right = CardFrame(cols)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(right, text="New SmallerLanguageModel", bg=right["bg"], fg=PALETTE["accent"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.ab_right = tk.Text(right, height=16, bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], relief="flat", wrap="word")
        self.ab_right.pack(fill="both", expand=True, pady=(6, 0))

    def _build_eval_tab(self) -> None:
        scroll = ScrollableFrame(self.tab_eval)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=14, pady=12)
        root.pack(fill="both", expand=True)

        hdr = tk.Frame(root, bg=PALETTE["bg_canvas"])
        hdr.pack(fill="x", pady=(0, 10))
        tk.Label(hdr, text="Automated Before vs. After Evaluation Scorecard", bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Button(hdr, text="Run Eval Scorecard", style="Accent.TButton", command=self._run_eval).pack(side="right", padx=(8, 0))
        ttk.Button(hdr, text="Export Markdown", style="Secondary.TButton", command=self._export_eval_md).pack(side="right")

        self.eval_summary_frame = tk.Frame(root, bg=PALETTE["bg_canvas"])
        self.eval_summary_frame.pack(fill="x", pady=6)
        self.eval_md_box = tk.Text(root, height=14, bg=PALETTE["bg_card"], fg=PALETTE["text_primary"], font=("Consolas", 9), relief="flat")
        self.eval_md_box.pack(fill="both", expand=True, pady=(6, 0))

    def _clear_chat(self) -> None:
        self._messages.clear()
        self.chat_box.delete("1.0", "end")
        self._has_welcome = True
        self.chat_box.insert("end", "Welcome to Playground! Type a message below to chat with your local model, test Qwen3 /think mode, or run live MCP tools.\n", "muted")

    def _send_chat(self) -> None:
        text = self.prompt_var.get().strip()
        if not text:
            return
        if getattr(self, "_has_welcome", False):
            self.chat_box.delete("1.0", "end")
            self._has_welcome = False
        self.prompt_var.set("")
        self._messages.append({"role": "user", "content": text})
        self.chat_box.insert("end", f"\nYou: {text}\n", "user")

        use_mcp = self.use_mcp_var.get()
        ask_tools = self.ask_tools_var.get()
        thinking = self.think_var.get()

        def _worker() -> None:
            clients: List[MCPClient] = []
            try:
                if use_mcp:
                    if self.state.mock_mode:
                        os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = "1"
                    for srv in self.mcp_store.get_enabled_servers():
                        c = MCPClient(srv)
                        c.connect()
                        clients.append(c)

                def _confirm(name: str, args: Dict[str, Any]) -> bool:
                    if not ask_tools:
                        return True
                    return messagebox.askyesno("Confirm MCP Tool", f"Allow model to call '{name}' with {args}?")

                resp = run_chat_turn(
                    base_url=self.url_var.get().strip(),
                    model=self.model_var.get().strip(),
                    messages=self._messages,
                    thinking_mode=thinking,
                    mcp_clients=clients,
                    confirm_tool_cb=_confirm if ask_tools else None,
                    mock=self.state.mock_mode,
                )
                self.after(0, lambda: self._append_response(resp))
            except Exception as exc:
                self.after(0, lambda: self.chat_box.insert("end", f"\n[Error] {exc}\n"))
            finally:
                for c in clients:
                    c.close()

        threading.Thread(target=_worker, daemon=True).start()

    def _append_response(self, resp: ChatResponse) -> None:
        for ev in resp.tool_events:
            self.chat_box.insert("end", f"  [MCP Tool: {ev.name}({ev.arguments}) -> {len(ev.result)} chars]\n", "tool")
        self.chat_box.insert("end", f"Assistant: {resp.content}\n", "assistant")
        self.chat_box.see("end")
        self._messages.append({"role": "assistant", "content": resp.content})
        self.perf_badge.configure(text=f"{resp.tokens_per_sec} tok/s • TTFT {resp.ttft_ms}ms", bg=PALETTE["accent_soft"], fg=PALETTE["accent"])

    def _run_ab(self) -> None:
        prompt = self.ab_prompt_var.get().strip()
        teacher = run_chat_turn(self.url_var.get(), self.state.project.base_model_id, [{"role": "user", "content": prompt}], mock=self.state.mock_mode)
        student = run_chat_turn(self.url_var.get(), self.model_var.get(), [{"role": "user", "content": prompt}], mock=self.state.mock_mode)
        self.ab_left.delete("1.0", "end")
        self.ab_left.insert("end", f"[{teacher.tokens_per_sec} tok/s]\n\n{teacher.content}")
        self.ab_right.delete("1.0", "end")
        self.ab_right.insert("end", f"[{student.tokens_per_sec} tok/s]\n\n{student.content}")

    def _run_eval(self) -> None:
        report: EvalReport = run_evaluation(
            teacher_model=self.state.project.base_model_id,
            student_model=self.state.project.name,
            val_jsonl_path=self.state.project.val_dataset_path or None,
            teacher_url=self.url_var.get(),
            student_url=self.url_var.get(),
            mock=self.state.mock_mode,
        )
        self.state.update_project(eval_report=report)
        self.eval_md_box.delete("1.0", "end")
        self.eval_md_box.insert("end", render_scorecard_markdown(report))

    def _export_eval_md(self) -> None:
        if not self.state.project.eval_report:
            messagebox.showinfo("No Report", "Run Eval Scorecard first.")
            return
        dest = filedialog.asksaveasfilename(defaultextension=".md", initialfile="eval_scorecard.md")
        if dest:
            with open(dest, "w", encoding="utf-8") as f:
                f.write(render_scorecard_markdown(self.state.project.eval_report))
            messagebox.showinfo("Exported", f"Saved scorecard to {dest}")

    def refresh(self) -> None:
        self.model_var.set(self.state.project.base_model_id or "Qwen/Qwen3-4B")
