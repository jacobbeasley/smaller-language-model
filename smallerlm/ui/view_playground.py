"""Playground & Eval View: Chat (Qwen3 Think toggle + MCP tool pills), A/B Compare, Eval Scorecard."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import EvalReport, ProjectConfig
from smallerlm.core.drivers import SERVING_FACTORY
from smallerlm.core.eval.evaluator import render_scorecard_markdown, run_evaluation
from smallerlm.core.inference.chat_loop import ChatResponse, run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.mcp.config_store import MCPConfigStore
from smallerlm.core.state import AppState, get_app_home
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, attach_tooltip, make_badge


class PlaygroundView(tk.Frame):
    AUTO_SUBMIT_TIMEOUT_MS = 10_000
    _LOADING_FRAMES = (
        "Assistant: Generating.\n",
        "Assistant: Generating..\n",
        "Assistant: Generating...\n",
    )

    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.server_mgr = LocalServerManager()
        self.mcp_store = MCPConfigStore()
        self._messages: List[Dict[str, Any]] = []
        self._starting_server: bool = False
        self._pending_submit_cb: Optional[Callable[[], None]] = None
        self._pending_submit_after_id: Optional[str] = None
        self._auto_submit_expired: bool = False
        self._loading_active: bool = False
        self._loading_frame: int = 0
        self._loading_after_id: Optional[str] = None

        self.project_var = tk.StringVar()
        self._project_choices: Dict[str, Dict[str, str]] = {}
        self._last_project_key: str = ""
        self.model_var = tk.StringVar(value=self._resolve_student_model())
        self.serving_var = tk.StringVar(value="llama_server")
        self.url_var = tk.StringVar(value="http://127.0.0.1:8080/v1")
        self.think_var = tk.BooleanVar(value=False)
        self.ask_tools_var = tk.BooleanVar(value=False)
        self.use_mcp_var = tk.BooleanVar(value=True)
        self.prompt_var = tk.StringVar()
        self.ab_prompt_var = tk.StringVar(value="Who is Jacob Beasley?")
        self._ab_running = False
        self._eval_running = False
        self._build()
        self.bind("<Destroy>", self._on_destroy)
        self._unsubs = [
            state.bus.subscribe("projects_changed", lambda _p: self.winfo_exists() and self.refresh()),
            state.bus.subscribe("stop_serving_requested", lambda _p: self.winfo_exists() and self._stop_serving()),
            state.bus.subscribe("open_playground_tab", lambda tab: self.winfo_exists() and self.select_tab(str(tab))),
        ]

    def select_tab(self, name: str) -> None:
        if name == "eval" and hasattr(self, "tab_eval"):
            self.nb.select(self.tab_eval)
        elif name == "ab" and hasattr(self, "tab_ab"):
            self.nb.select(self.tab_ab)
        elif hasattr(self, "tab_chat"):
            self.nb.select(self.tab_chat)

    def _resolve_student_model(self) -> str:
        """Prefer a built GGUF or output folder for the active project, falling back to base_model_id."""
        out_dir = Path(self.state.project.output_dir) if self.state.project.output_dir else None
        if out_dir and out_dir.exists():
            ggufs = sorted(p for p in out_dir.rglob("*.gguf") if ".cache" not in p.parts)
            if ggufs:
                return str(ggufs[0])
            if (out_dir / "config.json").exists():
                return str(out_dir)
            configs = sorted(p.parent for p in out_dir.rglob("config.json") if ".cache" not in p.parts and "work" not in p.parts)
            if configs:
                return str(configs[0])
        return self.state.project.base_model_id or "Qwen/Qwen3-4B"

    def _build(self) -> None:
        sel_bar = CardFrame(self, padx=12, pady=8)
        sel_bar.pack(fill="x", padx=16, pady=(12, 0))
        tk.Label(sel_bar, text="Project / Built Model:", bg=sel_bar["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 9, "bold")).pack(side="left")
        self.project_combo = ttk.Combobox(sel_bar, textvariable=self.project_var, state="readonly", width=44)
        self.project_combo.pack(side="left", fill="x", expand=True, padx=(8, 6))
        self.project_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_project_selected())
        self.serve_btn = ttk.Button(sel_bar, text="Serve Model", style="Accent.TButton", command=self._toggle_serve_model)
        self.serve_btn.pack(side="left")
        attach_tooltip(self.serve_btn, "Starts a local inference server for the selected built model and sets the Endpoint automatically.")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=(8, 12))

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
        self.chat_box.tag_configure("loading", foreground=PALETTE["text_muted"], font=("Segoe UI", 9, "italic"))
        self._has_welcome = True
        self.chat_box.insert("end", "Welcome to Playground! Type a message below to chat with your local model, test Qwen3 /think mode, or run live MCP tools.\n", "muted")

        inp = tk.Frame(root, bg=PALETTE["bg_canvas"])
        inp.pack(fill="x")
        self.chat_entry = ttk.Entry(inp, textvariable=self.prompt_var)
        self.chat_entry.pack(side="left", fill="both", expand=True)
        self.chat_entry.bind("<Shift-Return>", lambda _e: "break")
        self.chat_entry.bind("<Return>", self._on_chat_return)
        ttk.Button(inp, text="Clear", style="Secondary.TButton", command=self._clear_chat).pack(side="left", padx=(8, 0))
        ttk.Button(inp, text="Send", style="Accent.TButton", command=self._send_chat).pack(side="left", padx=(6, 0))

    def _build_ab_tab(self) -> None:
        root = tk.Frame(self.tab_ab, bg=PALETTE["bg_canvas"], padx=14, pady=12)
        root.pack(fill="both", expand=True)

        bar = tk.Frame(root, bg=PALETTE["bg_canvas"])
        bar.pack(fill="x", pady=(0, 10))
        ttk.Entry(bar, textvariable=self.ab_prompt_var).pack(side="left", fill="both", expand=True)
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

    def _on_chat_return(self, event: Optional[tk.Event] = None) -> Optional[str]:
        if event is not None and isinstance(getattr(event, "state", 0), int) and (event.state & 0x1):
            return "break"
        self._send_chat()
        return "break"

    def _show_loading_indicator(self) -> None:
        self._hide_loading_indicator()
        self._loading_active = True
        self._loading_frame = 0
        self.chat_box.insert("end", self._LOADING_FRAMES[0], "loading")
        self.chat_box.see("end")
        self.perf_badge.configure(text="Generating...", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])
        self._loading_after_id = self.after(350, self._tick_loading_indicator)

    def _tick_loading_indicator(self) -> None:
        self._loading_after_id = None
        if not self._loading_active or not self.winfo_exists():
            return
        ranges = self.chat_box.tag_ranges("loading")
        if not ranges:
            self._loading_active = False
            return
        self._loading_frame = (self._loading_frame + 1) % len(self._LOADING_FRAMES)
        start = ranges[0]
        self.chat_box.delete(ranges[0], ranges[1])
        self.chat_box.insert(start, self._LOADING_FRAMES[self._loading_frame], "loading")
        self.chat_box.see("end")
        self._loading_after_id = self.after(350, self._tick_loading_indicator)

    def _hide_loading_indicator(self) -> None:
        self._loading_active = False
        if self._loading_after_id is not None:
            try:
                self.after_cancel(self._loading_after_id)
            except tk.TclError:
                pass
            self._loading_after_id = None
        try:
            ranges = self.chat_box.tag_ranges("loading")
            if ranges:
                self.chat_box.delete(ranges[0], ranges[1])
        except tk.TclError:
            pass

    def _clear_chat(self) -> None:
        self._hide_loading_indicator()
        self._messages.clear()
        self.chat_box.delete("1.0", "end")
        self._has_welcome = True
        self.chat_box.insert("end", "Welcome to Playground! Type a message below to chat with your local model, test Qwen3 /think mode, or run live MCP tools.\n", "muted")

    def _send_chat(self) -> None:
        text = self.prompt_var.get().strip()
        if not text:
            return
        if not self._ensure_serving_then(self._send_chat):
            return
        if getattr(self, "_has_welcome", False):
            self.chat_box.delete("1.0", "end")
            self._has_welcome = False
        self.prompt_var.set("")
        self._messages.append({"role": "user", "content": text})
        self.chat_box.insert("end", f"\nYou: {text}\n", "user")
        self._show_loading_indicator()

        use_mcp = self.use_mcp_var.get()
        ask_tools = self.ask_tools_var.get()
        thinking = self.think_var.get()
        base_url = self.url_var.get().strip()
        model = self.model_var.get().strip()
        messages = list(self._messages)

        def _work() -> ChatResponse:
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
                    ev = threading.Event()
                    res_box: List[bool] = [False]

                    def _ask() -> None:
                        try:
                            if self.winfo_exists():
                                res_box[0] = bool(
                                    messagebox.askyesno(
                                        "Confirm MCP Tool",
                                        f"Allow model to call '{name}' with {args}?",
                                        parent=self,
                                    )
                                )
                        except Exception:
                            res_box[0] = False
                        finally:
                            ev.set()

                    try:
                        self.after(0, _ask)
                        ev.wait(timeout=120.0)
                    except Exception:
                        return False
                    return res_box[0]

                return run_chat_turn(
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    thinking_mode=thinking,
                    mcp_clients=clients,
                    confirm_tool_cb=_confirm if ask_tools else None,
                    mock=self.state.mock_mode,
                )
            finally:
                for c in clients:
                    c.close()

        self._dispatch_async(
            _work,
            on_success=self._append_response,
            on_error=self._on_chat_error,
        )

    def _on_chat_error(self, msg: str) -> None:
        self._hide_loading_indicator()
        self.chat_box.insert("end", f"\n[Error] {msg}\n")
        self.chat_box.see("end")
        self.perf_badge.configure(text="Error", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])

    def _append_response(self, resp: ChatResponse) -> None:
        self._hide_loading_indicator()
        for ev in resp.tool_events:
            self.chat_box.insert("end", f"  [MCP Tool: {ev.name}({ev.arguments}) -> {len(ev.result)} chars]\n", "tool")
        self.chat_box.insert("end", f"Assistant: {resp.content}\n", "assistant")
        self.chat_box.see("end")
        self._messages.append({"role": "assistant", "content": resp.content})
        self.perf_badge.configure(text=f"{resp.tokens_per_sec} tok/s • TTFT {resp.ttft_ms}ms", bg=PALETTE["accent_soft"], fg=PALETTE["accent"])

    def _run_ab(self) -> None:
        if self._ab_running:
            return
        prompt = self.ab_prompt_var.get().strip()
        if not prompt:
            return
        if not self._ensure_serving_then(self._run_ab):
            return
        self._ab_running = True
        url = self.url_var.get().strip()
        teacher_id = self.state.project.base_model_id
        student_id = self.model_var.get().strip() or teacher_id
        mock = self.state.mock_mode
        self.ab_left.delete("1.0", "end")
        self.ab_left.insert("end", "Running Teacher...")
        self.ab_right.delete("1.0", "end")
        self.ab_right.insert("end", "Running Student...")

        def _worker() -> None:
            try:
                teacher = run_chat_turn(url, teacher_id, [{"role": "user", "content": prompt}], mock=mock)
                student = run_chat_turn(url, student_id, [{"role": "user", "content": prompt}], mock=mock)
                try:
                    self.after(0, lambda: self.winfo_exists() and self._apply_ab(teacher, student))
                except (tk.TclError, RuntimeError):
                    pass
            except Exception as exc:
                err = str(exc)
                def _on_err(m: str = err) -> None:
                    self._ab_running = False
                    if self.winfo_exists():
                        messagebox.showerror("A/B Compare Error", m)
                try:
                    self.after(0, _on_err)
                except (tk.TclError, RuntimeError):
                    self._ab_running = False

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_ab(self, teacher: ChatResponse, student: ChatResponse) -> None:
        self._ab_running = False
        if not self.winfo_exists():
            return
        self.ab_left.delete("1.0", "end")
        self.ab_left.insert("end", f"[{teacher.tokens_per_sec} tok/s]\n\n{teacher.content}")
        self.ab_right.delete("1.0", "end")
        self.ab_right.insert("end", f"[{student.tokens_per_sec} tok/s]\n\n{student.content}")

    def _run_eval(self) -> None:
        if self._eval_running:
            return
        if not self._ensure_serving_then(self._run_eval):
            return
        self._eval_running = True
        url = self.url_var.get().strip()
        teacher_id = self.state.project.base_model_id
        student_id = self.model_var.get().strip() or self.state.project.name
        val_path = self.state.project.val_dataset_path or None
        mock = self.state.mock_mode
        self.eval_md_box.delete("1.0", "end")
        self.eval_md_box.insert("end", "Running evaluation scorecard...")

        def _worker() -> None:
            try:
                report: EvalReport = run_evaluation(
                    teacher_model=teacher_id,
                    student_model=student_id,
                    val_jsonl_path=val_path,
                    teacher_url=url,
                    student_url=url,
                    mock=mock,
                )
                try:
                    self.after(0, lambda: self.winfo_exists() and self._apply_eval(report))
                except (tk.TclError, RuntimeError):
                    pass
            except Exception as exc:
                err = str(exc)
                def _on_err(m: str = err) -> None:
                    self._eval_running = False
                    if self.winfo_exists():
                        messagebox.showerror("Eval Error", m)
                try:
                    self.after(0, _on_err)
                except (tk.TclError, RuntimeError):
                    self._eval_running = False

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_eval(self, report: EvalReport) -> None:
        self._eval_running = False
        if not self.winfo_exists():
            return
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

    def _on_project_selected(self) -> None:
        choice = self._project_choices.get(self.project_var.get())
        if not choice:
            return
        kind = choice.get("kind")
        prev_model = self.model_var.get().strip()
        if kind == "project":
            item = choice["item"]
            pf = str(item.get("project_file") or "")
            try:
                if pf and Path(pf).exists():
                    self.state.load_project(pf)
                else:
                    proj = ProjectConfig(
                        name=str(item.get("name") or "Untitled"),
                        base_model_id=str(item.get("base_model_id") or "Qwen/Qwen3-4B"),
                        output_dir=str(item.get("output_dir") or ""),
                        goal_id=str(item.get("goal_id") or "teach_data"),
                        dataset_path=str(item.get("dataset_path") or ""),
                        quality_preset=str(item.get("quality_preset") or "max_quality"),
                        target_runtime=str(item.get("target_runtime") or "GGUF / Ollama"),
                    )
                    self.state.set_project(proj)
                self.model_var.set(self._resolve_student_model())
            except Exception as exc:
                messagebox.showerror("Load Failed", str(exc))
                return
        elif kind == "current":
            self.model_var.set(self._resolve_student_model())
        new_model = self.model_var.get().strip()
        if new_model != prev_model:
            if self.server_mgr.active_url:
                self._stop_serving()
            self._messages.clear()
            if hasattr(self, "chat_box") and self.chat_box.winfo_exists():
                self.chat_box.delete("1.0", "end")
                self.chat_box.insert("end", f"Switched model to {new_model}. Click 'Serve Model' or send a prompt to start.\n")

    def _dispatch_async(
        self,
        work_fn: Callable[[], Any],
        on_success: Callable[[Any], None],
        on_error: Callable[[str], None],
    ) -> None:
        """Run work_fn in a daemon thread and deliver the result on the Tk main thread."""
        result_q: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()

        def _worker() -> None:
            try:
                result_q.put(("ok", work_fn()))
            except Exception as exc:
                result_q.put(("err", str(exc)))

        def _poll() -> None:
            if not self.winfo_exists():
                return
            try:
                kind, payload = result_q.get_nowait()
            except queue.Empty:
                try:
                    self.after(20, _poll)
                except tk.TclError:
                    pass
                return
            if kind == "ok":
                on_success(payload)
            else:
                on_error(payload)

        threading.Thread(target=_worker, daemon=True).start()
        self.after(20, _poll)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            self.cleanup()

    def cleanup(self) -> None:
        for unsub in getattr(self, "_unsubs", []):
            try:
                unsub()
            except Exception:
                pass
        self._unsubs = []
        """Stop any running local inference server and cancel pending timers."""
        self._starting_server = False
        self._pending_submit_cb = None
        self._auto_submit_expired = False
        self._cancel_auto_submit_timer()
        self._hide_loading_indicator()
        self.server_mgr.stop()

    def _cancel_auto_submit_timer(self) -> None:
        if self._pending_submit_after_id is not None:
            try:
                self.after_cancel(self._pending_submit_after_id)
            except tk.TclError:
                pass
            self._pending_submit_after_id = None

    def _ensure_serving_then(self, callback: Callable[[], None]) -> bool:
        """Return True if already serving; otherwise prompt to start and auto-submit if started within 10s."""
        if self.server_mgr.active_url:
            return True
        if self._starting_server:
            if not self._auto_submit_expired and self._pending_submit_after_id is not None:
                self._pending_submit_cb = callback
            return False
        should_start = messagebox.askyesno(
            "Model Not Serving",
            "The selected project/model is not currently serving. Would you like to start it now?",
        )
        if not should_start:
            return False
        self._start_server(on_started_cb=callback, timeout_ms=self.AUTO_SUBMIT_TIMEOUT_MS)
        return False

    def _stop_serving(self) -> None:
        if self.server_mgr.active_url or self.server_mgr._active_driver is not None:
            self.server_mgr.stop()
            if self.winfo_exists():
                self.serve_btn.configure(state="normal", text="Serve Model")
                self.perf_badge.configure(text="Stopped", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])

    def _toggle_serve_model(self) -> None:
        if self.server_mgr.active_url:
            self._stop_serving()
            return
        self._start_server()

    def _start_server(
        self,
        on_started_cb: Optional[Callable[[], None]] = None,
        timeout_ms: Optional[int] = None,
    ) -> None:
        target = self.model_var.get().strip()
        backend = self.serving_var.get().strip() or "llama_server"
        if self.state.mock_mode:
            self.server_mgr.active_url = "http://127.0.0.1:8080/v1"
            self.url_var.set(self.server_mgr.active_url)
            self.serve_btn.configure(text="Stop Server")
            self.perf_badge.configure(text="Serving (Mock)", bg=PALETTE["success_soft"], fg=PALETTE["success"])
            if on_started_cb is not None:
                on_started_cb()
            return

        self._starting_server = True
        self._pending_submit_cb = on_started_cb
        self._auto_submit_expired = False
        self._cancel_auto_submit_timer()
        started_at = time.monotonic()

        if on_started_cb is not None and timeout_ms is not None and timeout_ms > 0:
            def _on_timeout() -> None:
                self._pending_submit_after_id = None
                self._auto_submit_expired = True
                self._pending_submit_cb = None
                if self._starting_server:
                    self.perf_badge.configure(
                        text="Starting server (auto-submit timed out)...",
                        bg=PALETTE["bg_card"],
                        fg=PALETTE["text_muted"],
                    )

            self._pending_submit_after_id = self.after(timeout_ms, _on_timeout)

        self.serve_btn.configure(state="disabled", text="Starting...")
        self.perf_badge.configure(text="Starting server...", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])

        def _work() -> tuple[str, float]:
            url = self.server_mgr.start_backend(backend, target)
            elapsed_ms = (time.monotonic() - started_at) * 1000.0
            return url, elapsed_ms

        self._dispatch_async(
            _work,
            on_success=lambda res: self._on_server_started(res[0], elapsed_ms=res[1], timeout_ms=timeout_ms),
            on_error=self._on_server_failed,
        )

    def _on_server_started(
        self,
        url: str,
        elapsed_ms: Optional[float] = None,
        timeout_ms: Optional[int] = None,
    ) -> None:
        self._starting_server = False
        self._cancel_auto_submit_timer()
        self.url_var.set(url)
        self.serve_btn.configure(state="normal", text="Stop Server")
        self.perf_badge.configure(text=f"Serving • {url}", bg=PALETTE["success_soft"], fg=PALETTE["success"])

        cb = self._pending_submit_cb
        expired = self._auto_submit_expired
        self._pending_submit_cb = None
        self._auto_submit_expired = False

        within_window = True
        if timeout_ms is not None and elapsed_ms is not None:
            within_window = elapsed_ms <= float(timeout_ms)

        if cb is not None and not expired and within_window:
            cb()

    def _on_server_failed(self, err: str) -> None:
        self._starting_server = False
        self._cancel_auto_submit_timer()
        self._pending_submit_cb = None
        self._auto_submit_expired = False
        self.serve_btn.configure(state="normal", text="Serve Model")
        self.perf_badge.configure(text="Start Failed", bg=PALETTE["bg_card"], fg=PALETTE["text_muted"])
        messagebox.showerror("Serve Failed", err)

    def refresh(self) -> None:
        if not self.winfo_exists():
            return
        self._project_choices.clear()
        labels: List[str] = []

        def _norm_path(raw: str) -> str:
            if not raw:
                return ""
            try:
                return str(Path(raw).resolve())
            except OSError:
                return raw

        cur_out = _norm_path(self.state.project.output_dir)
        cur_pf = _norm_path(self.state.project.project_file)
        cur_label = f"Current: {self.state.project.name} ({self.state.project.base_model_id})"
        self._project_choices[cur_label] = {"kind": "current"}
        labels.append(cur_label)

        for item in self.state.list_all_projects():
            item_out = _norm_path(str(item.get("output_dir") or ""))
            item_pf = _norm_path(str(item.get("project_file") or ""))
            if (cur_out and item_out == cur_out) or (cur_pf and item_pf == cur_pf):
                continue
            ggufs = item.get("gguf_files") or []
            suffix = Path(ggufs[0]).name if ggufs else (item.get("base_model_id") or Path(item.get("output_dir") or "").name)
            lbl = f"{item.get('name', 'Untitled')} ({suffix})" if suffix else str(item.get("name", "Untitled"))
            if lbl in self._project_choices:
                lbl = f"{lbl} — {Path(item.get('output_dir') or item.get('project_file') or '').name}"
            self._project_choices[lbl] = {"kind": "project", "item": item}
            labels.append(lbl)

        self.project_combo.configure(values=labels)
        project_key = f"{self.state.project.name}|{self.state.project.output_dir}|{self.state.project.base_model_id}"
        if project_key != self._last_project_key or not self.project_var.get():
            self._last_project_key = project_key
            self.project_var.set(cur_label)
            self.model_var.set(self._resolve_student_model())
