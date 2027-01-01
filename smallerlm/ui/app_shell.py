"""Main Application Shell: Header, 8-Item Sidebar, Content Canvas, and Footer."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Tuple, Type
import webbrowser

from smallerlm.core.recipes_io import apply_recipe_to_project, import_recipe
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState
from smallerlm.ui.dialogs import show_help_dialog, show_settings_dialog
from smallerlm.ui.theme import PALETTE, CardFrame, apply_theme, attach_tooltip, make_badge, set_theme
from smallerlm.ui.wizard_container import WizardContainer


SIDEBAR_SECTIONS: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...] = (
    (
        "BUILD",
        (
            ("wizard", "New Project"),
            ("projects", "Projects"),
            ("dataset_studio", "Dataset Studio"),
            ("playground", "Playground / Eval"),
        ),
    ),
    (
        "TOOLS & MODELS",
        (
            ("mcp", "MCP Tools"),
            ("models_hf", "My Models & HF"),
        ),
    ),
    (
        "SYSTEM",
        (
            ("cloud", "Cloud Accounts"),
            ("daemon", "Daemon & API"),
            ("envs", "Environments"),
            ("launcher", "Tool Launcher"),
        ),
    ),
)


class _PlaceholderView(tk.Frame):
    def __init__(self, parent: tk.Misc, title: str, milestone: str) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"], padx=24, pady=24)
        card = CardFrame(self)
        card.pack(fill="x")
        tk.Label(card, text=title, bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(anchor="w")
        tk.Label(card, text=f"Scheduled for {milestone}.", bg=card["bg"], fg=PALETTE["text_muted"]).pack(anchor="w", pady=(6, 0))


class AppShell:
    def __init__(self, root: tk.Tk, state: AppState) -> None:
        self.root = root
        self.state = state
        self.runner = PipelineRunner(state)
        self.secrets = SecretStore()

        set_theme(state.theme)
        self.theme_info = apply_theme(root)
        app_cfg = state.defaults.get("app", {})
        init_w = int(app_cfg.get("min_width", 1140))
        init_h = int(app_cfg.get("min_height", 760))
        min_w = min(init_w, 960)
        min_h = min(init_h, 640)
        root.title("SmallerLanguageModel" + (" [Mock Mode]" if state.mock_mode else ""))
        root.minsize(min_w, min_h)
        root.geometry(f"{init_w}x{init_h}")

        def _safe_dispatch(fn: Any) -> None:
            try:
                if root.winfo_exists():
                    root.after(0, fn)
            except (tk.TclError, RuntimeError):
                pass

        state.bus.set_ui_dispatcher(_safe_dispatch)

        self._sidebar_buttons: Dict[str, tk.Button] = {}
        self._sidebar_bars: Dict[str, tk.Frame] = {}
        self._views: Dict[str, tk.Widget] = {}
        self._shell_frames: list[tk.Widget] = []

        self._build_shell()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        state.bus.subscribe("view_changed", lambda v: self.switch_view(str(v)))
        state.bus.subscribe("wizard_step_changed", lambda _s: self._update_footer_nav())
        state.bus.subscribe("settings_changed", lambda _p: self._on_settings_changed())
        state.bus.subscribe("secrets_changed", lambda _p: self._refresh_hf_badge_async())
        state.bus.subscribe("theme_changed", lambda _t: self._rebuild_shell())
        self.switch_view(self.state.active_view)

    def _on_close(self) -> None:
        if self.state.is_running:
            try:
                self.runner.stop()
            except Exception:
                pass
        for view in list(self._views.values()):
            if hasattr(view, "cleanup"):
                try:
                    view.cleanup()  # type: ignore[attr-defined]
                except Exception:
                    pass
        self._views.clear()
        self._shell_frames.clear()
        self._sidebar_buttons.clear()
        self._sidebar_bars.clear()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _build_shell(self) -> None:
        self._build_header()
        self._build_middle()
        self._build_footer()

    def _rebuild_shell(self) -> None:
        for view in list(self._views.values()):
            if hasattr(view, "cleanup"):
                try:
                    view.cleanup()
                except Exception:
                    pass
        for w in self._shell_frames:
            try:
                w.destroy()
            except tk.TclError:
                pass
        self._shell_frames.clear()
        self._views.clear()
        self._sidebar_buttons.clear()
        self._sidebar_bars.clear()
        set_theme(self.state.theme)
        self.theme_info = apply_theme(self.root)
        self._build_shell()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.switch_view(self.state.active_view)

    def _on_settings_changed(self) -> None:
        if hasattr(self, "mode_var"):
            self.mode_var.set("Guided" if self.state.guided_mode else "Advanced")
        self.root.title("SmallerLanguageModel" + (" [Mock Mode]" if self.state.mock_mode else ""))
        if hasattr(self, "mock_badge") and self.mock_badge.winfo_exists():
            if self.state.mock_mode:
                self.mock_badge.pack(side="left", padx=(8, 0), after=self._title_lbl)
            else:
                self.mock_badge.pack_forget()
        active = self._views.get(self.state.active_view)
        if active is not None and hasattr(active, "refresh"):
            active.refresh()  # type: ignore[attr-defined]

    def _refresh_hf_badge_async(self) -> None:
        import threading as _threading
        import weakref as _weakref

        if self.state.mock_mode:
            return
        shell_ref = _weakref.ref(self)
        secrets = self.secrets

        def _probe() -> None:
            try:
                st = secrets.probe_hf_auth()
            except Exception:
                st = {"status": "disconnected"}
            connected = st.get("status") == "connected"
            shell = shell_ref()
            if shell is None:
                return

            def _apply() -> None:
                sh = shell_ref()
                if sh is not None and hasattr(sh, "hf_badge") and sh.hf_badge.winfo_exists():
                    sh.hf_badge.configure(
                        text="HF ● Connected" if connected else "HF ○ Sign In",
                        bg=PALETTE["success_soft"] if connected else PALETTE["bg_card"],
                        fg=PALETTE["success"] if connected else PALETTE["text_muted"],
                    )

            try:
                if shell.root.winfo_exists():
                    shell.root.after(0, _apply)
            except (tk.TclError, RuntimeError):
                pass
            finally:
                shell = None

        _threading.Thread(target=_probe, daemon=True).start()

    def _build_header(self) -> None:
        hdr = tk.Frame(self.root, bg=PALETTE["bg_header"], padx=16, pady=10)
        hdr.pack(fill="x")
        sep = tk.Frame(self.root, bg=PALETTE["border"], height=1)
        sep.pack(fill="x")
        self._shell_frames.extend([hdr, sep])

        left = tk.Frame(hdr, bg=PALETTE["bg_header"])
        left.pack(side="left")
        self._title_lbl = tk.Label(
            left,
            text="SmallerLanguageModel",
            bg=PALETTE["bg_header"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 13, "bold"),
        )
        self._title_lbl.pack(side="left")
        self.mock_badge = make_badge(left, "MOCK MODE", tone="accent")
        if self.state.mock_mode:
            self.mock_badge.pack(side="left", padx=(8, 0))

        tk.Label(
            left,
            text="Mode:",
            bg=PALETTE["bg_header"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(14, 4))
        self.mode_var = tk.StringVar(value="Guided" if self.state.guided_mode else "Advanced")
        mode_cb = ttk.Combobox(left, textvariable=self.mode_var, values=["Guided", "Advanced"], state="readonly", width=10)
        mode_cb.pack(side="left")
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_combo())
        attach_tooltip(mode_cb, "Guided mode hides advanced engine knobs and shows plain-English hints. Advanced mode exposes every setting.")

        right = tk.Frame(hdr, bg=PALETTE["bg_header"])
        right.pack(side="right")

        hf_connected = bool(self.secrets.get("HF_TOKEN"))
        self.hf_badge = make_badge(
            right,
            "HF ● Connected" if hf_connected else "HF ○ Sign In",
            tone="success" if hf_connected else "neutral",
        )
        self.hf_badge.pack(side="left", padx=(0, 8))
        self.hf_badge.bind("<Button-1>", lambda _e: self.state.set_active_view("cloud"))
        attach_tooltip(self.hf_badge, "Click to manage your Hugging Face token and cloud GPU / LLM API keys.")
        if not hf_connected:
            self._refresh_hf_badge_async()

        import_btn = ttk.Button(right, text="Import Recipe", style="Secondary.TButton", command=self._import_recipe)
        import_btn.pack(side="left", padx=(0, 8))
        attach_tooltip(import_btn, "Load a shared .smallerlm.json recipe to pre-fill your model, goal, and settings.")

        settings_btn = ttk.Button(right, text="⚙ Settings", style="Secondary.TButton", command=lambda: show_settings_dialog(self.root, self.state))
        settings_btn.pack(side="left")
        attach_tooltip(settings_btn, "Change color theme, toggle Simulation Mode (--mock), or inspect detected hardware.")

    def _on_mode_combo(self) -> None:
        self.state.guided_mode = self.mode_var.get() == "Guided"
        self.state.save_settings()
        self.state.bus.publish("settings_changed", None)

    def _build_middle(self) -> None:
        mid = tk.Frame(self.root, bg=PALETTE["bg_canvas"])
        mid.pack(fill="both", expand=True)
        self._shell_frames.append(mid)

        sidebar = tk.Frame(mid, bg=PALETTE["bg_sidebar"], width=204, padx=10, pady=12)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(mid, bg=PALETTE["border"], width=1).pack(side="left", fill="y")

        for sec_idx, (sec_title, items) in enumerate(SIDEBAR_SECTIONS):
            tk.Label(
                sidebar,
                text=sec_title,
                bg=PALETTE["bg_sidebar"],
                fg=PALETTE["text_muted"],
                font=("Segoe UI", 8, "bold"),
                anchor="w",
                padx=8,
            ).pack(fill="x", pady=(10 if sec_idx > 0 else 2, 4))

            for view_id, label in items:
                row = tk.Frame(sidebar, bg=PALETTE["bg_sidebar"])
                row.pack(fill="x", pady=1)
                bar = tk.Frame(row, bg=PALETTE["bg_sidebar"], width=3)
                bar.pack(side="left", fill="y")
                btn = tk.Button(
                    row,
                    text=f" {label}",
                    anchor="w",
                    relief="flat",
                    bd=0,
                    padx=8,
                    pady=7,
                    font=("Segoe UI", 10),
                    bg=PALETTE["bg_sidebar"],
                    fg=PALETTE["text_primary"],
                    activebackground=PALETTE["accent_soft"],
                    activeforeground=PALETTE["accent"],
                    cursor="hand2",
                    command=lambda vid=view_id: self.state.set_active_view(vid),
                )
                btn.pack(side="left", fill="x", expand=True)
                self._sidebar_buttons[view_id] = btn
                self._sidebar_bars[view_id] = bar

        self.canvas_host = tk.Frame(mid, bg=PALETTE["bg_canvas"])
        self.canvas_host.pack(side="left", fill="both", expand=True)

    def _build_footer(self) -> None:
        sep = tk.Frame(self.root, bg=PALETTE["border"], height=1)
        sep.pack(fill="x")
        ftr = tk.Frame(self.root, bg=PALETTE["bg_canvas"], padx=16, pady=8)
        ftr.pack(fill="x")
        self._shell_frames.extend([sep, ftr])

        app_cfg = self.state.defaults.get("app", {})
        creator_url = app_cfg.get("creator_url", "https://github.com/jacobbeasley")
        byline = tk.Label(
            ftr,
            text="SmallerLanguageModel by Jacob Beasley",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        byline.pack(side="left")
        byline.bind("<Button-1>", lambda _e: webbrowser.open(creator_url))

        right = tk.Frame(ftr, bg=PALETTE["bg_canvas"])
        right.pack(side="right")
        self.help_btn = ttk.Button(right, text="? Help", style="Secondary.TButton", command=lambda: show_help_dialog(self.root, self.state))
        self.help_btn.pack(side="left")
        attach_tooltip(self.help_btn, "Show plain-English help tailored to the screen you are currently viewing.")
        self.back_btn = ttk.Button(right, text="← Back", style="Secondary.TButton", command=self._go_back)
        self.next_btn = ttk.Button(right, text="Next →", style="Accent.TButton", command=self._go_next)

    def _get_or_create_view(self, view_id: str) -> tk.Widget:
        if view_id in self._views:
            return self._views[view_id]

        view: tk.Widget
        if view_id == "wizard":
            view = WizardContainer(self.canvas_host, self.state, self.runner)
        else:
            view = self._load_optional_view(view_id)
        self._views[view_id] = view
        return view

    def _load_optional_view(self, view_id: str) -> tk.Widget:
        mapping: Dict[str, Tuple[str, str, str, str]] = {
            "projects": ("smallerlm.ui.view_projects", "ProjectsView", "Projects", "Projects"),
            "dataset_studio": ("smallerlm.ui.view_dataset_studio", "DatasetStudioView", "Dataset Studio", "Milestone 2"),
            "playground": ("smallerlm.ui.view_playground", "PlaygroundView", "Playground & Eval", "Milestone 4"),
            "mcp": ("smallerlm.ui.view_mcp", "MCPView", "MCP Tools", "Milestone 4"),
            "models_hf": ("smallerlm.ui.view_models_hf", "ModelsHFView", "My Models & Hugging Face", "Milestone 3"),
            "cloud": ("smallerlm.ui.view_cloud", "CloudAccountsView", "Cloud Accounts & API Keys", "Milestone 2/3"),
            "daemon": ("smallerlm.ui.view_daemon", "DaemonView", "Daemon, MCP API & Remote Runners", "Daemon"),
            "envs": ("smallerlm.ui.view_envs", "EnvironmentsView", "Environments", "Milestone 3"),
            "launcher": ("smallerlm.ui.view_launcher", "LauncherView", "Tool Launcher", "Milestone 5"),
        }
        mod_name, cls_name, title, milestone = mapping[view_id]
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls: Type[tk.Widget] = getattr(mod, cls_name)
            return cls(self.canvas_host, self.state)  # type: ignore[call-arg]
        except ImportError:
            return _PlaceholderView(self.canvas_host, title, milestone)

    def switch_view(self, view_id: str) -> None:
        self.state.active_view = view_id
        for vid, btn in self._sidebar_buttons.items():
            bar = self._sidebar_bars.get(vid)
            if vid == view_id:
                btn.configure(bg=PALETTE["accent_soft"], fg=PALETTE["accent"], font=("Segoe UI", 10, "bold"))
                if bar is not None:
                    bar.configure(bg=PALETTE["accent"])
            else:
                btn.configure(bg=PALETTE["bg_sidebar"], fg=PALETTE["text_primary"], font=("Segoe UI", 10))
                if bar is not None:
                    bar.configure(bg=PALETTE["bg_sidebar"])

        for vid, widget in self._views.items():
            if vid != view_id:
                widget.pack_forget()
        active_widget = self._get_or_create_view(view_id)
        active_widget.pack(fill="both", expand=True)
        if hasattr(active_widget, "refresh"):
            active_widget.refresh()  # type: ignore[attr-defined]
        self._update_footer_nav()

    def _update_footer_nav(self) -> None:
        is_wizard = self.state.active_view == "wizard"
        step = self.state.wizard_step
        if is_wizard:
            self.back_btn.pack(side="left", padx=(10, 6))
            self.next_btn.pack(side="left")
            self.back_btn.configure(state="normal" if step > 1 else "disabled")
            self.next_btn.configure(state="normal" if step < 4 else "disabled")
        else:
            self.back_btn.pack_forget()
            self.next_btn.pack_forget()

    def _go_back(self) -> None:
        if self.state.active_view == "wizard" and self.state.wizard_step > 1:
            self.state.set_wizard_step(self.state.wizard_step - 1)

    def _go_next(self) -> None:
        if self.state.active_view == "wizard" and self.state.wizard_step < 4:
            self.state.set_wizard_step(self.state.wizard_step + 1)

    def _import_recipe(self) -> None:
        path = filedialog.askopenfilename(
            title="Import .smallerlm.json Recipe",
            filetypes=[("SmallerLM Recipe", "*.smallerlm.json"), ("JSON", "*.json")],
        )
        if not path:
            return
        try:
            recipe = import_recipe(path)
            proj = apply_recipe_to_project(recipe, self.state.project)
            self.state.set_project(proj)
            self.state.set_active_view("wizard")
            self.state.set_wizard_step(2)
            messagebox.showinfo("Recipe Imported", f"Loaded recipe '{recipe.name}' ({recipe.base_model_id}).")
        except Exception as exc:
            messagebox.showerror("Import Failed", str(exc))
