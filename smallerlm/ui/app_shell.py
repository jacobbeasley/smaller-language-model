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
from smallerlm.ui.theme import PALETTE, CardFrame, apply_theme, make_badge
from smallerlm.ui.wizard_container import WizardContainer


SIDEBAR_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("wizard", "New Project"),
    ("dataset_studio", "Dataset Studio"),
    ("playground", "Playground / Eval"),
    ("mcp", "MCP Tools"),
    ("models_hf", "My Models & HF"),
    ("cloud", "Cloud Accounts"),
    ("envs", "Environments"),
    ("launcher", "Tool Launcher"),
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

        self.theme_info = apply_theme(root)
        app_cfg = state.defaults.get("app", {})
        min_w = int(app_cfg.get("min_width", 1140))
        min_h = int(app_cfg.get("min_height", 760))
        root.title("SmallerLanguageModel" + (" [Mock Mode]" if state.mock_mode else ""))
        root.minsize(min_w, min_h)
        root.geometry(f"{min_w}x{min_h}")

        state.bus.set_ui_dispatcher(lambda fn: root.after(0, fn))

        self._sidebar_buttons: Dict[str, tk.Button] = {}
        self._views: Dict[str, tk.Widget] = {}

        self._build_header()
        self._build_middle()
        self._build_footer()

        state.bus.subscribe("view_changed", lambda v: self.switch_view(str(v)))
        state.bus.subscribe("wizard_step_changed", lambda _s: self._update_footer_nav())
        self.switch_view("wizard")

    def _build_header(self) -> None:
        hdr = tk.Frame(self.root, bg=PALETTE["bg_header"], padx=16, pady=10)
        hdr.pack(fill="x")
        tk.Frame(self.root, bg=PALETTE["border"], height=1).pack(fill="x")

        left = tk.Frame(hdr, bg=PALETTE["bg_header"])
        left.pack(side="left")
        tk.Label(
            left,
            text="SmallerLanguageModel",
            bg=PALETTE["bg_header"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")
        if self.state.mock_mode:
            make_badge(left, "MOCK MODE", tone="accent").pack(side="left", padx=(8, 0))

        self.mode_var = tk.StringVar(value="Guided")
        mode_cb = ttk.Combobox(left, textvariable=self.mode_var, values=["Guided", "Advanced"], state="readonly", width=10)
        mode_cb.pack(side="left", padx=(14, 0))
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: setattr(self.state, "guided_mode", self.mode_var.get() == "Guided"))

        right = tk.Frame(hdr, bg=PALETTE["bg_header"])
        right.pack(side="right")
        ttk.Button(right, text="Import Recipe", style="Secondary.TButton", command=self._import_recipe).pack(side="left", padx=(0, 8))

        hf_status = self.secrets.probe_hf_auth()
        hf_connected = hf_status.get("status") == "connected"
        self.hf_badge = make_badge(
            right,
            "HF ● Connected" if hf_connected else "HF ○ Sign In",
            tone="success" if hf_connected else "neutral",
        )
        self.hf_badge.pack(side="left", padx=(0, 8))
        self.hf_badge.bind("<Button-1>", lambda _e: self.state.set_active_view("cloud"))

        ttk.Button(right, text="⚙ Settings", style="Secondary.TButton", command=lambda: show_settings_dialog(self.root, self.state)).pack(side="left")

    def _build_middle(self) -> None:
        mid = tk.Frame(self.root, bg=PALETTE["bg_canvas"])
        mid.pack(fill="both", expand=True)

        sidebar = tk.Frame(mid, bg=PALETTE["bg_sidebar"], width=200, padx=10, pady=14)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(mid, bg=PALETTE["border"], width=1).pack(side="left", fill="y")

        for view_id, label in SIDEBAR_ITEMS:
            btn = tk.Button(
                sidebar,
                text=f"  {label}",
                anchor="w",
                relief="flat",
                bd=0,
                padx=10,
                pady=8,
                font=("Segoe UI", 10),
                bg=PALETTE["bg_sidebar"],
                fg=PALETTE["text_primary"],
                activebackground=PALETTE["accent_soft"],
                activeforeground=PALETTE["accent"],
                cursor="hand2",
                command=lambda vid=view_id: self.state.set_active_view(vid),
            )
            btn.pack(fill="x", pady=2)
            self._sidebar_buttons[view_id] = btn

        self.canvas_host = tk.Frame(mid, bg=PALETTE["bg_canvas"])
        self.canvas_host.pack(side="left", fill="both", expand=True)

    def _build_footer(self) -> None:
        tk.Frame(self.root, bg=PALETTE["border"], height=1).pack(fill="x")
        ftr = tk.Frame(self.root, bg=PALETTE["bg_canvas"], padx=16, pady=8)
        ftr.pack(fill="x")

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
        ttk.Button(right, text="? Help", style="Secondary.TButton", command=lambda: show_help_dialog(self.root, self.state)).pack(side="left", padx=(0, 10))
        self.back_btn = ttk.Button(right, text="← Back", style="Secondary.TButton", command=self._go_back)
        self.back_btn.pack(side="left", padx=(0, 6))
        self.next_btn = ttk.Button(right, text="Next →", style="Accent.TButton", command=self._go_next)
        self.next_btn.pack(side="left")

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
            "dataset_studio": ("smallerlm.ui.view_dataset_studio", "DatasetStudioView", "Dataset Studio", "Milestone 2"),
            "playground": ("smallerlm.ui.view_playground", "PlaygroundView", "Playground & Eval", "Milestone 4"),
            "mcp": ("smallerlm.ui.view_mcp", "MCPView", "MCP Tools", "Milestone 4"),
            "models_hf": ("smallerlm.ui.view_models_hf", "ModelsHFView", "My Models & Hugging Face", "Milestone 3"),
            "cloud": ("smallerlm.ui.view_cloud", "CloudAccountsView", "Cloud Accounts & API Keys", "Milestone 2/3"),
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
        for vid, btn in self._sidebar_buttons.items():
            if vid == view_id:
                btn.configure(bg=PALETTE["accent_soft"], fg=PALETTE["accent"], font=("Segoe UI", 10, "bold"))
            else:
                btn.configure(bg=PALETTE["bg_sidebar"], fg=PALETTE["text_primary"], font=("Segoe UI", 10))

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
        self.back_btn.configure(state="normal" if (is_wizard and step > 1) else "disabled")
        self.next_btn.configure(state="normal" if (is_wizard and step < 4) else "disabled")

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
