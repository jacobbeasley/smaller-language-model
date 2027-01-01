"""Wizard Step 3: Compute, Quality Presets, Guardrails, Pre-Flight Check & Dry Run."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict

from smallerlm.core.daemon.registry import RemoteDaemonStore
from smallerlm.core.data_prep import ensure_sample_dataset
from smallerlm.core.drivers import COMPUTE_FACTORY
from smallerlm.core.router import build_pipeline_plan, get_adapter_registry
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, InfoHint, ScrollableFrame, attach_tooltip, make_badge


class StepReviewView(tk.Frame):
    def __init__(
        self,
        parent: tk.Misc,
        state: AppState,
        runner: PipelineRunner,
        on_start_build: Callable[[], None],
    ) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.runner = runner
        self.on_start_build = on_start_build

        self.preset_var = tk.StringVar(value=state.project.quality_preset)
        self.runtime_var = tk.StringVar(value=state.project.target_runtime)
        self.compute_mode_var = tk.StringVar(value=state.project.compute_mode)
        self.cloud_provider_var = tk.StringVar(value=state.project.compute_spec.provider)
        self.gpu_tier_var = tk.StringVar(value=state.project.compute_spec.gpu_tier)
        self.daemon_id_var = tk.StringVar(value=state.project.compute_spec.daemon_id)
        self.timeout_var = tk.IntVar(value=state.project.compute_spec.timeout_minutes)
        self.smoke_var = tk.BooleanVar(value=state.project.compute_spec.smoke_test)
        self._engines_open = False
        self._build()

    def _build(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=24, pady=18)
        root.pack(fill="both", expand=True)

        tk.Label(
            root,
            text="Compute, Quality & Pre-Flight Review",
            bg=PALETTE["bg_canvas"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")

        # Quality Presets + Target Runtime
        q_card = CardFrame(root)
        q_card.pack(fill="x", pady=(10, 6))
        qhdr = tk.Frame(q_card, bg=q_card["bg"])
        qhdr.pack(fill="x")
        tk.Label(qhdr, text="Quality Preset & Target Runtime", bg=q_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
        InfoHint(qhdr, "Quality Preset balances training speed vs. accuracy. Target Runtime picks the output format (e.g. GGUF / Ollama for local chat).").pack(side="left", padx=(4, 0))

        presets = self.state.defaults.get("quality_presets", [])
        prow = tk.Frame(q_card, bg=q_card["bg"])
        prow.pack(fill="x", pady=(8, 6))
        for p in presets:
            rb = tk.Radiobutton(
                prow,
                text=p["label"],
                variable=self.preset_var,
                value=p["id"],
                bg=q_card["bg"],
                fg=PALETTE["text_primary"],
                selectcolor=q_card["bg"],
                command=self._sync_to_state,
            )
            rb.pack(side="left", padx=(0, 14))

        rrow = tk.Frame(q_card, bg=q_card["bg"])
        rrow.pack(fill="x", pady=(4, 0))
        tk.Label(rrow, text="Target Runtime:", bg=q_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        rt_combo = ttk.Combobox(
            rrow,
            textvariable=self.runtime_var,
            values=self.state.defaults.get("target_runtimes", ["GGUF / Ollama"]),
            state="readonly",
            width=32,
        )
        rt_combo.pack(side="left", padx=(8, 0))
        rt_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_to_state())

        # Compute Selector
        c_card = CardFrame(root)
        c_card.pack(fill="x", pady=6)
        chdr = tk.Frame(c_card, bg=c_card["bg"])
        chdr.pack(fill="x")
        tk.Label(chdr, text="Where Should This Run?", bg=c_card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
        InfoHint(chdr, "Auto (Smart) picks your local GPU if big enough, or suggests Cloud GPU / Hybrid when needed.").pack(side="left", padx=(4, 0))

        crow = tk.Frame(c_card, bg=c_card["bg"])
        crow.pack(fill="x", pady=(6, 6))
        for val, lbl in (("auto", "Auto (Smart)"), ("local", "My Computer"), ("remote_daemon", "Remote Daemon"), ("cloud", "Cloud GPU"), ("hybrid", "Hybrid (CPU Local + Cloud GPU)")):
            tk.Radiobutton(
                crow,
                text=lbl,
                variable=self.compute_mode_var,
                value=val,
                bg=c_card["bg"],
                fg=PALETTE["text_primary"],
                selectcolor=c_card["bg"],
                command=self._sync_to_state,
            ).pack(side="left", padx=(0, 12))

        trow = tk.Frame(c_card, bg=c_card["bg"])
        trow.pack(fill="x", pady=(4, 4))
        self.prov_lbl = tk.Label(trow, text="Cloud Provider:", bg=c_card["bg"], fg=PALETTE["text_muted"])
        self.prov_lbl.pack(side="left")
        self.prov_combo = ttk.Combobox(
            trow,
            textvariable=self.cloud_provider_var,
            values=[m.id for m in COMPUTE_FACTORY.manifests()],
            state="readonly",
            width=16,
        )
        self.prov_combo.pack(side="left", padx=(6, 16))
        self.prov_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_to_state())

        self.tier_lbl = tk.Label(trow, text="GPU Tier:", bg=c_card["bg"], fg=PALETTE["text_muted"])
        self.tier_lbl.pack(side="left")
        self.tier_combo = ttk.Combobox(
            trow,
            textvariable=self.gpu_tier_var,
            values=["starter", "pro", "powerhouse"],
            state="readonly",
            width=12,
        )
        self.tier_combo.pack(side="left", padx=(6, 16))
        self.tier_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_to_state())

        self.daemon_lbl = tk.Label(trow, text="Target Daemon:", bg=c_card["bg"], fg=PALETTE["text_muted"])
        self.daemon_lbl.pack(side="left")
        self.daemon_combo = ttk.Combobox(
            trow,
            textvariable=self.daemon_id_var,
            values=[n.id for n in RemoteDaemonStore().list_nodes()],
            state="readonly",
            width=16,
        )
        self.daemon_combo.pack(side="left", padx=(6, 0))
        self.daemon_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_to_state())

        # Guardrails
        grow = tk.Frame(c_card, bg=c_card["bg"])
        grow.pack(fill="x", pady=(6, 0))
        tk.Label(grow, text="Safety Timeout (min):", bg=c_card["bg"], fg=PALETTE["text_muted"]).pack(side="left")
        timeout_sb = ttk.Spinbox(grow, from_=5, to=480, textvariable=self.timeout_var, width=6, command=self._sync_to_state)
        timeout_sb.pack(side="left", padx=(6, 16))
        timeout_sb.bind("<FocusOut>", lambda _e: self._sync_to_state())
        timeout_sb.bind("<Return>", lambda _e: self._sync_to_state())
        smoke_cb = tk.Checkbutton(
            grow,
            text="2-Minute Smoke Test (5 steps, verify pipeline before full run)",
            variable=self.smoke_var,
            bg=c_card["bg"],
            fg=PALETTE["text_primary"],
            selectcolor=c_card["bg"],
            command=self._sync_to_state,
        )
        smoke_cb.pack(side="left")
        attach_tooltip(smoke_cb, "Recommended for first runs: runs 5 fast steps to catch setup issues before committing to a full build.")

        # Collapsible Customize Engines Drawer
        self.eng_toggle_btn = ttk.Button(
            root,
            text="▸ Customize Engines (Advanced)",
            style="Secondary.TButton",
            command=self._toggle_engines,
        )
        self.eng_toggle_btn.pack(anchor="w", pady=(8, 4))
        self.engines_drawer = CardFrame(root)
        self._engine_combos: Dict[str, ttk.Combobox] = {}

        # Pre-Flight Check Panel
        self.preflight_card = CardFrame(root)
        self.preflight_card.pack(fill="x", pady=6)
        self.preflight_body = tk.Frame(self.preflight_card, bg=self.preflight_card["bg"])
        self.preflight_body.pack(fill="x")

        # Action Buttons
        actions = tk.Frame(root, bg=PALETTE["bg_canvas"])
        actions.pack(fill="x", pady=(14, 0))
        ttk.Button(
            actions,
            text="Export Scripts Only (Dry Run)",
            style="Secondary.TButton",
            command=self._export_dry_run,
        ).pack(side="left")
        ttk.Button(
            actions,
            text="Build My Model →",
            style="Accent.TButton",
            command=self._start_build,
        ).pack(side="right")

        self.refresh()

    def _toggle_engines(self) -> None:
        self._engines_open = not self._engines_open
        if self._engines_open:
            self.eng_toggle_btn.configure(text="▾ Customize Engines (Advanced)")
            self.engines_drawer.pack(fill="x", pady=(0, 6), before=self.preflight_card)
        else:
            self.eng_toggle_btn.configure(text="▸ Customize Engines (Advanced)")
            self.engines_drawer.pack_forget()

    def _sync_to_state(self) -> None:
        mode = self.compute_mode_var.get()
        is_cloud = mode in ("cloud", "hybrid")
        is_remote = mode == "remote_daemon" or self.cloud_provider_var.get() == "remote_daemon"
        combo_state = "readonly" if is_cloud else "disabled"
        self.prov_combo.configure(state=combo_state)
        self.tier_combo.configure(state=combo_state)
        node_ids = [n.id for n in RemoteDaemonStore().list_nodes()]
        self.daemon_combo.configure(values=node_ids, state="readonly" if is_remote else "disabled")
        spec = self.state.project.compute_spec
        spec.provider = "remote_daemon" if mode == "remote_daemon" else self.cloud_provider_var.get()
        spec.gpu_tier = self.gpu_tier_var.get()
        spec.daemon_id = self.daemon_id_var.get()
        spec.timeout_minutes = int(self.timeout_var.get() or 60)
        spec.smoke_test = bool(self.smoke_var.get())
        overrides = {k: cb.get() for k, cb in self._engine_combos.items() if cb.get()}
        self.state.update_project(
            quality_preset=self.preset_var.get(),
            target_runtime=self.runtime_var.get(),
            compute_mode=self.compute_mode_var.get(),
            compute_spec=spec,
            engine_overrides=overrides,
        )
        self._render_preflight()

    def _render_preflight(self) -> None:
        for w in self.preflight_body.winfo_children():
            w.destroy()
        for w in self.engines_drawer.winfo_children():
            w.destroy()
        self._engine_combos.clear()

        entry = self.state.get_model_entry(self.state.project.base_model_id)
        plan = build_pipeline_plan(self.state.project, self.state.hardware, entry)
        all_adapters = sorted(get_adapter_registry().keys())

        tk.Label(
            self.engines_drawer,
            text="Override auto-selected ML toolkit per stage:",
            bg=self.engines_drawer["bg"],
            fg=PALETTE["text_muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 6))
        for idx, ps in enumerate(plan.stages):
            row = tk.Frame(self.engines_drawer, bg=self.engines_drawer["bg"])
            row.pack(fill="x", pady=2)
            tk.Label(row, text=f"Stage {idx + 1}:", bg=row["bg"], fg=PALETTE["text_primary"], width=10, anchor="w").pack(side="left")
            cb = ttk.Combobox(row, values=all_adapters, state="readonly", width=20)
            cb.set(ps.adapter.name)
            cb.pack(side="left")
            cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_to_state())
            self._engine_combos[f"stage_{idx}"] = cb

        if "Jacob Beasley" in self.state.project.name or "sample_jacob_beasley.jsonl" in self.state.project.dataset_path:
            demo_hint = tk.Frame(self.preflight_body, bg=PALETTE["accent_soft"], padx=10, pady=8)
            demo_hint.pack(fill="x", pady=(0, 8))
            tk.Label(
                demo_hint,
                text="Jacob Beasley Career Quick Demo — Next Steps:",
                bg=PALETTE["accent_soft"],
                fg=PALETTE["accent"],
                font=("Segoe UI", 9, "bold"),
            ).pack(anchor="w")
            tk.Label(
                demo_hint,
                text="1. Click 'Build My Model →' below to train Qwen/Qwen3-0.6B on 56 career & advisory facts about Jacob Beasley.\n"
                "2. When complete, click 'Test in Playground' and use A/B Compare (Base vs. Fine-tuned) to ask:\n"
                "   • 'Who is Jacob Beasley?'  • 'What company did Jacob Beasley co-found and exit?'  • 'What open-source project does Jacob Beasley maintain?'",
                bg=PALETTE["accent_soft"],
                fg=PALETTE["text_primary"],
                font=("Segoe UI", 9),
                justify="left",
                wraplength=760,
            ).pack(anchor="w", pady=(2, 0))

        tk.Label(
            self.preflight_body,
            text=(
                f"Pre-Flight Plan  •  {len(plan.stages)} Stage(s)  •  Compute: {plan.compute_summary}"
                f"  •  Min VRAM: ~{plan.max_min_vram_gb:.1f} GB"
                f"  •  Est. Time: ~{plan.total_estimated_minutes}m"
                f"  •  Est. Cost: ${plan.total_estimated_cost_usd:.2f}"
            ),
            bg=self.preflight_body["bg"],
            fg=PALETTE["text_primary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        for ps in plan.stages:
            srow = tk.Frame(self.preflight_body, bg=self.preflight_body["bg"])
            srow.pack(fill="x", pady=3)
            make_badge(srow, ps.adapter.display_name, tone="accent").pack(side="left", padx=(0, 6))
            make_badge(srow, ps.provider.display_name, tone="neutral").pack(side="left", padx=(0, 6))
            if getattr(ps.adapter.manifest, "experimental", False) or getattr(ps.provider.manifest, "experimental", False):
                make_badge(srow, "EXPERIMENTAL", tone="warning").pack(side="left", padx=(0, 6))
            vram_txt = f"~{ps.bundle.min_vram_gb:.1f} GB VRAM" if ps.bundle.min_vram_gb > 0 else "CPU/RAM"
            tk.Label(
                srow,
                text=f"{ps.bundle.stage_name}  ({vram_txt}, ~{ps.bundle.estimated_minutes}m, ${ps.estimated_cost_usd:.2f})",
                bg=srow["bg"],
                fg=PALETTE["text_muted"],
            ).pack(side="left")

        for warn in plan.warnings:
            wframe = tk.Frame(self.preflight_body, bg=PALETTE["warning_soft"], padx=8, pady=4)
            wframe.pack(fill="x", pady=(6, 0))
            tk.Label(
                wframe,
                text=f"⚠ {warn}",
                bg=PALETTE["warning_soft"],
                fg=PALETTE["warning"],
                wraplength=600,
                justify="left",
            ).pack(side="left", fill="x", expand=True)
            if plan.recommended_gpu_tier and f"'{plan.recommended_gpu_tier}'" in warn:
                rec_tier = plan.recommended_gpu_tier
                ttk.Button(
                    wframe,
                    text=f"Switch to {rec_tier}",
                    style="Accent.TButton",
                    command=lambda t=rec_tier: self._apply_recommended_tier(t),
                ).pack(side="right", padx=(8, 0))

        if not self.state.project.dataset_path.strip() and self.state.project.goal_id in ("teach_data", "shrink_rebuild"):
            dwarn = tk.Frame(self.preflight_body, bg=PALETTE["warning_soft"], padx=8, pady=6)
            dwarn.pack(fill="x", pady=(6, 0))
            tk.Label(
                dwarn,
                text="⚠ No training dataset selected yet.",
                bg=PALETTE["warning_soft"],
                fg=PALETTE["warning"],
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left")
            ttk.Button(
                dwarn,
                text="Use Sample Dataset",
                style="Accent.TButton",
                command=self._apply_sample_dataset,
            ).pack(side="right")

    def _apply_sample_dataset(self) -> None:
        self.state.update_project(dataset_path=ensure_sample_dataset())
        self._render_preflight()

    def _apply_recommended_tier(self, tier: str) -> None:
        self.gpu_tier_var.set(tier)
        self._sync_to_state()

    def _export_dry_run(self) -> None:
        dest = filedialog.askdirectory(title="Select Dry-Run Script Export Folder")
        if not dest:
            return
        entry = self.state.get_model_entry(self.state.project.base_model_id)
        plan = build_pipeline_plan(self.state.project, self.state.hardware, entry)
        written = self.runner.export_dry_run(plan, Path(dest))
        messagebox.showinfo(
            "Dry Run Exported",
            f"Exported {len(written)} secret-free script/config files to:\n{dest}",
        )

    def commit(self) -> None:
        self._sync_to_state()

    def _start_build(self) -> None:
        if self.state.is_running:
            messagebox.showinfo("Build In Progress", "A build is already running. View progress on Step 4.", parent=self)
            self.state.set_wizard_step(4)
            return
        self._sync_to_state()
        proj = self.state.project
        if not self.state.mock_mode:
            if proj.goal_id == "teach_data" and not proj.dataset_path.strip():
                messagebox.showwarning(
                    "Dataset Required",
                    "Please select a training dataset (or click 'Use Sample Dataset') before starting a fine-tuning build.",
                    parent=self,
                )
                return
            if proj.compute_mode == "remote_daemon" and not proj.compute_spec.daemon_id and not proj.compute_spec.daemon_url:
                messagebox.showwarning(
                    "Remote Daemon Required",
                    "Please select a target Remote Daemon (or register one under Daemon & Remote Runners).",
                    parent=self,
                )
                return
        self.on_start_build()

    def refresh(self) -> None:
        self.preset_var.set(self.state.project.quality_preset)
        self.runtime_var.set(self.state.project.target_runtime)
        self.compute_mode_var.set(self.state.project.compute_mode)
        self.cloud_provider_var.set(self.state.project.compute_spec.provider)
        self.gpu_tier_var.set(self.state.project.compute_spec.gpu_tier)
        self.daemon_id_var.set(self.state.project.compute_spec.daemon_id)
        self.timeout_var.set(self.state.project.compute_spec.timeout_minutes)
        self.smoke_var.set(self.state.project.compute_spec.smoke_test)
        is_cloud = self.state.project.compute_mode in ("cloud", "hybrid")
        is_remote = self.state.project.compute_mode == "remote_daemon" or self.state.project.compute_spec.provider == "remote_daemon"
        combo_state = "readonly" if is_cloud else "disabled"
        self.prov_combo.configure(state=combo_state)
        self.tier_combo.configure(state=combo_state)
        node_ids = [n.id for n in RemoteDaemonStore().list_nodes()]
        self.daemon_combo.configure(values=node_ids, state="readonly" if is_remote else "disabled")
        if self.state.guided_mode:
            self.eng_toggle_btn.pack_forget()
            self.engines_drawer.pack_forget()
            self._engines_open = False
        elif not self.eng_toggle_btn.winfo_manager():
            self.eng_toggle_btn.pack(anchor="w", pady=(8, 4), before=self.preflight_card)
        self._render_preflight()
