"""Cloud Accounts & LiteLLM API Providers View."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Tuple

from smallerlm.core.drivers import COMPUTE_FACTORY
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState
from smallerlm.ui.theme import PALETTE, CardFrame, ScrollableFrame, make_badge


LLM_PROVIDERS: Tuple[Tuple[str, str, str], ...] = (
    ("OPENAI_API_KEY", "OpenAI", "GPT-4o / GPT-4o-mini via LiteLLM"),
    ("ANTHROPIC_API_KEY", "Anthropic Claude", "Claude 3.5 Sonnet / Haiku via LiteLLM"),
    ("GEMINI_API_KEY", "Google Gemini", "Gemini 2.5 Flash / Pro via LiteLLM"),
    ("OPENROUTER_API_KEY", "OpenRouter", "100+ frontier & open models"),
)


def _discover_gpu_clouds() -> Tuple[Tuple[str, str, str], ...]:
    items = []
    for m in COMPUTE_FACTORY.manifests():
        for auth in m.auth_env_vars:
            items.append((auth["env_key"], auth["label"], auth["description"]))
    return tuple(items)


class CloudAccountsView(tk.Frame):
    def __init__(self, parent: tk.Misc, state: AppState) -> None:
        super().__init__(parent, bg=PALETTE["bg_canvas"])
        self.state = state
        self.secrets = SecretStore()
        self._entries: Dict[str, ttk.Entry] = {}
        self._badges: Dict[str, tk.Label] = {}
        self._build()

    def _build(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=12)

        tab_gpu = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        tab_llm = tk.Frame(nb, bg=PALETTE["bg_canvas"])
        nb.add(tab_gpu, text="GPU Compute Clouds")
        nb.add(tab_llm, text="LLM API Providers (LiteLLM)")

        self._build_section(tab_gpu, "Serverless GPU Compute Accounts", _discover_gpu_clouds())
        self._build_section(tab_llm, "Synthetic Data & Eval Judge API Keys", LLM_PROVIDERS)

    def _build_section(
        self,
        parent: tk.Frame,
        title: str,
        items: Tuple[Tuple[str, str, str], ...],
    ) -> None:
        scroll = ScrollableFrame(parent)
        scroll.pack(fill="both", expand=True)
        root = tk.Frame(scroll.inner, bg=PALETTE["bg_canvas"], padx=16, pady=14)
        root.pack(fill="both", expand=True)

        tk.Label(root, text=title, bg=PALETTE["bg_canvas"], fg=PALETTE["text_primary"], font=("Segoe UI", 13, "bold")).pack(anchor="w")
        tk.Label(root, text="Keys are stored locally in ~/.smallerlm/secrets.json (0600) and never written to shared recipes or dry-run scripts.", bg=PALETTE["bg_canvas"], fg=PALETTE["text_muted"]).pack(anchor="w", pady=(2, 12))

        for env_key, label, desc in items:
            card = CardFrame(root)
            card.pack(fill="x", pady=5)
            hdr = tk.Frame(card, bg=card["bg"])
            hdr.pack(fill="x")
            tk.Label(hdr, text=label, bg=card["bg"], fg=PALETTE["text_primary"], font=("Segoe UI", 10, "bold")).pack(side="left")
            is_set = bool(self.secrets.get(env_key))
            badge = make_badge(hdr, "Configured" if is_set else "Not Set", tone="success" if is_set else "neutral")
            badge.pack(side="right")
            self._badges[env_key] = badge

            tk.Label(card, text=desc, bg=card["bg"], fg=PALETTE["text_muted"], font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 6))
            row = tk.Frame(card, bg=card["bg"])
            row.pack(fill="x")
            ent = ttk.Entry(row, show="*")
            existing = self.secrets.get(env_key)
            if existing:
                ent.insert(0, existing)
            ent.pack(side="left", fill="x", expand=True)
            self._entries[env_key] = ent
            ttk.Button(row, text="Save", style="Accent.TButton", command=lambda k=env_key: self._save_key(k)).pack(side="left", padx=(8, 4))
            ttk.Button(row, text="Clear", style="Secondary.TButton", command=lambda k=env_key: self._clear_key(k)).pack(side="left")

    def _save_key(self, env_key: str) -> None:
        val = self._entries[env_key].get().strip()
        self.secrets.set(env_key, val)
        self._update_badge(env_key, bool(val))
        self.state.bus.publish("secrets_changed", env_key)
        messagebox.showinfo("Saved", f"Saved {env_key} to local SecretStore.")

    def _clear_key(self, env_key: str) -> None:
        if not messagebox.askyesno("Clear Secret", f"Delete saved key '{env_key}' from local SecretStore?", parent=self):
            return
        self.secrets.delete(env_key)
        self._entries[env_key].delete(0, "end")
        self._update_badge(env_key, False)
        self.state.bus.publish("secrets_changed", env_key)

    def _update_badge(self, env_key: str, active: bool) -> None:
        b = self._badges[env_key]
        b.configure(
            text="Configured" if active else "Not Set",
            bg=PALETTE["success_soft"] if active else PALETTE["bg_card"],
            fg=PALETTE["success"] if active else PALETTE["text_muted"],
        )

    def refresh(self) -> None:
        for k in self._badges:
            self._update_badge(k, bool(self.secrets.get(k)))
