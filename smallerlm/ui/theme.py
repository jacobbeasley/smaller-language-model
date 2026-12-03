"""White / Black / Safety-Orange ttk theme, HiDPI scaling, and reusable widgets."""

from __future__ import annotations

import ctypes
import platform
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Callable, Optional

PALETTE = {
    "bg_canvas": "#FFFFFF",
    "bg_card": "#F7F8FA",
    "bg_sidebar": "#F7F8FA",
    "bg_header": "#FFFFFF",
    "bg_log": "#111111",
    "fg_log": "#E5E7EB",
    "text_primary": "#111111",
    "text_muted": "#525866",
    "border": "#E2E5EA",
    "accent": "#F97316",
    "accent_hover": "#EA580C",
    "accent_soft": "#FFF7ED",
    "success": "#16A34A",
    "success_soft": "#DCFCE7",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "danger": "#DC2626",
    "danger_soft": "#FEE2E2",
}


def enable_hidpi(root: tk.Tk) -> float:
    """Enable Windows DPI awareness and return effective Tk scaling factor."""
    if platform.system() == "Windows":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
    try:
        dpi = root.winfo_fpixels("1i")
        scale = max(1.0, round(dpi / 72.0, 2))
        if scale > 1.0:
            root.tk.call("tk", "scaling", scale)
        return scale
    except Exception:
        return 1.0


def pick_font_family(root: tk.Tk, candidates: tuple[str, ...], fallback: str) -> str:
    try:
        available = set(tkfont.families(root))
        for c in candidates:
            if c in available:
                return c
    except Exception:
        pass
    return fallback


def apply_theme(root: tk.Tk) -> dict[str, Any]:
    """Configure ttk styles and return font dictionary."""
    scale = enable_hidpi(root)
    sans = pick_font_family(root, ("Avenir Next", "Segoe UI", "Inter", "Helvetica"), "TkDefaultFont")
    mono = pick_font_family(root, ("Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono"), "TkFixedFont")

    fonts = {
        "title": (sans, 16, "bold"),
        "heading": (sans, 12, "bold"),
        "subheading": (sans, 10, "bold"),
        "body": (sans, 10),
        "small": (sans, 9),
        "mono": (mono, 9),
    }

    root.configure(bg=PALETTE["bg_canvas"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=PALETTE["bg_canvas"], foreground=PALETTE["text_primary"], font=fonts["body"])
    style.configure("TFrame", background=PALETTE["bg_canvas"])
    style.configure("Card.TFrame", background=PALETTE["bg_card"], relief="flat")
    style.configure("TLabel", background=PALETTE["bg_canvas"], foreground=PALETTE["text_primary"], font=fonts["body"])
    style.configure("Muted.TLabel", background=PALETTE["bg_canvas"], foreground=PALETTE["text_muted"], font=fonts["small"])
    style.configure("Card.TLabel", background=PALETTE["bg_card"], foreground=PALETTE["text_primary"], font=fonts["body"])
    style.configure("CardMuted.TLabel", background=PALETTE["bg_card"], foreground=PALETTE["text_muted"], font=fonts["small"])
    style.configure("Heading.TLabel", background=PALETTE["bg_canvas"], foreground=PALETTE["text_primary"], font=fonts["heading"])
    style.configure("Title.TLabel", background=PALETTE["bg_canvas"], foreground=PALETTE["text_primary"], font=fonts["title"])

    style.configure(
        "Accent.TButton",
        background=PALETTE["accent"],
        foreground="#FFFFFF",
        font=fonts["subheading"],
        borderwidth=0,
        padding=(14, 8),
    )
    style.map(
        "Accent.TButton",
        background=[("active", PALETTE["accent_hover"]), ("disabled", "#FDBA74")],
        foreground=[("disabled", "#FFFFFF")],
    )

    style.configure(
        "Secondary.TButton",
        background=PALETTE["bg_card"],
        foreground=PALETTE["text_primary"],
        font=fonts["body"],
        bordercolor=PALETTE["border"],
        borderwidth=1,
        padding=(12, 7),
    )
    style.map("Secondary.TButton", background=[("active", "#ECEEF2")])

    style.configure(
        "Danger.TButton",
        background=PALETTE["danger"],
        foreground="#FFFFFF",
        font=fonts["subheading"],
        borderwidth=0,
        padding=(12, 7),
    )

    style.configure(
        "TNotebook",
        background=PALETTE["bg_canvas"],
        borderwidth=0,
    )
    style.configure(
        "TNotebook.Tab",
        background=PALETTE["bg_card"],
        foreground=PALETTE["text_muted"],
        padding=(14, 7),
        font=fonts["subheading"],
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", PALETTE["bg_canvas"])],
        foreground=[("selected", PALETTE["accent"])],
    )

    style.configure(
        "Orange.Horizontal.TProgressbar",
        troughcolor=PALETTE["bg_card"],
        background=PALETTE["accent"],
        bordercolor=PALETTE["border"],
        thickness=8,
    )
    return {"fonts": fonts, "scale": scale}


class CardFrame(tk.Frame):
    """Subtle off-white card with 1px slate border."""

    def __init__(
        self,
        parent: tk.Misc,
        selected: bool = False,
        bg: Optional[str] = None,
        padx: int = 14,
        pady: int = 12,
        **kwargs: Any,
    ) -> None:
        fill = bg or (PALETTE["accent_soft"] if selected else PALETTE["bg_card"])
        border = PALETTE["accent"] if selected else PALETTE["border"]
        super().__init__(
            parent,
            bg=fill,
            highlightbackground=border,
            highlightthickness=2 if selected else 1,
            bd=0,
            padx=padx,
            pady=pady,
            **kwargs,
        )
        self._default_bg = fill

    def set_selected(self, selected: bool) -> None:
        fill = PALETTE["accent_soft"] if selected else PALETTE["bg_card"]
        border = PALETTE["accent"] if selected else PALETTE["border"]
        self.configure(bg=fill, highlightbackground=border, highlightthickness=2 if selected else 1)


class ScrollableFrame(tk.Frame):
    """Vertically scrollable canvas container."""

    def __init__(self, parent: tk.Misc, bg: str = PALETTE["bg_canvas"]) -> None:
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)

        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self._window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._window_id, width=e.width),
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind("<Enter>", lambda _e: self._bind_wheel(True))
        self.canvas.bind("<Leave>", lambda _e: self._bind_wheel(False))

    def _bind_wheel(self, bind: bool) -> None:
        if bind:
            self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        else:
            self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        delta = int(-1 * (event.delta / 120)) if event.delta else 0
        if delta:
            self.canvas.yview_scroll(delta, "units")


def make_badge(
    parent: tk.Misc,
    text: str,
    tone: str = "neutral",
) -> tk.Label:
    colors = {
        "neutral": (PALETTE["bg_card"], PALETTE["text_muted"]),
        "accent": (PALETTE["accent_soft"], PALETTE["accent"]),
        "success": (PALETTE["success_soft"], PALETTE["success"]),
        "warning": (PALETTE["warning_soft"], PALETTE["warning"]),
        "danger": (PALETTE["danger_soft"], PALETTE["danger"]),
    }
    bg, fg = colors.get(tone, colors["neutral"])
    return tk.Label(
        parent,
        text=text,
        bg=bg,
        fg=fg,
        font=("Segoe UI", 8, "bold"),
        padx=7,
        pady=2,
    )
