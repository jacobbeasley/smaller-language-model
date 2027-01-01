"""White / Black / Safety-Orange ttk theme, HiDPI scaling, and reusable widgets."""

from __future__ import annotations

import ctypes
import platform
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Callable, Dict, Optional

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "label": "Light (Safety Orange)",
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
        "accent_disabled": "#FDBA74",
        "on_accent": "#FFFFFF",
        "button_hover": "#ECEEF2",
        "input_bg": "#FFFFFF",
        "input_fg": "#111111",
        "select_bg": "#FFFFFF",
        "success": "#16A34A",
        "success_soft": "#DCFCE7",
        "warning": "#D97706",
        "warning_soft": "#FEF3C7",
        "danger": "#DC2626",
        "danger_soft": "#FEE2E2",
    },
    "dark": {
        "label": "Dark (Midnight Orange)",
        "bg_canvas": "#111318",
        "bg_card": "#1A1D24",
        "bg_sidebar": "#161920",
        "bg_header": "#161920",
        "bg_log": "#0B0D11",
        "fg_log": "#E5E7EB",
        "text_primary": "#F3F4F6",
        "text_muted": "#9CA3AF",
        "border": "#2A2F3A",
        "accent": "#F97316",
        "accent_hover": "#EA580C",
        "accent_soft": "#2E1E12",
        "accent_disabled": "#7C4A27",
        "on_accent": "#FFFFFF",
        "button_hover": "#252A34",
        "input_bg": "#0F1116",
        "input_fg": "#F3F4F6",
        "select_bg": "#1A1D24",
        "success": "#22C55E",
        "success_soft": "#142E1E",
        "warning": "#F59E0B",
        "warning_soft": "#2E2412",
        "danger": "#EF4444",
        "danger_soft": "#341616",
    },
    "slate": {
        "label": "Slate (Cool Blue)",
        "bg_canvas": "#0F172A",
        "bg_card": "#1E293B",
        "bg_sidebar": "#162032",
        "bg_header": "#162032",
        "bg_log": "#090E1A",
        "fg_log": "#E2E8F0",
        "text_primary": "#F1F5F9",
        "text_muted": "#94A3B8",
        "border": "#334155",
        "accent": "#38BDF8",
        "accent_hover": "#0EA5E9",
        "accent_soft": "#122B3F",
        "accent_disabled": "#1E4E68",
        "on_accent": "#0B1120",
        "button_hover": "#293548",
        "input_bg": "#0B1120",
        "input_fg": "#F1F5F9",
        "select_bg": "#1E293B",
        "success": "#34D399",
        "success_soft": "#102E27",
        "warning": "#FBBF24",
        "warning_soft": "#2E2614",
        "danger": "#F87171",
        "danger_soft": "#34191D",
    },
    "high_contrast": {
        "label": "High Contrast",
        "bg_canvas": "#000000",
        "bg_card": "#121212",
        "bg_sidebar": "#0A0A0A",
        "bg_header": "#0A0A0A",
        "bg_log": "#000000",
        "fg_log": "#FFFFFF",
        "text_primary": "#FFFFFF",
        "text_muted": "#D1D5DB",
        "border": "#FFFFFF",
        "accent": "#FF8C00",
        "accent_hover": "#FFA500",
        "accent_soft": "#2B1800",
        "accent_disabled": "#6E4200",
        "on_accent": "#000000",
        "button_hover": "#262626",
        "input_bg": "#000000",
        "input_fg": "#FFFFFF",
        "select_bg": "#121212",
        "success": "#4ADE80",
        "success_soft": "#052E16",
        "warning": "#FACC15",
        "warning_soft": "#2D2200",
        "danger": "#FF5555",
        "danger_soft": "#3B0A0A",
    },
}

PALETTE: Dict[str, str] = dict(THEMES["light"])
_ACTIVE_THEME_ID = "light"


def get_theme_id() -> str:
    return _ACTIVE_THEME_ID


def set_theme(theme_id: str) -> str:
    """Activate a named theme by updating PALETTE in place."""
    global _ACTIVE_THEME_ID
    resolved = theme_id if theme_id in THEMES else "light"
    _ACTIVE_THEME_ID = resolved
    PALETTE.clear()
    PALETTE.update(THEMES[resolved])
    return resolved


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
        foreground=PALETTE["on_accent"],
        font=fonts["subheading"],
        borderwidth=0,
        padding=(14, 8),
    )
    style.map(
        "Accent.TButton",
        background=[("active", PALETTE["accent_hover"]), ("disabled", PALETTE["accent_disabled"])],
        foreground=[("disabled", PALETTE["on_accent"])],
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
    style.map(
        "Secondary.TButton",
        background=[("active", PALETTE["button_hover"]), ("disabled", PALETTE["bg_card"])],
        foreground=[("disabled", PALETTE["text_muted"])],
    )

    style.configure(
        "Danger.TButton",
        background=PALETTE["danger"],
        foreground="#FFFFFF",
        font=fonts["subheading"],
        borderwidth=0,
        padding=(12, 7),
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", PALETTE["danger_soft"])],
        foreground=[("disabled", PALETTE["text_muted"])],
    )

    style.configure(
        "TCombobox",
        fieldbackground=PALETTE["input_bg"],
        background=PALETTE["bg_card"],
        foreground=PALETTE["input_fg"],
        arrowcolor=PALETTE["text_primary"],
        bordercolor=PALETTE["border"],
        lightcolor=PALETTE["border"],
        darkcolor=PALETTE["border"],
        padding=(6, 4),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", PALETTE["input_bg"]), ("disabled", PALETTE["bg_card"])],
        foreground=[("readonly", PALETTE["input_fg"]), ("disabled", PALETTE["text_muted"])],
        selectbackground=[("readonly", PALETTE["accent_soft"])],
        selectforeground=[("readonly", PALETTE["text_primary"])],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=PALETTE["input_bg"],
        background=PALETTE["bg_card"],
        foreground=PALETTE["input_fg"],
        arrowcolor=PALETTE["text_primary"],
        bordercolor=PALETTE["border"],
    )

    style.configure(
        "TEntry",
        fieldbackground=PALETTE["input_bg"],
        foreground=PALETTE["input_fg"],
        bordercolor=PALETTE["border"],
    )

    style.configure(
        "Vertical.TScrollbar",
        background=PALETTE["bg_card"],
        troughcolor=PALETTE["bg_canvas"],
        bordercolor=PALETTE["border"],
        arrowcolor=PALETTE["text_muted"],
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
        padding=[("selected", (14, 7))],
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
    """Vertically scrollable canvas container with auto-hiding scrollbar."""

    def __init__(self, parent: tk.Misc, bg: Optional[str] = None) -> None:
        fill = bg or PALETTE["bg_canvas"]
        super().__init__(parent, bg=fill)
        self.canvas = tk.Canvas(self, bg=fill, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=fill)
        self._scrollbar_visible = False

        self.inner.bind("<Configure>", self._on_inner_configure)
        self._window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)

        self.canvas.bind("<Enter>", lambda _e: self._bind_wheel(True))
        self.canvas.bind("<Leave>", lambda _e: self._bind_wheel(False))
        self.bind("<Destroy>", lambda _e: self._bind_wheel(False), add="+")

    def _on_inner_configure(self, _event: tk.Event) -> None:
        if not self.winfo_exists():
            return
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._sync_scrollbar()

    def _on_canvas_configure(self, event: tk.Event) -> None:
        if not self.winfo_exists():
            return
        self.canvas.itemconfigure(self._window_id, width=event.width)
        self._sync_scrollbar()

    def _sync_scrollbar(self) -> None:
        if not self.winfo_exists():
            return
        inner_h = self.inner.winfo_reqheight()
        canvas_h = self.canvas.winfo_height()
        needs_scroll = canvas_h > 1 and inner_h > canvas_h + 2
        if needs_scroll and not self._scrollbar_visible:
            self.scrollbar.pack(side="right", fill="y")
            self._scrollbar_visible = True
        elif not needs_scroll and self._scrollbar_visible:
            self.scrollbar.pack_forget()
            self.canvas.yview_moveto(0.0)
            self._scrollbar_visible = False

    def _bind_wheel(self, bind: bool) -> None:
        try:
            if bind:
                self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
                self.canvas.bind_all("<Button-4>", self._on_linux_wheel_up)
                self.canvas.bind_all("<Button-5>", self._on_linux_wheel_down)
            else:
                self.canvas.unbind_all("<MouseWheel>")
                self.canvas.unbind_all("<Button-4>")
                self.canvas.unbind_all("<Button-5>")
        except tk.TclError:
            pass

    def _is_nested_scrollable(self, widget: Any) -> bool:
        return isinstance(widget, (tk.Text, ttk.Treeview, tk.Listbox))

    def _on_mousewheel(self, event: tk.Event) -> None:
        if not self.winfo_exists() or not self._scrollbar_visible:
            return
        if self._is_nested_scrollable(event.widget):
            return
        raw_delta = getattr(event, "delta", 0) or 0
        if not raw_delta:
            return
        if abs(raw_delta) >= 120:
            delta = int(-1 * (raw_delta / 120))
        else:
            delta = -1 if raw_delta > 0 else 1
        if delta:
            self.canvas.yview_scroll(delta, "units")

    def _on_linux_wheel_up(self, event: tk.Event) -> None:
        if self.winfo_exists() and self._scrollbar_visible and not self._is_nested_scrollable(event.widget):
            self.canvas.yview_scroll(-1, "units")

    def _on_linux_wheel_down(self, event: tk.Event) -> None:
        if self.winfo_exists() and self._scrollbar_visible and not self._is_nested_scrollable(event.widget):
            self.canvas.yview_scroll(1, "units")


def safe_after(widget: tk.Misc, delay_ms: int, fn: Callable[[], None]) -> None:
    """Schedule a Tk callback safely, ignoring callbacks if the widget has been destroyed."""
    def _wrapped() -> None:
        try:
            if widget.winfo_exists():
                fn()
        except (tk.TclError, RuntimeError):
            pass

    try:
        if widget.winfo_exists():
            widget.after(delay_ms, _wrapped)
    except (tk.TclError, RuntimeError):
        pass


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


class ToolTip:
    """Lightweight themed hover tooltip using stdlib tkinter only."""

    def __init__(self, widget: tk.Misc, text: str, delay_ms: int = 400) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: Optional[str] = None
        self._tip_win: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event: Optional[tk.Event] = None) -> None:
        self._cancel()
        if self.text:
            self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        if self._tip_win is not None:
            return
        try:
            x = self.widget.winfo_rootx() + 14
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except tk.TclError:
            return
        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        win.wm_geometry(f"+{x}+{y}")
        frame = tk.Frame(
            win,
            bg=PALETTE["bg_log"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=9,
            pady=6,
        )
        frame.pack()
        tk.Label(
            frame,
            text=self.text,
            bg=PALETTE["bg_log"],
            fg=PALETTE["fg_log"],
            font=("Segoe UI", 9),
            wraplength=300,
            justify="left",
        ).pack()
        self._tip_win = win

    def _hide(self, _event: Optional[tk.Event] = None) -> None:
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None


def attach_tooltip(widget: tk.Misc, text: str, delay_ms: int = 400) -> ToolTip:
    """Attach a themed hover tooltip to any tkinter/ttk widget."""
    return ToolTip(widget, text, delay_ms=delay_ms)


def InfoHint(parent: tk.Misc, text: str, bg: Optional[str] = None) -> tk.Label:
    """Compact info icon badge that reveals a plain-English tooltip on hover."""
    lbl = tk.Label(
        parent,
        text="ⓘ",
        bg=bg or parent["bg"],
        fg=PALETTE["accent"],
        font=("Segoe UI", 9, "bold"),
        cursor="question_arrow",
        padx=3,
    )
    attach_tooltip(lbl, text, delay_ms=200)
    return lbl
