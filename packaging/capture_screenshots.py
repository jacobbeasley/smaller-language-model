"""Automated pure-stdlib screenshot generator for SmallerLanguageModel docs."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import struct
import sys
import tkinter as tk
import zlib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smallerlm.core.hardware import detect_hardware
from smallerlm.core.state import AppState
from smallerlm.ui.app_shell import AppShell


def _encode_png(width: int, height: int, bgra_bytes: bytes) -> bytes:
    rows = []
    stride = width * 4
    for y in range(height):
        row = bgra_bytes[y * stride : (y + 1) * stride]
        rgba = bytearray(stride)
        rgba[0::4] = row[2::4]
        rgba[1::4] = row[1::4]
        rgba[2::4] = row[0::4]
        rgba[3::4] = b"\xff" * width
        rows.append(b"\x00" + bytes(rgba))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def capture_window(root: tk.Tk, out_path: Path) -> None:
    root.update_idletasks()
    root.update()
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w = max(1, rect.right - rect.left)
    h = max(1, rect.bottom - rect.top)

    hdc_win = user32.GetWindowDC(hwnd)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    old = gdi32.SelectObject(hdc_mem, hbmp)
    user32.PrintWindow(hwnd, hdc_mem, 2)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bmi.biCompression = 0

    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
    gdi32.SelectObject(hdc_mem, old)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(hwnd, hdc_win)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(_encode_png(w, h, buf.raw))
    print(f"Captured {w}x{h} -> {out_path}")


def main() -> int:
    out_dir = ROOT / "docs" / "images"
    state = AppState(mock_mode=True)
    state.theme = "light"
    state.project.output_dir = "~/.smallerlm/outputs/my_smallerlm"
    state.set_hardware(detect_hardware(mock=True))
    root = tk.Tk()
    shell = AppShell(root, state)
    root.geometry("1200x800+40+40")

    actions = [
        ("wizard", 1, "wizard_step1_goal.png"),
        ("wizard", 2, "wizard_step2_inputs.png"),
        ("wizard", 3, "wizard_step3_review.png"),
        ("wizard", 4, "wizard_step4_run.png"),
        ("dataset_studio", None, "dataset_studio.png"),
        ("playground", None, "playground_chat.png"),
        ("mcp", None, "mcp_tools.png"),
        ("models_hf", None, "models_hf.png"),
        ("cloud", None, "cloud_accounts.png"),
        ("envs", None, "environments.png"),
        ("launcher", None, "tool_launcher.png"),
    ]

    def run_next(idx: int = 0) -> None:
        if idx >= len(actions):
            (ROOT / "docs" / "screenshot.png").write_bytes((out_dir / "wizard_step1_goal.png").read_bytes())
            (ROOT / "docs" / "screenshot_step2.png").write_bytes((out_dir / "wizard_step2_inputs.png").read_bytes())
            root.destroy()
            return
        view_id, step, filename = actions[idx]
        shell.switch_view(view_id)
        if step is not None:
            state.set_wizard_step(step)
        root.after(140, lambda: (
            capture_window(root, out_dir / filename),
            root.after(40, lambda: run_next(idx + 1)),
        ))

    root.after(200, lambda: run_next(0))
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
