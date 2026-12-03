"""Entry point for SmallerLanguageModel (smallerlm)."""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from typing import List, Optional

from smallerlm.core.hardware import detect_hardware
from smallerlm.core.state import AppState
from smallerlm.ui.app_shell import AppShell


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="smallerlm",
        description="SmallerLanguageModel — Zero-Dependency Desktop GUI for Custom LLMs",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in simulation mode (zero downloads, mocked hardware & builds).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="",
        help="Optional path to a project.smallerlm.json file to open on launch.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    state = AppState(mock_mode=args.mock)
    state.set_hardware(detect_hardware(mock=args.mock))

    if args.project:
        state.load_project(args.project)

    root = tk.Tk()
    AppShell(root, state)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
