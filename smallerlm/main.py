"""Entry point for SmallerLanguageModel (smallerlm)."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from smallerlm.cli import run_cli


def main(argv: Optional[List[str]] = None) -> int:
    """Primary CLI entry point (`smallerlm`). Use `smallerlm gui` for desktop UI."""
    return run_cli(argv)


def main_gui(argv: Optional[List[str]] = None) -> int:
    """Dedicated GUI entry point (`smallerlm-gui` and standalone desktop bundle)."""
    parser = argparse.ArgumentParser(
        prog="smallerlm-gui",
        description="SmallerLanguageModel Desktop GUI",
    )
    parser.add_argument("--mock", action="store_true", help="Run in simulation mode.")
    parser.add_argument("--project", type=str, default="", help="Optional project.smallerlm.json path.")
    args = parser.parse_args(argv)

    forward: List[str] = ["gui"]
    if args.mock:
        forward.append("--mock")
    if args.project:
        forward.extend(["--project", args.project])
    return run_cli(forward)


if __name__ == "__main__":
    sys.exit(main())
