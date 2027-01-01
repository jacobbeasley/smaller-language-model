"""GUI launcher entry point for PyInstaller standalone bundles."""

from __future__ import annotations

import sys

from smallerlm.main import main_gui

if __name__ == "__main__":
    sys.exit(main_gui())
