"""GUI launcher entry point for PyInstaller standalone bundles."""

from __future__ import annotations

import sys

if "--run-builtin-mcp-search" in sys.argv:
    from smallerlm.core.mcp.builtin_search import main as mcp_main

    sys.exit(mcp_main())

from smallerlm.main import main_gui

if __name__ == "__main__":
    sys.exit(main_gui())
