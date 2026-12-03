"""Entry point for SmallerLanguageModel (smallerlm)."""

from __future__ import annotations

import argparse
import signal
import sys
import time
import tkinter as tk
from typing import List, Optional

from smallerlm.core.daemon.server import DaemonConfig, DaemonServer, resolve_daemon_auth
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.state import AppState
from smallerlm.ui.app_shell import AppShell


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="smallerlm",
        description="SmallerLanguageModel — Zero-Dependency Desktop GUI & Daemon for Custom LLMs",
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
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run headless HTTP/REST/MCP daemon server instead of the desktop GUI.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Daemon bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/remote runners).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Daemon listen port (default: 8765).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Optional API key for daemon HTTP/MCP APIs (or set SMALLERLM_DAEMON_API_KEY).",
    )
    parser.add_argument(
        "--require-api-key",
        action="store_true",
        help="Require API key authentication even when bound to localhost.",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable API key authentication even on non-loopback interfaces.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    state = AppState(mock_mode=args.mock)
    state.set_hardware(detect_hardware(mock=args.mock))

    if args.project:
        state.load_project(args.project)

    if args.daemon:
        req_flag: Optional[bool] = True if args.require_api_key else None
        enforce_auth, api_key, generated = resolve_daemon_auth(
            host=args.host,
            api_key=args.api_key,
            require_api_key=req_flag,
            no_auth=args.no_auth,
        )
        cfg = DaemonConfig(
            host=args.host,
            port=args.port,
            require_api_key=enforce_auth,
            api_key=api_key,
        )
        srv = DaemonServer(state, config=cfg, log_cb=lambda m: print(m, flush=True))
        url = srv.start()
        print(f"SmallerLanguageModel Daemon running at {url}", flush=True)
        print(f"  API Explorer : {url}/explorer", flush=True)
        print(f"  MCP Endpoint : {url}/mcp", flush=True)
        if enforce_auth:
            print(f"  API Key Auth : ENABLED (Bearer / X-API-Key)", flush=True)
            if generated:
                print(f"  Generated Key: {api_key} (saved to SecretStore)", flush=True)
        else:
            print("  API Key Auth : DISABLED", flush=True)

        stop_requested = False

        def _on_sig(_signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGINT, _on_sig)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_sig)

        try:
            while not stop_requested:
                time.sleep(0.25)
        finally:
            srv.stop()
        return 0

    root = tk.Tk()
    AppShell(root, state)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
