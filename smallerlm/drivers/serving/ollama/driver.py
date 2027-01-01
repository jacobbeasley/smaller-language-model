"""Ollama Serving Driver."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional
import urllib.request
import weakref

from smallerlm.core.drivers import BaseServingDriver
from smallerlm.core.env_manager import EnvManager


class Driver(BaseServingDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._env_mgr = EnvManager()
        self._log_cb: Optional[Callable[[str], None]] = None
        self._port: int = 11434
        self._detached: bool = False
        self_ref = weakref.ref(self)
        atexit.register(lambda ref=self_ref: (drv := ref()) is not None and not drv._detached and drv.stop())

    def _emit_log(self, msg: str) -> None:
        line = f"[ollama] {msg}"
        if self._log_cb:
            self._log_cb(line)
        print(line, file=sys.stderr, flush=True)

    def _tail_process(self, proc: subprocess.Popen[str]) -> None:
        def _reader() -> None:
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    stripped = line.rstrip()
                    if stripped:
                        self._emit_log(stripped)
            except Exception:
                pass

        threading.Thread(target=_reader, daemon=True).start()

    def _resolve_bin(self) -> Optional[str]:
        candidate = self._env_mgr.resolve_cli("", "ollama")
        if Path(candidate).exists():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
        win_default = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        return str(win_default) if win_default.exists() else None

    @staticmethod
    def _is_serving(port: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=1) as resp:
                return resp.status == 200
        except Exception:
            return False

    def detect(self) -> bool:
        return bool(self._resolve_bin()) or self._is_serving(self.manifest.default_port)

    def health_check(self) -> bool:
        return self._is_serving(self._port)

    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        p = port or self.manifest.default_port
        self._port = p
        self._log_cb = kwargs.get("log_cb")
        if not self._is_serving(p):
            self.stop()
            bin_path = self._resolve_bin() or self._env_mgr.ensure_binary("ollama")
            if not bin_path:
                raise RuntimeError("ollama could not be found or auto-installed.")
            env = os.environ.copy()
            env["OLLAMA_HOST"] = f"127.0.0.1:{p}"
            self._emit_log(f"Starting server on http://127.0.0.1:{p}...")
            self._proc = subprocess.Popen(
                [bin_path, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self._tail_process(self._proc)
            ready = False
            for _ in range(30):
                if isinstance(self._proc.poll(), int):
                    raise RuntimeError(f"ollama serve exited early with code {self._proc.returncode}.")
                if self._is_serving(p):
                    ready = True
                    break
                time.sleep(0.5)
            if not ready:
                self.stop()
                raise RuntimeError(f"ollama serve did not become ready on port {p} within 15s.")
            self._emit_log(f"Server ready at http://localhost:{p}/v1")
        else:
            self._emit_log(f"Using already-running server at http://localhost:{p}/v1")
        bin_path = self._resolve_bin()
        if bin_path and model_path_or_id:
            env = os.environ.copy()
            env["OLLAMA_HOST"] = f"127.0.0.1:{p}"
            mp = Path(model_path_or_id)
            local_gguf: Optional[Path] = None
            if mp.is_file() and mp.suffix.lower() == ".gguf":
                local_gguf = mp
            elif mp.is_dir():
                found_ggufs = sorted(g for g in mp.rglob("*.gguf") if "mmproj" not in g.name.lower())
                if found_ggufs:
                    local_gguf = found_ggufs[0]
            if local_gguf is not None:
                from smallerlm.core.inference.gguf_exporter import generate_ollama_modelfile

                modelfile = local_gguf.parent / "Modelfile"
                modelfile.write_text(generate_ollama_modelfile(local_gguf), encoding="utf-8")
                tag = re.sub(r"[^a-z0-9._-]+", "-", local_gguf.stem.lower()).strip("-") or "smallerlm-local"
                self._emit_log(f"Importing local GGUF into Ollama as '{tag}'...")
                subprocess.run(
                    [bin_path, "create", tag, "-f", str(modelfile)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    timeout=180,
                )
            elif kwargs.get("pull_if_missing", False):
                self._emit_log(f"Pulling model {model_path_or_id}...")
                subprocess.run([bin_path, "pull", model_path_or_id], env=env, stdin=subprocess.DEVNULL, check=False, timeout=120)
        return f"http://localhost:{p}/v1"

    def stop(self) -> None:
        if self._proc is not None:
            self._emit_log("Stopping server...")
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._emit_log("Server stopped.")
