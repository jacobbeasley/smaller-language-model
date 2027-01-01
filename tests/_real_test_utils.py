"""Shared cleanup, disk-hygiene, and sandbox helpers for opt-in real tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Callable, Optional, Set
import urllib.request


TEMP_PREFIX = "smallerlm_realtest_"
OLLAMA_TEST_PREFIX = "smallerlm-test-"


def keep_artifacts() -> bool:
    return os.environ.get("KEEP_TEST_ARTIFACTS") == "1"


def hf_cache_dir() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def snapshot_hf_models() -> Set[str]:
    hub = hf_cache_dir()
    if not hub.exists():
        return set()
    return {p.name for p in hub.iterdir() if p.is_dir() and p.name.startswith("models--")}


def cleanup_new_hf_models(before: Set[str]) -> None:
    if keep_artifacts():
        return
    hub = hf_cache_dir()
    if not hub.exists():
        return
    for p in hub.iterdir():
        if p.is_dir() and p.name.startswith("models--") and p.name not in before:
            shutil.rmtree(p, ignore_errors=True)


def list_ollama_models() -> Set[str]:
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        return set()
    try:
        proc = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return set()
        names: Set[str] = set()
        for line in proc.stdout.splitlines()[1:]:
            parts = line.split()
            if parts:
                names.add(parts[0])
        return names
    except Exception:
        return set()


def remove_ollama_model(model_name: str) -> None:
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        return
    try:
        subprocess.run([ollama_bin, "rm", model_name], capture_output=True, text=True, timeout=15)
    except Exception:
        pass


def sweep_stale_test_artifacts() -> None:
    """Clean up orphaned temp dirs from prior interrupted runs."""
    if keep_artifacts():
        return
    tmp_root = Path(tempfile.gettempdir())
    if tmp_root.exists():
        for p in tmp_root.iterdir():
            if p.is_dir() and p.name.startswith(TEMP_PREFIX):
                shutil.rmtree(p, ignore_errors=True)


def require_free_disk_gb(min_gb: float = 5.0, skip_cb: Optional[Callable[[str], None]] = None) -> None:
    """Skip cleanly if free disk space on the temp/home drive is below min_gb."""
    free_gb = shutil.disk_usage(tempfile.gettempdir()).free / (1024**3)
    if free_gb < min_gb:
        msg = f"Insufficient free disk space ({free_gb:.1f} GB < {min_gb:.1f} GB required) for real test."
        if skip_cb is not None:
            skip_cb(msg)
        raise RuntimeError(msg)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_http(url: str, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


class RealTestSandbox:
    """Context manager providing a tagged temp dir and strict before/after artifact cleanup."""

    def __init__(self, name: str, env_mgr=None, min_disk_gb: float = 3.0, track_ollama: bool = False) -> None:
        self.name = name
        self.env_mgr = env_mgr
        self.min_disk_gb = min_disk_gb
        self.track_ollama = track_ollama
        self.path: Optional[Path] = None
        self._hf_before: Set[str] = set()
        self._envs_before: Set[str] = set()
        self._ollama_before: Set[str] = set()

    def __enter__(self) -> Path:
        self._hf_before = snapshot_hf_models()
        if self.track_ollama:
            self._ollama_before = list_ollama_models()
        if self.env_mgr is not None and self.env_mgr.envs_root.exists():
            self._envs_before = {p.name for p in self.env_mgr.envs_root.iterdir() if p.is_dir()}
        self.path = Path(tempfile.mkdtemp(prefix=f"{TEMP_PREFIX}{self.name}_"))
        return self.path

    def __exit__(self, *_args) -> None:
        if keep_artifacts():
            return
        if self.path is not None:
            sibling_gguf = self.path.parent / f"{self.path.name}_gguf"
            shutil.rmtree(sibling_gguf, ignore_errors=True)
            shutil.rmtree(self.path, ignore_errors=True)
        cleanup_new_hf_models(self._hf_before)
        if self.env_mgr is not None and self.env_mgr.envs_root.exists():
            for p in list(self.env_mgr.envs_root.iterdir()):
                if p.is_dir() and p.name not in self._envs_before:
                    shutil.rmtree(p, ignore_errors=True)
        if self.track_ollama:
            for name in list_ollama_models():
                if name not in self._ollama_before or name.startswith(OLLAMA_TEST_PREFIX):
                    remove_ollama_model(name)
