"""Isolated environment manager — derives driver envs dynamically from manifest.json."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional

from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.state import get_app_home


@dataclass
class EnvSpec:
    name: str
    tier: str
    description: str
    packages: List[str]
    probe_import: str = ""
    cli_binary: str = ""
    docker_image: str = ""


_CORE_ENV_SPECS: Dict[str, EnvSpec] = {
    "env_datagen": EnvSpec(
        name="env_datagen",
        tier="Tier 2: Dataset Studio & Eval Judge",
        description="LiteLLM multi-provider client + PDF/DOCX extractors.",
        packages=["litellm", "pypdf", "python-docx"],
        probe_import="litellm",
    ),
}


def get_all_env_specs() -> Dict[str, EnvSpec]:
    """Combine core env specs with all env_* specs declared in driver manifests."""
    specs: Dict[str, EnvSpec] = dict(_CORE_ENV_SPECS)
    for factory in (COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY):
        for m in factory.manifests(include_mock=False):
            if m.env_name and m.env_packages:
                specs[m.env_name] = EnvSpec(
                    name=m.env_name,
                    tier=m.env_tier or f"Driver ({m.category})",
                    description=m.description or m.display_name,
                    packages=list(m.env_packages),
                    probe_import=m.probe_import,
                    cli_binary=m.cli_binary,
                    docker_image=m.docker_image,
                )
    return specs


class EnvManager:
    """Manages isolated Python venvs under ~/.smallerlm/envs/."""

    def __init__(self, envs_root: Optional[Path] = None) -> None:
        self.envs_root = envs_root or (get_app_home() / "envs")
        self.envs_root.mkdir(parents=True, exist_ok=True)

    def env_dir(self, env_name: str) -> Path:
        return self.envs_root / env_name

    def python_executable(self, env_name: str) -> Path:
        d = self.env_dir(env_name)
        if platform.system() == "Windows":
            return d / "Scripts" / "python.exe"
        return d / "bin" / "python"

    def bin_dir(self, env_name: str) -> Path:
        d = self.env_dir(env_name)
        return d / ("Scripts" if platform.system() == "Windows" else "bin")

    def probe_env(self, env_name: str) -> Dict[str, str]:
        specs = get_all_env_specs()
        spec = specs.get(env_name)
        py = self.python_executable(env_name)
        if py.exists():
            return {"env": env_name, "status": "installed", "python": str(py), "source": "isolated_venv"}
        if spec and spec.cli_binary and shutil.which(spec.cli_binary):
            return {
                "env": env_name,
                "status": "installed",
                "python": sys.executable,
                "source": f"system_cli ({shutil.which(spec.cli_binary)})",
            }
        return {"env": env_name, "status": "not_installed", "python": "", "source": "none"}

    def list_all_statuses(self) -> List[Dict[str, str]]:
        return [self.probe_env(name) for name in get_all_env_specs()]

    def create_and_install(
        self,
        env_name: str,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> bool:
        spec = get_all_env_specs().get(env_name)
        if not spec:
            raise ValueError(f"Unknown environment: {env_name}")
        target = self.env_dir(env_name)
        use_uv = bool(shutil.which("uv"))

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        log(f"[{env_name}] Creating isolated environment at {target}...")
        cmd_venv = ["uv", "venv", str(target)] if use_uv else [sys.executable, "-m", "venv", str(target)]
        proc = subprocess.run(cmd_venv, capture_output=True, text=True)
        if proc.returncode != 0:
            log(f"[{env_name}] venv creation failed: {proc.stderr}")
            return False

        py = str(self.python_executable(env_name))
        log(f"[{env_name}] Installing packages: {', '.join(spec.packages)}")
        cmd_pip = ["uv", "pip", "install", "--python", py, *spec.packages] if use_uv else [py, "-m", "pip", "install", *spec.packages]
        proc2 = subprocess.run(cmd_pip, capture_output=True, text=True)
        if proc2.returncode != 0:
            log(f"[{env_name}] Install failed: {proc2.stderr}")
            return False
        log(f"[{env_name}] Ready.")
        return True

    def resolve_cli(self, env_name: str, binary_name: str) -> str:
        bdir = self.bin_dir(env_name)
        for candidate in (bdir / binary_name, bdir / f"{binary_name}.exe"):
            if candidate.exists():
                return str(candidate)
        found = shutil.which(binary_name)
        return found or binary_name
