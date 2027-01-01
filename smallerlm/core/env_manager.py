"""Isolated environment & binary manager — derives driver envs dynamically from manifest.json."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from typing import Any, Callable, Dict, List, Optional
import urllib.request
import zipfile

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


_CUDA_WHEEL_TAGS = (
    ((13, 2), "cu132"),
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
)


def detect_cuda_index_url() -> Optional[str]:
    """Return PyTorch CUDA wheel index URL if an NVIDIA GPU is detected, or None for CPU."""
    override = os.environ.get("SMALLERLM_CUDA_INDEX_URL", "").strip()
    if override:
        return None if override.lower() == "cpu" else override

    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return None
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", proc.stdout)
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
            for min_ver, tag in _CUDA_WHEEL_TAGS:
                if (major, minor) >= min_ver:
                    return f"https://download.pytorch.org/whl/{tag}"
        return "https://download.pytorch.org/whl/cu124"
    except Exception:
        return None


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
    """Manages isolated Python venvs under ~/.smallerlm/envs/ and binaries under ~/.smallerlm/bin/."""

    def __init__(self, envs_root: Optional[Path] = None) -> None:
        self.envs_root = envs_root or (get_app_home() / "envs")
        self.envs_root.mkdir(parents=True, exist_ok=True)
        self.bin_root = self.envs_root.parent / "bin"
        self.bin_root.mkdir(parents=True, exist_ok=True)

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

    def _find_in_dir(self, directory: Path, binary_name: str) -> Optional[str]:
        for candidate in (directory / binary_name, directory / f"{binary_name}.exe"):
            if candidate.exists():
                return str(candidate)
        return None

    def probe_env(self, env_name: str) -> Dict[str, Any]:
        specs = get_all_env_specs()
        spec = specs.get(env_name)
        py = self.python_executable(env_name)
        if py.exists():
            return {
                "env": env_name,
                "status": "installed",
                "installed": True,
                "python": str(py),
                "source": "isolated_venv",
            }
        if spec and spec.cli_binary:
            found = self._find_in_dir(self.bin_root, spec.cli_binary) or shutil.which(spec.cli_binary)
            if found:
                return {
                    "env": env_name,
                    "status": "installed",
                    "installed": True,
                    "python": sys.executable,
                    "source": f"system_cli ({found})",
                }
        return {"env": env_name, "status": "not_installed", "installed": False, "python": "", "source": "none"}

    def list_all_statuses(self) -> List[Dict[str, Any]]:
        return [self.probe_env(name) for name in get_all_env_specs()]

    def uninstall_env(self, env_name: str) -> Dict[str, Any]:
        """Safely remove an isolated environment directory under envs_root."""
        if not env_name or any(sep in env_name for sep in ("/", "\\", "..")):
            return {"ok": False, "env": env_name, "removed": False, "error": "Invalid environment name."}
        root = self.envs_root.resolve()
        target = (self.envs_root / env_name).resolve()
        if not target.is_relative_to(root) or target == root:
            return {"ok": False, "env": env_name, "removed": False, "error": "Invalid environment path."}
        if env_name not in get_all_env_specs() and not target.exists():
            return {"ok": False, "env": env_name, "removed": False, "error": f"Unknown environment '{env_name}'."}
        if not target.exists():
            return {"ok": True, "env": env_name, "removed": False}
        shutil.rmtree(target)
        return {"ok": True, "env": env_name, "removed": True}

    @staticmethod
    def _needs_torch(spec: EnvSpec) -> bool:
        return (
            "torch" in spec.packages
            or spec.tier.startswith("Tier 5")
            or spec.name == "env_vllm"
        )

    @staticmethod
    def _run_logged(cmd: List[str], log: Callable[[str], None]) -> bool:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                stripped = line.rstrip()
                if stripped:
                    log(stripped)
            return proc.wait() == 0
        finally:
            if proc.stdout is not None:
                proc.stdout.close()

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
        if not self._run_logged(cmd_venv, log):
            log(f"[{env_name}] venv creation failed.")
            return False

        py = str(self.python_executable(env_name))
        remaining_packages = list(spec.packages)
        cuda_url = detect_cuda_index_url() if self._needs_torch(spec) else None
        if self._needs_torch(spec):
            torch_pkgs = ["torch", "torchvision", "torchaudio"]
            torch_cmd = (
                ["uv", "pip", "install", "--python", py, *torch_pkgs]
                if use_uv
                else [py, "-m", "pip", "install", *torch_pkgs]
            )
            if cuda_url:
                log(f"[{env_name}] Installing CUDA PyTorch from {cuda_url}...")
                torch_cmd.extend(["--index-url", cuda_url])
            else:
                log(f"[{env_name}] Installing CPU PyTorch...")
            if not self._run_logged(torch_cmd, log):
                log(f"[{env_name}] PyTorch install failed.")
                return False
            remaining_packages = [p for p in remaining_packages if p not in {"torch", "torchvision", "torchaudio"}]

        if remaining_packages:
            log(f"[{env_name}] Installing packages: {', '.join(remaining_packages)}")
            if use_uv:
                cmd_pip = ["uv", "pip", "install", "--python", py, *remaining_packages]
                if cuda_url:
                    cmd_pip.extend(["--extra-index-url", cuda_url, "--index-strategy", "unsafe-best-match"])
            else:
                cmd_pip = [py, "-m", "pip", "install", *remaining_packages]
                if cuda_url:
                    cmd_pip.extend(["--extra-index-url", cuda_url])
            if not self._run_logged(cmd_pip, log):
                log(f"[{env_name}] Package install failed.")
                return False
        if cuda_url:
            verify_cmd = [py, "-c", "import torch; assert torch.version.cuda, 'CPU-only torch installed'"]
            if not self._run_logged(verify_cmd, log):
                log(f"[{env_name}] CUDA PyTorch verification failed (a dependency may have overwritten torch with a CPU wheel).")
                return False
        log(f"[{env_name}] Ready.")
        return True

    def ensure_installed(
        self,
        env_name: str,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Return True if env_name is installed, auto-installing it unless opted out."""
        if not env_name:
            return True
        if env_name not in get_all_env_specs():
            return False
        if self.probe_env(env_name)["status"] == "installed":
            return True
        if os.environ.get("SMALLERLM_NO_AUTO_INSTALL") == "1":
            return False
        return self.create_and_install(env_name, log_cb=log_cb)

    def resolve_cli(self, env_name: str, binary_name: str) -> str:
        if env_name:
            in_env = self._find_in_dir(self.bin_dir(env_name), binary_name)
            if in_env:
                return in_env
        in_bin = self._find_in_dir(self.bin_root, binary_name)
        if in_bin:
            return in_bin
        found = shutil.which(binary_name)
        return found or binary_name

    @staticmethod
    def _http_get_bytes(url: str, timeout: int = 120) -> bytes:
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if curl_bin:
            proc = subprocess.run(
                [curl_bin, "-fsSL", "-H", "User-Agent: smallerlm", url],
                capture_output=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return proc.stdout
        req = urllib.request.Request(url, headers={"User-Agent": "smallerlm"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def _download_and_extract(self, asset: Dict[str, object], log: Callable[[str], None]) -> None:
        archive_path = self.bin_root / Path(str(asset["name"])).name
        dest_root = self.bin_root.resolve()
        log(f"[llama-server] Downloading {asset['name']}...")
        try:
            curl_bin = shutil.which("curl.exe") or shutil.which("curl")
            if curl_bin:
                subprocess.run(
                    [curl_bin, "-fsSL", "-H", "User-Agent: smallerlm", "-o", str(archive_path), str(asset["browser_download_url"])],
                    check=True,
                    timeout=300,
                )
            else:
                archive_path.write_bytes(self._http_get_bytes(str(asset["browser_download_url"]), timeout=300))

            if archive_path.suffix == ".zip":
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        target = (dest_root / info.filename).resolve()
                        if not target.is_relative_to(dest_root):
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            else:
                with tarfile.open(archive_path, "r:gz") as tf:
                    for member in tf.getmembers():
                        if not member.isfile() or member.issym() or member.islnk():
                            continue
                        target = (dest_root / member.name).resolve()
                        if not target.is_relative_to(dest_root):
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with open(target, "wb") as dst:
                                shutil.copyfileobj(extracted, dst)
        finally:
            archive_path.unlink(missing_ok=True)

    def _download_llama_server(self, log: Callable[[str], None]) -> Optional[str]:
        """Download portable llama.cpp release archive containing llama-server into ~/.smallerlm/bin/."""
        system = platform.system()
        machine = platform.machine().lower()
        has_cuda = detect_cuda_index_url() is not None
        log("[llama-server] Fetching recent llama.cpp releases from GitHub...")
        releases = json.loads(
            self._http_get_bytes("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", timeout=30).decode("utf-8")
        )
        if isinstance(releases, dict):
            releases = [releases]

        patterns: List[str] = []
        if system == "Windows":
            if has_cuda:
                patterns.extend(["bin-win-cuda-12.4-x64.zip", "bin-win-cuda-cu12.4-x64.zip"])
            patterns.extend(["bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip"])
        elif system == "Darwin":
            patterns.append("bin-macos-arm64.tar.gz" if "arm" in machine or "aarch64" in machine else "bin-macos-x64.tar.gz")
        else:
            patterns.append("bin-ubuntu-x64.tar.gz")

        chosen = None
        chosen_release_assets: List[Dict[str, object]] = []
        for rel in releases:
            assets = rel.get("assets", [])
            for pat in patterns:
                for asset in assets:
                    name = str(asset.get("name", ""))
                    if pat in name and "cudart-llama-bin" not in name:
                        chosen = asset
                        chosen_release_assets = assets
                        break
                if chosen:
                    break
            if chosen:
                break
        if not chosen:
            log("[llama-server] Could not find a matching prebuilt llama.cpp release asset.")
            return None

        self._download_and_extract(chosen, log)
        if system == "Windows" and "cuda-12.4" in str(chosen.get("name", "")):
            for asset in chosen_release_assets:
                if "cudart-llama-bin-win-cuda-12.4-x64.zip" in str(asset.get("name", "")):
                    self._download_and_extract(asset, log)
                    break

        # Flatten nested bin/ directory if extracted inside a subfolder
        for exe_name in ("llama-server", "llama-server.exe"):
            for match in self.bin_root.rglob(exe_name):
                if match.parent != self.bin_root:
                    for item in match.parent.iterdir():
                        dest = self.bin_root / item.name
                        if item.is_file() and not dest.exists():
                            shutil.move(str(item), str(dest))
                target = self.bin_root / exe_name
                if target.exists() and system != "Windows":
                    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                if target.exists():
                    return str(target)
        return self._find_in_dir(self.bin_root, "llama-server")

    def _install_ollama(self, log: Callable[[str], None]) -> Optional[str]:
        """Install ollama CLI via OS package manager or official installer."""
        system = platform.system()
        if system == "Windows" and shutil.which("winget"):
            log("[ollama] Installing Ollama via winget...")
            self._run_logged(
                ["winget", "install", "-e", "--id", "Ollama.Ollama", "--accept-package-agreements", "--accept-source-agreements"],
                log,
            )
            local_ollama = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
            if local_ollama.exists():
                return str(local_ollama)
        elif system == "Darwin" and shutil.which("brew"):
            log("[ollama] Installing Ollama via Homebrew...")
            self._run_logged(["brew", "install", "ollama"], log)
        elif system == "Linux" and shutil.which("curl"):
            log("[ollama] Installing Ollama via official install script...")
            self._run_logged(["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"], log)
        return shutil.which("ollama")

    def ensure_binary(
        self,
        binary_name: str,
        env_name: str = "",
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> Optional[str]:
        """Resolve a CLI binary from env/bin_root/PATH, or auto-provision it when missing."""
        resolved = self.resolve_cli(env_name, binary_name)
        if Path(resolved).exists() or shutil.which(resolved):
            return shutil.which(resolved) or resolved
        if env_name and env_name in get_all_env_specs():
            if self.ensure_installed(env_name, log_cb=log_cb):
                resolved = self.resolve_cli(env_name, binary_name)
                if Path(resolved).exists() or shutil.which(resolved):
                    return shutil.which(resolved) or resolved
        if os.environ.get("SMALLERLM_NO_AUTO_INSTALL") == "1":
            return None

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        try:
            if binary_name == "llama-server":
                return self._download_llama_server(log)
            if binary_name == "ollama":
                return self._install_ollama(log)
        except Exception as exc:
            log(f"[{binary_name}] Auto-install failed: {exc}")
        return None
