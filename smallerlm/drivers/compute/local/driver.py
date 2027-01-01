"""Local Compute Driver — runs StageBundles in isolated local venvs or Docker."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, Optional

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.env_manager import EnvManager, get_all_env_specs
from smallerlm.core.secrets import SecretStore


_LOCAL_STAGE_SECRET_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "WANDB_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
)


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._cancelled = False
        self._env_mgr = EnvManager()
        self._secrets = SecretStore()

    def check_auth(self) -> Dict[str, str]:
        return {"status": "ready", "detail": "Local machine ready (isolated venv / Docker)"}

    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        return 0.0

    def export_dry_run(self, bundle: StageBundle, spec: ComputeSpec, dest_dir: Path) -> Dict[str, Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for rel_path, content in bundle.files.items():
            p = dest_dir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self._secrets.redact_text(content), encoding="utf-8")
            written[rel_path] = p

        cmd_str = " ".join(shlex.quote(arg) for arg in bundle.command)
        ps_cmd_str = " ".join(f"'{arg.replace(chr(39), chr(39) * 2)}'" for arg in bundle.command)
        if spec.use_docker and bundle.docker_image:
            gpu_flag = "--gpus all " if bundle.requires_gpu else ""
            sh_body = (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                f"docker run --rm {gpu_flag}-v \"$(pwd):/workspace\" -w /workspace "
                f"{shlex.quote(bundle.docker_image)} {cmd_str}\n"
            )
            ps_body = (
                f"$ErrorActionPreference = 'Stop'\n"
                f"docker run --rm {gpu_flag}-v \"${{PWD}}:/workspace\" -w /workspace "
                f"{bundle.docker_image} {cmd_str}\n"
            )
        else:
            env_activate_sh = ""
            env_activate_ps = ""
            if bundle.env_name:
                bdir = self._env_mgr.bin_dir(bundle.env_name)
                env_activate_sh = f'export PATH="{bdir}:$PATH"\n'
                env_activate_ps = f'$env:PATH = "{bdir};$env:PATH"\n'
            sh_body = (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                f"# Isolated environment: {bundle.env_name}\n"
                f"{env_activate_sh}"
                f"{cmd_str}\n"
            )
            ps_body = (
                f"# Isolated environment: {bundle.env_name}\n"
                "$ErrorActionPreference = 'Stop'\n"
                f"{env_activate_ps}"
                f"& {ps_cmd_str}\n"
            )
        sh_path = dest_dir / "local_run.sh"
        sh_path.write_text(sh_body, encoding="utf-8")
        written["local_run.sh"] = sh_path

        ps_path = dest_dir / "local_run.ps1"
        ps_path.write_text(ps_body, encoding="utf-8")
        written["local_run.ps1"] = ps_path
        return written

    def run_stage(
        self,
        bundle: StageBundle,
        spec: ComputeSpec,
        workdir: Path,
        log_cb: Callable[[str], None],
        mock: bool = False,
    ) -> StageResult:
        self._cancelled = False
        t0 = time.monotonic()
        self.export_dry_run(bundle, spec, workdir)

        if mock:
            log_cb(f"[Local | {bundle.adapter_name}] Preparing isolated env '{bundle.env_name}'...")
            time.sleep(0.15)
            log_cb(f"[Local | {bundle.adapter_name}] Running: {' '.join(bundle.command)}")
            time.sleep(0.2)
            out_dir = Path(bundle.output_dir) if bundle.output_dir else (workdir / "output")
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model_card_stub.json").write_text(
                f'{{"adapter": "{bundle.adapter_name}", "mock": true}}',
                encoding="utf-8",
            )
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="completed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                estimated_cost_usd=0.0,
                output_path=str(out_dir),
            )

        use_docker = bool(spec.use_docker and bundle.docker_image)
        if use_docker:
            docker_bin = shutil.which("docker")
            if not docker_bin:
                return StageResult(
                    stage_id=bundle.stage_id,
                    stage_name=bundle.stage_name,
                    adapter_name=bundle.adapter_name,
                    provider_name=self.name,
                    status="failed",
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message="Docker mode requested, but 'docker' CLI was not found on PATH.",
                )
            cmd = [docker_bin, "run", "--rm"]
            if bundle.requires_gpu:
                cmd.extend(["--gpus", "all"])
            cmd.extend(["-v", f"{workdir.resolve()}:/workspace", "-w", "/workspace", bundle.docker_image, *bundle.command])
        else:
            if bundle.env_name and bundle.env_name in get_all_env_specs():
                if not self._env_mgr.ensure_installed(bundle.env_name, log_cb=log_cb):
                    return StageResult(
                        stage_id=bundle.stage_id,
                        stage_name=bundle.stage_name,
                        adapter_name=bundle.adapter_name,
                        provider_name=self.name,
                        status="failed",
                        elapsed_seconds=round(time.monotonic() - t0, 2),
                        error_message=f"Failed to provision isolated environment '{bundle.env_name}'.",
                    )

            cmd = list(bundle.command)
            if cmd:
                if cmd[0] == "python":
                    py_path = self._env_mgr.python_executable(bundle.env_name)
                    if py_path.exists():
                        cmd[0] = str(py_path)
                else:
                    cmd[0] = self._env_mgr.resolve_cli(bundle.env_name, cmd[0])

        env = os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if not use_docker and bundle.env_name:
            bdir = self._env_mgr.bin_dir(bundle.env_name)
            if bdir.exists():
                env["PATH"] = f"{bdir}{os.pathsep}{env.get('PATH', '')}"
        all_secrets = self._secrets.export_env_dict()
        for k in _LOCAL_STAGE_SECRET_KEYS:
            if k in all_secrets and all_secrets[k]:
                env[k] = all_secrets[k]
        timeout_sec = max(1.0, float(spec.timeout_minutes) * 60.0)
        run_t0 = time.monotonic()

        popen_kwargs: Dict[str, object] = {
            "cwd": str(workdir),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
        }
        if platform.system() == "Windows":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        timed_out = False
        timer: Optional[threading.Timer] = None
        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]

            def _on_timeout() -> None:
                nonlocal timed_out
                timed_out = True
                self.cancel()

            if timeout_sec > 0:
                timer = threading.Timer(timeout_sec, _on_timeout)
                timer.daemon = True
                timer.start()

            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._cancelled:
                    self.cancel()
                    break
                if time.monotonic() - run_t0 > timeout_sec:
                    timed_out = True
                    self.cancel()
                    break
                log_cb(self._secrets.redact_text(line.rstrip()))

            rc = self._proc.wait()
            if timed_out:
                return StageResult(
                    stage_id=bundle.stage_id,
                    stage_name=bundle.stage_name,
                    adapter_name=bundle.adapter_name,
                    provider_name=self.name,
                    status="failed",
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message=f"Stage timed out after {spec.timeout_minutes} minutes.",
                )
            status = "cancelled" if self._cancelled else ("completed" if rc == 0 else "failed")
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status=status,
                elapsed_seconds=round(time.monotonic() - t0, 2),
                output_path=bundle.output_dir,
                error_message="" if rc == 0 else f"Process exited with code {rc}",
            )
        except Exception as exc:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message=str(exc),
            )
        finally:
            if timer is not None:
                timer.cancel()
            if self._proc is not None and self._proc.poll() is None:
                self.cancel()
            if self._proc is not None and self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass
            self._proc = None

    def cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if platform.system() == "Windows":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
            else:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
