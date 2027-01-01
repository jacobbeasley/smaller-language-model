"""Hugging Face Jobs Compute Driver (`hf jobs run`)."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import time
from typing import Callable, Dict, Optional

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()
        self._env_mgr = EnvManager()
        self._dashboard_url: Optional[str] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._cancelled = False

    def check_auth(self) -> Dict[str, str]:
        res = self._secrets.probe_hf_auth()
        status = res.get("status", "disconnected")
        if status == "connected":
            who = res.get("user") or res.get("source", "token")
            detail = f"Hugging Face connected ({who})"
        else:
            detail = "Missing HF_TOKEN or `hf auth login`"
        return {**res, "detail": detail}

    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        info = self.resolve_gpu(spec.gpu_tier)
        hours = max(0.05, bundle.estimated_minutes / 60.0)
        return round(float(info["hourly_usd"]) * hours, 2)

    @staticmethod
    def _encode_bundle_tar_b64(bundle: StageBundle, secrets: SecretStore) -> str:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for rel_path, content in bundle.files.items():
                data = secrets.redact_text(content).encode("utf-8")
                ti = tarfile.TarInfo(name=rel_path)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _build_remote_cmd(self, bundle: StageBundle) -> str:
        b64_tar = self._encode_bundle_tar_b64(bundle, self._secrets)
        run_cmd = " ".join(shlex.quote(a) for a in bundle.command)
        return (
            f"mkdir -p /workspace && cd /workspace && "
            f"python3 -c \"import base64,io,tarfile; tarfile.open(fileobj=io.BytesIO(base64.b64decode('{b64_tar}')),mode='r:gz').extractall('.')\" && "
            f"{run_cmd}"
        )

    def export_dry_run(self, bundle: StageBundle, spec: ComputeSpec, dest_dir: Path) -> Dict[str, Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for rel_path, content in bundle.files.items():
            p = dest_dir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self._secrets.redact_text(content), encoding="utf-8")
            written[rel_path] = p

        info = self.resolve_gpu(spec.gpu_tier)
        flavor = info.get("flavor", "a10g-small")
        image = bundle.docker_image or "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
        remote_cmd = self._build_remote_cmd(bundle)
        script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"hf jobs run --flavor {shlex.quote(flavor)} --timeout {int(spec.timeout_minutes)}m "
            f"-s HF_TOKEN {shlex.quote(image)} bash -lc {shlex.quote(remote_cmd)}\n"
        )
        sh_path = dest_dir / "hf_job.sh"
        sh_path.write_text(script, encoding="utf-8")
        written["hf_job.sh"] = sh_path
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
        self._dashboard_url = "https://huggingface.co/jobs"
        info = self.resolve_gpu(spec.gpu_tier)
        flavor = info.get("flavor", "a10g-small")
        if mock:
            log_cb(f"[HF Jobs | {bundle.adapter_name}] Submitting job (flavor={flavor})...")
            time.sleep(0.2)
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="completed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                estimated_cost_usd=self.estimate_cost(bundle, spec),
                output_path=bundle.output_dir,
                dashboard_url=self._dashboard_url,
            )

        auth = self.check_auth()
        if auth.get("status") != "connected":
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message="Live HF Jobs execution requires HF_TOKEN or `hf auth login`. hf_job.sh was generated.",
            )

        hf_bin = self._env_mgr.resolve_cli("env_cloud_hf", "hf")
        image = bundle.docker_image or "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
        remote_cmd = self._build_remote_cmd(bundle)
        cmd = [
            hf_bin, "jobs", "run",
            "--flavor", flavor,
            "--timeout", f"{int(spec.timeout_minutes)}m",
            "-s", "HF_TOKEN",
            image, "bash", "-lc", remote_cmd,
        ]
        env = os.environ.copy()
        tok = self._secrets.get("HF_TOKEN")
        if tok:
            env["HF_TOKEN"] = tok
        log_cb(f"[HF Jobs | {bundle.adapter_name}] Submitting live job (flavor={flavor}, image={image})...")
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._cancelled:
                    self.cancel()
                    break
                log_cb(self._secrets.redact_text(f"[HF Jobs] {line.rstrip()}"))
            rc = self._proc.wait()
            status = "cancelled" if self._cancelled else ("completed" if rc == 0 else "failed")
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status=status,
                elapsed_seconds=round(time.monotonic() - t0, 2),
                estimated_cost_usd=self.estimate_cost(bundle, spec),
                output_path=bundle.output_dir,
                dashboard_url=self._dashboard_url,
                error_message="" if rc == 0 else f"hf jobs run exited with code {rc}",
            )
        except FileNotFoundError:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message="Install 'env_cloud_hf' (or `huggingface_hub`) to run `hf jobs`. hf_job.sh was generated.",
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
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def get_dashboard_url(self) -> Optional[str]:
        return self._dashboard_url
