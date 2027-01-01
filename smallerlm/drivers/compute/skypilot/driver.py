"""SkyPilot Multi-Cloud Compute Driver (AWS, GCP, Lambda, Kubernetes)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from typing import Callable, Dict, Optional

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.env_manager import EnvManager, get_all_env_specs
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()
        self._env_mgr = EnvManager()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._cancelled = False

    def _resolve_sky(self) -> Optional[str]:
        cand = self._env_mgr.resolve_cli("env_cloud_skypilot", "sky")
        if Path(cand).exists():
            return cand
        return shutil.which(cand)

    def check_auth(self) -> Dict[str, str]:
        sky_bin = self._resolve_sky()
        if not sky_bin:
            return {"status": "disconnected", "detail": "SkyPilot CLI (`sky`) not installed (install env_cloud_skypilot)"}
        return {"status": "ready", "detail": f"SkyPilot CLI ready ({sky_bin})"}

    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        info = self.resolve_gpu(spec.gpu_tier)
        hours = max(0.05, bundle.estimated_minutes / 60.0)
        return round(float(info["hourly_usd"]) * hours, 2)

    def export_dry_run(self, bundle: StageBundle, spec: ComputeSpec, dest_dir: Path) -> Dict[str, Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for rel_path, content in bundle.files.items():
            p = dest_dir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self._secrets.redact_text(content), encoding="utf-8")
            written[rel_path] = p

        info = self.resolve_gpu(spec.gpu_tier)
        accel = info.get("accelerators", "A10G:1")
        env_spec = get_all_env_specs().get(bundle.env_name) if bundle.env_name else None
        pip_pkgs = list(env_spec.packages) if env_spec and env_spec.packages else []
        setup_block = ""
        if pip_pkgs:
            quoted_pkgs = " ".join(shlex.quote(p) for p in pip_pkgs)
            setup_block = f"setup: |\n  pip install -q {quoted_pkgs}\n\n"
        cmd_str = " ".join(shlex.quote(a) for a in bundle.command)
        yaml_body = (
            f"name: {json.dumps(f'smallerlm-{bundle.stage_id}')}\n\n"
            "resources:\n"
            f"  accelerators: {json.dumps(accel)}\n"
            "  use_spot: true\n\n"
            "workdir: .\n\n"
            f"{setup_block}"
            "run: |\n"
            f"  {cmd_str}\n"
        )
        y_path = dest_dir / "skypilot_task.yaml"
        y_path.write_text(yaml_body, encoding="utf-8")
        written["skypilot_task.yaml"] = y_path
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
            info = self.resolve_gpu(spec.gpu_tier)
            log_cb(f"[SkyPilot | {bundle.adapter_name}] Launching managed spot job ({info.get('accelerators')})...")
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
            )

        sky_bin = self._resolve_sky()
        if not sky_bin:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message="Install 'env_cloud_skypilot' and run `sky check` for live multi-cloud execution. skypilot_task.yaml was generated.",
            )

        cluster_name = f"smallerlm-{bundle.stage_id}"
        cmd = [
            sky_bin, "launch", "-y",
            "-c", cluster_name,
            "--idle-minutes-to-autostop", "5",
            "--down",
            str(workdir / "skypilot_task.yaml"),
        ]
        env = os.environ.copy()
        hf_tok = self._secrets.get("HF_TOKEN")
        if hf_tok:
            env["HF_TOKEN"] = hf_tok
        log_cb(f"[SkyPilot | {bundle.adapter_name}] Launching cluster '{cluster_name}'...")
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
                log_cb(self._secrets.redact_text(f"[SkyPilot] {line.rstrip()}"))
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
                error_message="" if rc == 0 else f"sky launch exited with code {rc}",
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
