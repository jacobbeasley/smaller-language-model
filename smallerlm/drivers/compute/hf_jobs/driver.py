"""Hugging Face Jobs Compute Driver (`hf jobs run`)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Callable, Dict, Optional

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()
        self._dashboard_url: Optional[str] = None

    def check_auth(self) -> Dict[str, str]:
        return self._secrets.probe_hf_auth()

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
        flavor = info.get("flavor", "a10g-small")
        image = bundle.docker_image or "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
        cmd_str = " ".join(bundle.command)
        script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"hf jobs run --flavor {flavor} --timeout {spec.timeout_minutes}m -s HF_TOKEN {image} \"{cmd_str}\"\n"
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
        t0 = time.monotonic()
        self.export_dry_run(bundle, spec, workdir)
        self._dashboard_url = "https://huggingface.co/jobs"
        if mock:
            info = self.resolve_gpu(spec.gpu_tier)
            log_cb(f"[HF Jobs | {bundle.adapter_name}] Submitting job (flavor={info.get('flavor')})...")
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
        return StageResult(
            stage_id=bundle.stage_id,
            stage_name=bundle.stage_name,
            adapter_name=bundle.adapter_name,
            provider_name=self.name,
            status="failed",
            elapsed_seconds=round(time.monotonic() - t0, 2),
            error_message="Live HF Jobs execution requires `hf auth login`. hf_job.sh was generated.",
        )

    def get_dashboard_url(self) -> Optional[str]:
        return self._dashboard_url
