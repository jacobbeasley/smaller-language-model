"""SkyPilot Multi-Cloud Compute Driver (AWS, GCP, Lambda, Kubernetes)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Callable, Dict

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()

    def check_auth(self) -> Dict[str, str]:
        return {"status": "ready", "detail": "Uses local cloud credentials (~/.aws, ~/.config/gcloud)"}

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
        cmd_str = " ".join(bundle.command)
        yaml_body = (
            f"name: smallerlm-{bundle.stage_id}\n\n"
            "resources:\n"
            f"  accelerators: {accel}\n"
            "  use_spot: true\n"
            "  autostop:\n    idle_minutes: 5\n    down: true\n\n"
            "workdir: .\n\nrun: |\n"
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
        return StageResult(
            stage_id=bundle.stage_id,
            stage_name=bundle.stage_name,
            adapter_name=bundle.adapter_name,
            provider_name=self.name,
            status="failed",
            elapsed_seconds=round(time.monotonic() - t0, 2),
            error_message="Install 'env_cloud_skypilot' and run `sky check` for live multi-cloud execution. skypilot_task.yaml was generated.",
        )
