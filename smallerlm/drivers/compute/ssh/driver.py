"""Custom SSH Server Compute Driver (scp/rsync + ssh)."""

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
        return {"status": "ready", "detail": "Uses standard SSH keys (~/.ssh)"}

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

        host = spec.ssh_host or "your-gpu-server.example.com"
        user = spec.ssh_user or "ubuntu"
        rdir = spec.ssh_workdir or "~/smallerlm_runs"
        cmd_str = " ".join(bundle.command)
        sh_body = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"REMOTE={user}@{host}\n"
            f"rsync -avz -e \"ssh -p {spec.ssh_port}\" ./ \"$REMOTE:{rdir}/{bundle.stage_id}/\"\n"
            f"ssh -p {spec.ssh_port} \"$REMOTE\" \"cd {rdir}/{bundle.stage_id} && {cmd_str}\"\n"
        )
        sh_path = dest_dir / "ssh_run.sh"
        sh_path.write_text(sh_body, encoding="utf-8")
        written["ssh_run.sh"] = sh_path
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
            log_cb(f"[SSH | {bundle.adapter_name}] Synced bundle & executed via SSH -> {bundle.output_dir}")
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="completed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                output_path=bundle.output_dir,
            )
        return StageResult(
            stage_id=bundle.stage_id,
            stage_name=bundle.stage_name,
            adapter_name=bundle.adapter_name,
            provider_name=self.name,
            status="failed",
            elapsed_seconds=round(time.monotonic() - t0, 2),
            error_message="Configure SSH host/user in Compute settings to run remotely. ssh_run.sh was generated.",
        )
