"""Deterministic mock compute driver for app-level tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver


class Driver(BaseComputeDriver):
    def check_auth(self) -> Dict[str, str]:
        return {"status": "ready", "detail": "Mock compute ready"}

    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        return 0.0

    def export_dry_run(self, bundle: StageBundle, spec: ComputeSpec, dest_dir: Path) -> Dict[str, Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / "mock_run.sh"
        p.write_text("#!/usr/bin/env bash\necho mock\n", encoding="utf-8")
        return {"mock_run.sh": p}

    def run_stage(
        self,
        bundle: StageBundle,
        spec: ComputeSpec,
        workdir: Path,
        log_cb: Callable[[str], None],
        mock: bool = False,
    ) -> StageResult:
        out = Path(bundle.output_dir or (workdir / "output"))
        out.mkdir(parents=True, exist_ok=True)
        log_cb(f"[MockCompute] Executed {bundle.stage_id} -> {out}")
        return StageResult(
            stage_id=bundle.stage_id,
            stage_name=bundle.stage_name,
            adapter_name=bundle.adapter_name,
            provider_name=self.name,
            status="completed",
            elapsed_seconds=0.05,
            estimated_cost_usd=0.0,
            output_path=str(out),
        )
