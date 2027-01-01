"""Multi-stage local/cloud pipeline runner with queue logging and clean teardown."""

from __future__ import annotations

from pathlib import Path
import queue
import threading
from typing import Callable, List, Optional

from smallerlm.config.schema import StageResult
from smallerlm.core.estimator import record_run_benchmark
from smallerlm.core.router import PipelinePlan, PlannedStage
from smallerlm.core.state import AppState


class PipelineRunner:
    """Executes a PipelinePlan in a background thread and streams logs/events."""

    def __init__(self, state: AppState) -> None:
        self.state = state
        self.log_queue: queue.Queue[str] = queue.Queue()
        self._cancel_event = threading.Event()
        self._active_stage: Optional[PlannedStage] = None
        self._thread: Optional[threading.Thread] = None

    def export_dry_run(self, plan: PipelinePlan, dest_root: Optional[Path] = None) -> List[Path]:
        root = dest_root or Path(self.state.project.output_dir or (Path.home() / ".smallerlm" / "dry_run"))
        written_paths: List[Path] = []
        for s in plan.stages:
            stage_dir = root / "scripts" / s.bundle.stage_id
            files = s.provider.export_dry_run(s.bundle, s.compute_spec, stage_dir)
            written_paths.extend(files.values())
        return written_paths

    def start(
        self,
        plan: PipelinePlan,
        on_stage_update: Optional[Callable[[int, StageResult], None]] = None,
        on_complete: Optional[Callable[[List[StageResult]], None]] = None,
    ) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._cancel_event.clear()
        self.state.is_running = True

        def _worker() -> None:
            results: List[StageResult] = []
            try:
                base_workdir = Path(self.state.project.output_dir or (Path.home() / ".smallerlm" / "runs"))
                base_workdir.mkdir(parents=True, exist_ok=True)

                for idx, ps in enumerate(plan.stages):
                    if self._cancel_event.is_set():
                        res = StageResult(
                            stage_id=ps.bundle.stage_id,
                            stage_name=ps.bundle.stage_name,
                            adapter_name=ps.adapter.name,
                            provider_name=ps.provider.name,
                            status="cancelled",
                        )
                        results.append(res)
                        if on_stage_update:
                            on_stage_update(idx, res)
                        continue

                    self._active_stage = ps
                    running_res = StageResult(
                        stage_id=ps.bundle.stage_id,
                        stage_name=ps.bundle.stage_name,
                        adapter_name=ps.adapter.name,
                        provider_name=ps.provider.name,
                        status="running",
                    )
                    if on_stage_update:
                        on_stage_update(idx, running_res)

                    stage_workdir = base_workdir / "work" / ps.bundle.stage_id
                    stage_workdir.mkdir(parents=True, exist_ok=True)

                    res = ps.provider.run_stage(
                        bundle=ps.bundle,
                        spec=ps.compute_spec,
                        workdir=stage_workdir,
                        log_cb=self.log_queue.put,
                        mock=self.state.mock_mode,
                    )
                    results.append(res)
                    if not self.state.mock_mode and res.status == "completed":
                        try:
                            record_run_benchmark(
                                adapter_name=ps.adapter.name,
                                provider_name=ps.provider.name,
                                gpu_tier=ps.compute_spec.gpu_tier,
                                params_b=float(ps.bundle.metadata.get("params_b", 4.0)),
                                estimated_tokens=int(ps.bundle.metadata.get("estimated_tokens", 0)),
                                elapsed_seconds=res.elapsed_seconds,
                            )
                        except Exception:
                            pass
                    if on_stage_update:
                        on_stage_update(idx, res)

                    if res.status != "completed":
                        self.log_queue.put(f"[Runner] Halting pipeline: stage '{ps.bundle.stage_name}' {res.status}.")
                        break
            except Exception as exc:
                self.log_queue.put(f"[Runner] Unexpected pipeline error: {exc}")
                if self._active_stage is not None:
                    ps = self._active_stage
                    err_res = StageResult(
                        stage_id=ps.bundle.stage_id,
                        stage_name=ps.bundle.stage_name,
                        adapter_name=ps.adapter.name,
                        provider_name=ps.provider.name,
                        status="failed",
                        error_message=str(exc),
                    )
                    results.append(err_res)
            finally:
                self._active_stage = None
                self.state.is_running = False
                try:
                    self.state.update_project(stage_results=results)
                    if results and results[-1].status == "completed":
                        self.state.local_models.append({
                            "name": self.state.project.name,
                            "path": results[-1].output_path or self.state.project.output_dir,
                            "base_model": self.state.project.base_model_id,
                            "runtime": self.state.project.target_runtime,
                        })
                        self.state.bus.publish("local_models_updated", self.state.local_models)
                finally:
                    if on_complete:
                        on_complete(results)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._cancel_event.set()
        if self._active_stage is not None:
            self._active_stage.provider.cancel()
        self.log_queue.put("[Runner] Stop & Terminate requested by user.")
