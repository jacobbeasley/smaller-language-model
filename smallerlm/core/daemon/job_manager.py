"""Thread-safe DaemonJobManager for executing stages, pipelines, datasets, and evals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path
import tarfile
import threading
from typing import Any, Dict, List, Optional
import uuid

from smallerlm.config.schema import (
    ComputeSpec,
    DatasetRecipeConfig,
    ProjectConfig,
    StageBundle,
    StageResult,
)
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.formatter import split_and_export
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.drivers import COMPUTE_FACTORY
from smallerlm.core.eval.evaluator import run_evaluation
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState, get_app_home, utc_now_iso


@dataclass
class DaemonJob:
    job_id: str
    kind: str  # stage | pipeline | datagen | eval
    status: str = "queued"  # queued | running | completed | failed | cancelled
    created_at: str = ""
    started_at: str = ""
    finished_at: str = ""
    output_path: str = ""
    error: str = ""
    result: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)

    def to_dict(self, include_logs: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        if not include_logs:
            d["log_count"] = len(self.logs)
            d.pop("logs", None)
        return d


class DaemonJobManager:
    """Manages background jobs submitted via the Daemon REST or MCP API."""

    def __init__(self, state: AppState) -> None:
        self.state = state
        self._lock = threading.RLock()
        self._jobs: Dict[str, DaemonJob] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._active_drivers: Dict[str, Any] = {}
        self._active_runners: Dict[str, PipelineRunner] = {}

    def _append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.logs.append(line)
                if len(job.logs) > 5000:
                    job.logs = job.logs[-5000:]

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict(include_logs=False) for j in jobs]

    def get_job(self, job_id: str) -> Optional[DaemonJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_logs(self, job_id: str, offset: int = 0) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Unknown job '{job_id}'")
            safe_offset = max(0, offset)
            lines = job.logs[safe_offset:]
            return {
                "job_id": job_id,
                "status": job.status,
                "offset": safe_offset,
                "next_offset": safe_offset + len(lines),
                "lines": lines,
            }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Unknown job '{job_id}'")
            ev = self._cancel_flags.get(job_id)
            if ev is not None:
                ev.set()
            drv = self._active_drivers.get(job_id)
            if drv is not None:
                try:
                    drv.cancel()
                except Exception:
                    pass
            runner = self._active_runners.get(job_id)
            if runner is not None:
                try:
                    runner.stop()
                except Exception:
                    pass
            if job.status in ("queued", "running"):
                job.status = "cancelled"
                job.finished_at = utc_now_iso()
                job.logs.append("[Daemon] Job cancellation requested.")
            return job.to_dict(include_logs=False)

    def submit_stage(
        self,
        bundle: StageBundle,
        spec: Optional[ComputeSpec] = None,
        mock: Optional[bool] = None,
    ) -> DaemonJob:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        use_mock = self.state.mock_mode if mock is None else bool(mock)
        compute_spec = spec or ComputeSpec(provider="local")
        job = DaemonJob(
            job_id=job_id,
            kind="stage",
            status="queued",
            created_at=utc_now_iso(),
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

        def _worker() -> None:
            with self._lock:
                job.status = "running"
                job.started_at = utc_now_iso()
            try:
                driver = COMPUTE_FACTORY.create("local")
                with self._lock:
                    self._active_drivers[job_id] = driver

                workdir = get_app_home() / "daemon_runs" / job_id / bundle.stage_id
                workdir.mkdir(parents=True, exist_ok=True)
                if not bundle.output_dir:
                    bundle.output_dir = str(workdir / "output")

                res: StageResult = driver.run_stage(
                    bundle=bundle,
                    spec=compute_spec,
                    workdir=workdir,
                    log_cb=lambda msg: self._append_log(job_id, msg),
                    mock=use_mock,
                )
                with self._lock:
                    if cancel_ev.is_set() and res.status != "completed":
                        job.status = "cancelled"
                    else:
                        job.status = res.status
                    job.output_path = res.output_path or bundle.output_dir
                    job.result = res.to_dict()
                    job.error = res.error_message
                    job.finished_at = utc_now_iso()
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.finished_at = utc_now_iso()
                    job.logs.append(f"[Daemon] Error: {exc}")
            finally:
                with self._lock:
                    self._active_drivers.pop(job_id, None)

        threading.Thread(target=_worker, daemon=True).start()
        return job

    def submit_pipeline(self, project: Optional[ProjectConfig] = None) -> DaemonJob:
        job_id = f"pipe_{uuid.uuid4().hex[:10]}"
        proj = project or self.state.project
        job = DaemonJob(
            job_id=job_id,
            kind="pipeline",
            status="queued",
            created_at=utc_now_iso(),
        )
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            with self._lock:
                job.status = "running"
                job.started_at = utc_now_iso()
            try:
                model_entry = self.state.get_model_entry(proj.base_model_id)
                plan = build_pipeline_plan(proj, self.state.hardware, model_entry)
                runner = PipelineRunner(self.state)
                with self._lock:
                    self._active_runners[job_id] = runner

                done_ev = threading.Event()
                final_results: List[StageResult] = []

                def _on_complete(results: List[StageResult]) -> None:
                    final_results.extend(results)
                    done_ev.set()

                runner.start(plan, on_complete=_on_complete)
                while not done_ev.is_set():
                    while not runner.log_queue.empty():
                        self._append_log(job_id, runner.log_queue.get_nowait())
                    done_ev.wait(timeout=0.1)
                while not runner.log_queue.empty():
                    self._append_log(job_id, runner.log_queue.get_nowait())

                all_ok = bool(final_results) and all(r.status == "completed" for r in final_results)
                last_out = final_results[-1].output_path if final_results else ""
                with self._lock:
                    job.status = "completed" if all_ok else (final_results[-1].status if final_results else "failed")
                    job.output_path = last_out
                    job.result = {
                        "stages": [r.to_dict() for r in final_results],
                        "compute_summary": plan.compute_summary,
                        "total_estimated_cost_usd": plan.total_estimated_cost_usd,
                    }
                    job.finished_at = utc_now_iso()
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.finished_at = utc_now_iso()
                    job.logs.append(f"[Daemon] Pipeline error: {exc}")
            finally:
                with self._lock:
                    self._active_runners.pop(job_id, None)

        threading.Thread(target=_worker, daemon=True).start()
        return job

    def run_datagen_sync(self, recipe_data: Dict[str, Any], out_dir: Optional[str] = None) -> Dict[str, Any]:
        cfg = DatasetRecipeConfig.from_dict(recipe_data)
        base = Path(out_dir) if out_dir else (get_app_home() / "daemon_datasets" / uuid.uuid4().hex[:8])
        gen = generate_dataset(cfg, base / "studio", mock=self.state.mock_mode)
        kept, dropped = audit_and_filter_rows(gen["rows"], min_judge_score=cfg.min_judge_score)
        split = split_and_export(kept, base / "split", fmt=cfg.output_format)
        self.state.update_project(
            dataset_path=split["train_path"],
            val_dataset_path=split["val_path"],
            dataset_recipe=cfg,
        )
        return {
            "train_path": split["train_path"],
            "val_path": split["val_path"],
            "kept_rows": len(kept),
            "dropped_rows": len(dropped),
            "redactions": gen.get("redactions", 0),
        }

    def run_eval_sync(
        self,
        teacher_model: str,
        student_model: str,
        val_jsonl_path: str = "",
    ) -> Dict[str, Any]:
        report = run_evaluation(
            teacher_model=teacher_model,
            student_model=student_model,
            val_jsonl_path=val_jsonl_path or self.state.project.val_dataset_path,
            mock=self.state.mock_mode,
        )
        self.state.update_project(eval_report=report)
        return report.to_dict()

    def package_artifacts(self, job_id: str) -> bytes:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Unknown job '{job_id}'")
        out_dir = Path(job.output_path) if job.output_path else None
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            if out_dir and out_dir.exists():
                for p in out_dir.rglob("*"):
                    if p.is_file():
                        tf.add(p, arcname=str(p.relative_to(out_dir)))
            else:
                meta = json.dumps(job.to_dict(include_logs=False), indent=2).encode("utf-8")
                ti = tarfile.TarInfo("job_result.json")
                ti.size = len(meta)
                tf.addfile(ti, io.BytesIO(meta))
        return buf.getvalue()

    def save_uploaded_artifact(self, stage_id: str, tar_bytes: bytes) -> Path:
        dest = get_app_home() / "daemon_artifacts" / stage_id
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                # Prevent path traversal
                member_path = (dest / member.name).resolve()
                if not str(member_path).startswith(str(dest.resolve())):
                    continue
                if member.isfile():
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        member_path.parent.mkdir(parents=True, exist_ok=True)
                        member_path.write_bytes(extracted.read())
        return dest
