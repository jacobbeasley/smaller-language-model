"""Tier 1: Opt-in real driver validation suite using Qwen/Qwen3-0.6B (no mocks).

Enable with:
    RUN_REAL_DRIVERS=1 python -m unittest tests/test_drivers_real.py -v

Optional filters / flags:
    DRIVER_FILTER=pare,local,llama_server   Comma-separated driver/env IDs to run
    RUN_GPU_DRIVERS=1                       Enable GPU-required operation/serving drivers
    RUN_CLOUD_DRIVERS=1                     Enable cloud/SSH compute drivers
    RUN_STARTER_MODELS=1                    Also validate 4B starter models (Qwen/Qwen3-4B, etc.)
    KEEP_TEST_ARTIFACTS=1                   Keep newly created venvs/models/caches after test
    REQUIRE_ALL_DRIVERS=1                   Fail instead of skipping when prerequisites are missing
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.env_manager import EnvManager, detect_cuda_index_url, get_all_env_specs
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.hf_hub import HFHubClient
try:
    from tests._real_report import MetricComparison, RealTestCaseReport, RealTestReportCollector
    from tests._real_test_utils import (
        cleanup_new_hf_models as _cleanup_new_hf_models,
        free_port as _free_port,
        keep_artifacts as _keep_artifacts,
        require_free_disk_gb,
        snapshot_hf_models as _snapshot_hf_models,
        sweep_stale_test_artifacts,
    )
except ImportError:
    from _real_report import MetricComparison, RealTestCaseReport, RealTestReportCollector  # type: ignore[no-redef]
    from _real_test_utils import (  # type: ignore[no-redef]
        cleanup_new_hf_models as _cleanup_new_hf_models,
        free_port as _free_port,
        keep_artifacts as _keep_artifacts,
        require_free_disk_gb,
        snapshot_hf_models as _snapshot_hf_models,
        sweep_stale_test_artifacts,
    )


MODEL_ID = os.environ.get("TEST_MODEL_ID", "Qwen/Qwen3-0.6B")
GGUF_MODEL_ID = "Qwen/Qwen3-0.6B-GGUF"
OLLAMA_MODEL_ID = "qwen3:0.6b"
LINUX_ONLY_IDS = {"vllm", "env_vllm", "distillkit", "env_distillkit", "nemo", "env_nemo", "nyuntam", "env_nyuntam"}
STARTER_4B_MODELS = [
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3.5-4B",
    "google/gemma-4-e4b",
    "microsoft/Phi-4-mini-instruct",
]


def _selected(driver_id: str) -> bool:
    raw = os.environ.get("DRIVER_FILTER", "").strip()
    if not raw:
        return True
    allowed = {part.strip() for part in raw.split(",") if part.strip()}
    return driver_id in allowed


def _require_all() -> bool:
    return os.environ.get("REQUIRE_ALL_DRIVERS") == "1"


def _keep_artifacts() -> bool:
    return os.environ.get("KEEP_TEST_ARTIFACTS") == "1"


def _hf_cache_dir() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _snapshot_hf_models() -> set[str]:
    hub = _hf_cache_dir()
    if not hub.exists():
        return set()
    return {p.name for p in hub.iterdir() if p.is_dir() and p.name.startswith("models--")}


def _cleanup_new_hf_models(before: set[str]) -> None:
    if _keep_artifacts():
        return
    hub = _hf_cache_dir()
    if not hub.exists():
        return
    for p in hub.iterdir():
        if p.is_dir() and p.name.startswith("models--") and p.name not in before:
            shutil.rmtree(p, ignore_errors=True)


def _cleanup_env_if_new(env_mgr: EnvManager, env_name: str, existed_before: bool) -> None:
    if _keep_artifacts() or existed_before or not env_name:
        return
    env_mgr.uninstall_env(env_name)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_tiny_qwen_dataset(dest_dir: Path) -> Path:
    ds_path = dest_dir / "train.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hi!"}]},
        {"messages": [{"role": "user", "content": "2+2=?"}, {"role": "assistant", "content": "4"}]},
        {"messages": [{"role": "user", "content": "Capital of France?"}, {"role": "assistant", "content": "Paris."}]},
        {"messages": [{"role": "user", "content": "Color of the sky?"}, {"role": "assistant", "content": "Blue."}]},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return ds_path


def _has_model_artifacts(out_dir: Path) -> bool:
    if not out_dir.exists():
        return False
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    return any(
        p.name == "config.json"
        or p.suffix in {".safetensors", ".bin", ".gguf", ".pt"}
        for p in files
    )


@unittest.skipUnless(
    os.environ.get("RUN_REAL_DRIVERS") == "1",
    "Set RUN_REAL_DRIVERS=1 to run real Qwen/Qwen3-0.6B driver validation tests.",
)
class TestDriversReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sweep_stale_test_artifacts()
        cls.env_mgr = EnvManager()
        cls.hw = detect_hardware(mock=False)
        cls.has_gpu = cls.hw.total_vram_gb > 0 or detect_cuda_index_url() is not None
        cls.is_windows = platform.system() == "Windows"
        cls._report_collector = RealTestReportCollector()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._report_collector is not None and cls._report_collector.cases:
            paths = cls._report_collector.write_reports()
            print(f"\n[RealDriverReport] Wrote {len(paths)} report files under {cls._report_collector.report_dir}", flush=True)
        sweep_stale_test_artifacts()

    def _skip_or_fail(self, reason: str) -> None:
        if _require_all():
            self.fail(reason)
        self.skipTest(reason)

    def _check_windows_compat(self, driver_or_env_id: str) -> None:
        if self.is_windows and driver_or_env_id in LINUX_ONLY_IDS:
            self._skip_or_fail(
                f"Skipping '{driver_or_env_id}' on native Windows (Linux-only toolkit)."
            )

    def test_01_environments_install_and_import_probe(self) -> None:
        specs = get_all_env_specs()
        for env_name, spec in specs.items():
            if not _selected(env_name):
                continue
            with self.subTest(env=env_name):
                self._check_windows_compat(env_name)
                existed_before = self.env_mgr.env_dir(env_name).exists()
                try:
                    ok = self.env_mgr.ensure_installed(env_name, log_cb=print)
                    if not ok:
                        self._skip_or_fail(f"Could not install environment '{env_name}' on this platform.")
                    py = self.env_mgr.python_executable(env_name)
                    if py.exists() and spec.probe_import:
                        proc = subprocess.run(
                            [str(py), "-c", f"import {spec.probe_import}"],
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
                    if py.exists() and self.has_gpu and self.env_mgr._needs_torch(spec):
                        cuda_chk = subprocess.run(
                            [str(py), "-c", "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"],
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        self.assertEqual(cuda_chk.returncode, 0, msg=cuda_chk.stderr or cuda_chk.stdout)
                finally:
                    _cleanup_env_if_new(self.env_mgr, env_name, existed_before)

    def test_02_operation_drivers_real_qwen(self) -> None:
        local_compute = COMPUTE_FACTORY.create("local")
        for manifest in OPERATION_FACTORY.manifests(include_mock=False):
            if not _selected(manifest.id):
                continue
            with self.subTest(operation_driver=manifest.id):
                self._check_windows_compat(manifest.id)
                if manifest.requires_gpu and (os.environ.get("RUN_GPU_DRIVERS") != "1" or not self.has_gpu):
                    self._skip_or_fail(
                        f"Skipping GPU driver '{manifest.id}' (requires NVIDIA GPU and RUN_GPU_DRIVERS=1)."
                    )
                drv = OPERATION_FACTORY.create(manifest.id)
                existed_before = bool(manifest.env_name and self.env_mgr.env_dir(manifest.env_name).exists())
                if not existed_before:
                    require_free_disk_gb(6.0, self._skip_or_fail)
                hf_before = _snapshot_hf_models()
                t0 = time.monotonic()
                status_str = "FAIL"
                notes_str = ""
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        tmp_path = Path(tmp)
                        ds_path = _write_tiny_qwen_dataset(tmp_path)
                        out_dir = tmp_path / "output"
                        target_model = "Qwen/Qwen2.5-0.5B-Instruct" if manifest.id == "autotrain" else MODEL_ID
                        proj = ProjectConfig(
                            base_model_id=target_model,
                            dataset_path=str(ds_path),
                            output_dir=str(out_dir),
                            compute_spec=ComputeSpec(provider="local"),
                        )
                        bundle = drv.build_stage_bundle(
                            proj,
                            stage_id=f"real_{manifest.id}",
                            input_model=target_model,
                            output_dir=str(out_dir),
                            preset_cfg={"epochs": 1, "lora_r": 8, "max_seq_len": 512, "quant_bits": "Q4_K_M"},
                            smoke_test=True,
                        )
                        res = local_compute.run_stage(
                            bundle,
                            ComputeSpec(provider="local", timeout_minutes=20),
                            tmp_path / "work",
                            log_cb=print,
                            mock=False,
                        )
                        self.assertEqual(res.status, "completed", msg=res.error_message)
                        self.assertTrue(
                            _has_model_artifacts(out_dir),
                            msg=f"Driver '{manifest.id}' completed without writing real model artifacts to {out_dir}.",
                        )
                        # Load-and-generate sanity check inside the driver's venv when config.json is present
                        if (out_dir / "config.json").exists() and manifest.env_name:
                            py = self.env_mgr.python_executable(manifest.env_name)
                            if py.exists():
                                probe = subprocess.run(
                                    [
                                        str(py),
                                        "-c",
                                        (
                                            "from transformers import AutoTokenizer, AutoModelForCausalLM; "
                                            f"tok = AutoTokenizer.from_pretrained({str(out_dir)!r}); "
                                            f"m = AutoModelForCausalLM.from_pretrained({str(out_dir)!r}); "
                                            "ids = tok('Hello', return_tensors='pt').input_ids; "
                                            "out = m.generate(ids, max_new_tokens=4); "
                                            "assert out.shape[-1] >= ids.shape[-1]"
                                        ),
                                    ],
                                    capture_output=True,
                                    text=True,
                                    timeout=120,
                                )
                                self.assertEqual(probe.returncode, 0, msg=probe.stderr or probe.stdout)
                        status_str = "PASS"
                        notes_str = f"Venv {manifest.env_name} {'preserved (pre-existing)' if existed_before else 'unloaded after test'}."
                except Exception as exc:
                    notes_str = str(exc)
                    raise
                finally:
                    if self._report_collector is not None:
                        self._report_collector.record(
                            RealTestCaseReport(
                                test_id=f"driver_{manifest.id}",
                                driver_id=manifest.id,
                                title=f"Operation Driver Validation: {manifest.display_name}",
                                description=f"End-to-end smoke run of {manifest.id} on {MODEL_ID}, verifying artifact creation and transformers load-and-generate.",
                                status=status_str,
                                elapsed_seconds=time.monotonic() - t0,
                                base_model=MODEL_ID,
                                output_model=f"{manifest.id}_smoke",
                                process_steps=[
                                    f"Check/provision isolated venv '{manifest.env_name}'",
                                    f"Build StageBundle and run {manifest.id} smoke test on {MODEL_ID}",
                                    "Verify output model artifacts and transformers load-and-generate",
                                    "Unload newly installed venv and clean temp artifacts",
                                ],
                                training_data="4-row Qwen3 smoke dataset",
                                notes=notes_str,
                            )
                        )
                    _cleanup_env_if_new(self.env_mgr, manifest.env_name, existed_before)
                    _cleanup_new_hf_models(hf_before)

    def test_03_serving_drivers_real_qwen(self) -> None:
        serving_targets = {
            "llama_server": (GGUF_MODEL_ID, False),
            "ollama": (OLLAMA_MODEL_ID, False),
            "vllm": (MODEL_ID, True),
        }
        for manifest in SERVING_FACTORY.manifests(include_mock=False):
            if not _selected(manifest.id):
                continue
            model_arg, needs_gpu = serving_targets.get(manifest.id, (MODEL_ID, False))
            with self.subTest(serving_driver=manifest.id):
                self._check_windows_compat(manifest.id)
                if needs_gpu and (os.environ.get("RUN_GPU_DRIVERS") != "1" or not self.has_gpu):
                    self._skip_or_fail(f"Skipping GPU serving driver '{manifest.id}' (requires GPU + RUN_GPU_DRIVERS=1).")
                drv = SERVING_FACTORY.create(manifest.id)
                existed_before = bool(manifest.env_name and self.env_mgr.env_dir(manifest.env_name).exists())
                hf_before = _snapshot_hf_models()
                port = _free_port()
                try:
                    base_url = drv.start(model_arg, port=port, pull_if_missing=True)
                except Exception as exc:
                    self._skip_or_fail(f"Serving driver '{manifest.id}' failed to start: {exc}")
                try:
                    payload = json.dumps({
                        "model": model_arg,
                        "messages": [{"role": "user", "content": "/no_think Reply with one word: hello"}],
                        "max_tokens": 128,
                    }).encode("utf-8")
                    last_err: Exception | None = None
                    for _ in range(60):
                        try:
                            req = urllib.request.Request(
                                f"{base_url.rstrip('/')}/chat/completions",
                                data=payload,
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(req, timeout=60) as resp:
                                self.assertEqual(resp.status, 200)
                                body = json.loads(resp.read().decode("utf-8"))
                                msg = body["choices"][0]["message"]
                                content = msg.get("content") or msg.get("reasoning_content") or ""
                                self.assertTrue(str(content).strip())
                                last_err = None
                                break
                        except Exception as exc:
                            last_err = exc
                            time.sleep(2)
                    if last_err is not None:
                        self.fail(f"Serving driver '{manifest.id}' did not answer /chat/completions: {last_err}")
                finally:
                    drv.stop()
                    if manifest.id == "ollama" and not _keep_artifacts():
                        ollama_bin = shutil.which("ollama")
                        if ollama_bin:
                            subprocess.run([ollama_bin, "rm", model_arg], capture_output=True, check=False)
                    _cleanup_env_if_new(self.env_mgr, manifest.env_name, existed_before)
                    _cleanup_new_hf_models(hf_before)

    def test_04_compute_drivers_real(self) -> None:
        if _selected("local"):
            with self.subTest(compute_driver="local"):
                drv = COMPUTE_FACTORY.create("local")
                existed_before = self.env_mgr.env_dir("env_pare").exists()
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        tmp_path = Path(tmp)
                        out_dir = tmp_path / "out"
                        bundle = StageBundle(
                            stage_id="real_local",
                            stage_name="Real Local Smoke",
                            adapter_name="pare",
                            env_name="env_pare",
                            command=["python", "-c", "from pathlib import Path; import transformers; p=Path('out_marker.txt'); p.write_text('ok')"],
                            output_dir=str(out_dir),
                            requires_gpu=False,
                        )
                        res = drv.run_stage(bundle, ComputeSpec(provider="local"), tmp_path, log_cb=print, mock=False)
                        self.assertEqual(res.status, "completed", msg=res.error_message)
                        self.assertTrue((tmp_path / "out_marker.txt").exists())
                finally:
                    _cleanup_env_if_new(self.env_mgr, "env_pare", existed_before)

        if _selected("remote_daemon"):
            with self.subTest(compute_driver="remote_daemon"):
                port = _free_port()
                daemon_proc = subprocess.Popen(
                    [sys.executable, "-m", "smallerlm.main", "--daemon", "--host", "127.0.0.1", "--port", str(port)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                try:
                    ready = False
                    for _ in range(20):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/health", timeout=1) as resp:
                                if resp.status == 200:
                                    ready = True
                                    break
                        except Exception:
                            time.sleep(0.5)
                    self.assertTrue(ready, "Local smallerlm --daemon did not become healthy in time.")
                    drv = COMPUTE_FACTORY.create("remote_daemon")
                    with tempfile.TemporaryDirectory() as tmp:
                        bundle = StageBundle(
                            stage_id="real_daemon",
                            stage_name="Real Daemon Smoke",
                            adapter_name="pare",
                            env_name="env_pare",
                            command=["python", "-c", "print('daemon_ok')"],
                            output_dir=str(Path(tmp) / "out"),
                            requires_gpu=False,
                        )
                        spec = ComputeSpec(provider="remote_daemon", daemon_url=f"http://127.0.0.1:{port}")
                        res = drv.run_stage(bundle, spec, Path(tmp), log_cb=print, mock=False)
                        self.assertEqual(res.status, "completed", msg=res.error_message)
                finally:
                    daemon_proc.terminate()
                    daemon_proc.wait(timeout=5)
                    if daemon_proc.stdout is not None:
                        daemon_proc.stdout.close()

        for cloud_id in ("hf_jobs", "modal", "runpod", "skypilot", "ssh"):
            if not _selected(cloud_id):
                continue
            with self.subTest(compute_driver=cloud_id):
                if os.environ.get("RUN_CLOUD_DRIVERS") != "1":
                    self._skip_or_fail(f"Skipping cloud driver '{cloud_id}' (set RUN_CLOUD_DRIVERS=1 to run).")
                drv = COMPUTE_FACTORY.create(cloud_id)
                auth = drv.check_auth()
                if auth.get("status") not in {"ready", "connected"}:
                    self._skip_or_fail(f"Cloud driver '{cloud_id}' not authenticated: {auth.get('detail')}")
                with tempfile.TemporaryDirectory() as tmp:
                    bundle = StageBundle(
                        stage_id=f"real_{cloud_id}",
                        stage_name=f"Real {cloud_id} Smoke",
                        adapter_name="pare",
                        env_name="env_pare",
                        command=["python", "-c", "print('cloud_ok')"],
                        output_dir=str(Path(tmp) / "out"),
                        requires_gpu=False,
                    )
                    res = drv.run_stage(bundle, ComputeSpec(provider=cloud_id), Path(tmp), log_cb=print, mock=False)
                    if res.status != "completed":
                        err_lower = (res.error_message or "").lower()
                        if any(k in err_lower for k in ("auth", "token", "credit", "fund", "billing", "permission", "quota", "not found", "not configured", "configure", "sky check", "install 'env_", "401", "402", "403")):
                            self._skip_or_fail(f"Cloud driver '{cloud_id}' skipped due to access/fund/setup constraint: {res.error_message}")
                    self.assertEqual(res.status, "completed", msg=res.error_message)

    def test_05_curated_4b_starter_models_smoke(self) -> None:
        if os.environ.get("RUN_STARTER_MODELS") != "1":
            self._skip_or_fail("Set RUN_STARTER_MODELS=1 to validate 4B starter models.")
        hf = HFHubClient()
        hf_before = _snapshot_hf_models()
        try:
            for model_id in STARTER_4B_MODELS:
                if not _selected(model_id):
                    continue
                with self.subTest(model=model_id):
                    with tempfile.TemporaryDirectory() as tmp:
                        res = hf.download_model(model_id, local_dir=Path(tmp) / "m", include="config.json", mock=False)
                        self.assertTrue(res.get("ok"), msg=str(res))
                        self.assertTrue((Path(tmp) / "m" / "config.json").exists())
        finally:
            _cleanup_new_hf_models(hf_before)


if __name__ == "__main__":
    unittest.main()
