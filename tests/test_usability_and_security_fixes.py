"""Regression tests for security, reliability, driver, and usability fixes."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
import urllib.error
import urllib.request

from smallerlm.cli import _normalize_preset, run_cli
from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle
from smallerlm.core.daemon.job_manager import DaemonJobManager
from smallerlm.core.daemon.server import DaemonConfig, DaemonServer
from smallerlm.core.dataset_studio.formatter import convert_row_format
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.eval.evaluator import run_evaluation
from smallerlm.core.mcp.builtin_search import fetch_webpage
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState


class TestSecurityAndSafetyFixes(unittest.TestCase):
    def test_daemon_blocks_cross_origin_and_omits_wildcard_cors(self) -> None:
        state = AppState(mock_mode=True)
        srv = DaemonServer(state, config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=False))
        url = srv.start()
        try:
            # GET health should not emit wildcard Access-Control-Allow-Origin: *
            with urllib.request.urlopen(f"{url}/api/v1/health", timeout=5) as resp:
                self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))

            # Cross-origin POST should be rejected with 403
            req = urllib.request.Request(
                f"{url}/api/v1/pipeline/plan",
                data=b"{}",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
        finally:
            srv.stop()

    def test_daemon_artifact_upload_rejects_traversal_and_tarslip(self) -> None:
        state = AppState(mock_mode=True)
        jm = DaemonJobManager(state)
        with self.assertRaises(ValueError):
            jm.save_uploaded_artifact("../escape", b"")

        # Build a tar with both a safe file and a ../ traversal entry
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            safe_data = b"hello"
            ti = tarfile.TarInfo("good.txt")
            ti.size = len(safe_data)
            tf.addfile(ti, io.BytesIO(safe_data))
            bad_data = b"pwned"
            ti_bad = tarfile.TarInfo("../evil.txt")
            ti_bad.size = len(bad_data)
            tf.addfile(ti_bad, io.BytesIO(bad_data))

        dest = jm.save_uploaded_artifact("safe_stage_test", buf.getvalue())
        self.assertTrue((dest / "good.txt").exists())
        self.assertFalse((dest.parent / "evil.txt").exists())

    def test_mcp_fetch_webpage_blocks_file_and_loopback(self) -> None:
        old = os.environ.pop("SMALLERLM_MCP_OFFLINE_MOCK", None)
        try:
            with self.assertRaises(ValueError):
                fetch_webpage("file:///etc/passwd")
            with self.assertRaises(ValueError):
                fetch_webpage("http://127.0.0.1:8765/api/v1/health")
        finally:
            if old is not None:
                os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = old

    def test_secret_store_redacts_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = SecretStore(path=Path(td) / "secrets.json")
            os.environ["RUNPOD_API_KEY"] = "rp_test_secret_value_12345"
            try:
                redacted = store.redact_text("Using key rp_test_secret_value_12345 for pod")
                self.assertNotIn("rp_test_secret_value_12345", redacted)
                self.assertIn("[REDACTED]", redacted)
            finally:
                os.environ.pop("RUNPOD_API_KEY", None)

    def test_delete_project_refuses_unsafe_directory(self) -> None:
        state = AppState(mock_mode=True)
        with self.assertRaises(ValueError):
            state.delete_project(output_dir=str(Path.home()), delete_files=True)


class TestCoreCliAndDaemonFixes(unittest.TestCase):
    def test_cli_preset_normalization_and_missing_project_fail_fast(self) -> None:
        self.assertEqual(_normalize_preset("fast"), "fast_draft")
        self.assertEqual(_normalize_preset("quality"), "max_quality")
        self.assertEqual(_normalize_preset("balanced"), "balanced")
        self.assertEqual(_normalize_preset("fast_draft"), "fast_draft")

        rc = run_cli(["--mock", "--project", "Z:/definitely_nonexistent_smallerlm_proj.json", "plan", "--json"])
        self.assertNotEqual(rc, 0)

    def test_daemon_log_ring_buffer_streams_past_5000_lines(self) -> None:
        state = AppState(mock_mode=True)
        jm = DaemonJobManager(state)
        job = jm.submit_stage(
            StageBundle(stage_id="log_ring_test", stage_name="Test", adapter_name="pare", env_name="", command=["echo", "ok"]),
            mock=True,
        )
        for i in range(5100):
            jm._append_log(job.job_id, f"line-{i}")
        chunk1 = jm.get_logs(job.job_id, offset=5050)
        self.assertGreater(len(chunk1["lines"]), 0)
        jm._append_log(job.job_id, "line-final")
        chunk2 = jm.get_logs(job.job_id, offset=chunk1["next_offset"])
        self.assertIn("line-final", chunk2["lines"])

    def test_daemon_datagen_dropped_rows_and_envs_installed_key(self) -> None:
        state = AppState(mock_mode=True)
        jm = DaemonJobManager(state)
        with tempfile.TemporaryDirectory() as td:
            res = jm.run_datagen_sync(
                {"recipe_type": "domain_series", "domain_description": "Test", "target_rows": 4, "enable_judge": False},
                out_dir=td,
            )
            self.assertEqual(res["kept_rows"], 4)
            self.assertEqual(res["dropped_rows"], 0)

        srv = DaemonServer(state, config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=False))
        url = srv.start()
        try:
            with urllib.request.urlopen(f"{url}/api/v1/envs", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(all(isinstance(e["installed"], bool) for e in data["envs"]))
        finally:
            srv.stop()

    def test_formatter_dpo_to_sharegpt_and_nemo(self) -> None:
        dpo_row = {"prompt": "What is 2+2?", "chosen": "4", "rejected": "5"}
        sg = convert_row_format(dpo_row, "sharegpt")
        self.assertEqual(sg["conversations"][0]["value"], "What is 2+2?")
        self.assertEqual(sg["conversations"][1]["value"], "4")
        nm = convert_row_format(dpo_row, "nemo")
        self.assertEqual(nm["input"], "What is 2+2?")
        self.assertEqual(nm["output"], "4")

    def test_eval_requires_urls_when_not_mock(self) -> None:
        with self.assertRaises(ValueError):
            run_evaluation(teacher_model="t", student_model="s", mock=False)


class TestDriverFixesAndExperimentalFlags(unittest.TestCase):
    def test_untested_drivers_marked_experimental(self) -> None:
        for drv_id in ("nemo", "distillkit", "nyuntam"):
            m = OPERATION_FACTORY.get_manifest(drv_id)
            self.assertIsNotNone(m)
            self.assertTrue(m.experimental, f"Operation driver {drv_id} should be marked experimental")
        for drv_id in ("hf_jobs", "modal", "runpod", "skypilot", "ssh"):
            m = COMPUTE_FACTORY.get_manifest(drv_id)
            self.assertIsNotNone(m)
            self.assertTrue(m.experimental, f"Compute driver {drv_id} should be marked experimental")
        vllm_m = SERVING_FACTORY.get_manifest("vllm")
        self.assertIsNotNone(vllm_m)
        self.assertTrue(vllm_m.experimental)

    def test_hf_jobs_check_auth_has_detail_key(self) -> None:
        drv = COMPUTE_FACTORY.create("hf_jobs")
        auth = drv.check_auth()
        self.assertIn("status", auth)
        self.assertIn("detail", auth)

    def test_nemo_driver_is_real_distillation_and_llamafactory_quotes_yaml(self) -> None:
        proj = ProjectConfig(base_model_id="Qwen/Qwen3-0.6B", dataset_path="C:\\Users\\test\\data.jsonl")
        nemo_drv = OPERATION_FACTORY.create("nemo")
        nemo_bundle = nemo_drv.build_stage_bundle(proj, "s0", "Qwen/Qwen3-0.6B", "out_dir", {}, smoke_test=True)
        self.assertIn("F.kl_div", nemo_bundle.files["run_nemo.py"])
        self.assertIn("encoding='utf-8'", nemo_bundle.files["run_nemo.py"])

        lf_drv = OPERATION_FACTORY.create("llamafactory")
        lf_bundle = lf_drv.build_stage_bundle(proj, "s0", "C:\\Models\\Qwen 3", "C:\\Out\\Dir", {}, smoke_test=True)
        yaml_txt = lf_bundle.files["llamafactory_train.yaml"]
        self.assertIn('model_name_or_path: "C:\\\\Models\\\\Qwen 3"', yaml_txt)

    def test_pare_driver_uses_float32_on_cpu_and_unties_embeddings(self) -> None:
        proj = ProjectConfig(base_model_id="Qwen/Qwen3-0.6B")
        pare_drv = OPERATION_FACTORY.create("pare")
        bundle = pare_drv.build_stage_bundle(proj, "s0", "Qwen/Qwen3-0.6B", "out", {}, smoke_test=True)
        script = bundle.files["run_pare.py"]
        self.assertIn("tie_word_embeddings", script)
        self.assertIn("cfg.get('device', 'cpu') == 'cpu'", script)

    def test_runpod_gpu_count_parsing(self) -> None:
        rp = COMPUTE_FACTORY.create("runpod")
        gpu_type, count = rp._parse_gpu_spec("4x NVIDIA H100 80GB")
        self.assertEqual(gpu_type, "NVIDIA H100 80GB")
        self.assertEqual(count, 4)


class TestDesktopGuiFixes(unittest.TestCase):
    def tearDown(self) -> None:
        import gc
        gc.collect()

    def test_daemon_view_cleanup_stops_daemon_attribute(self) -> None:
        import tkinter as tk
        from smallerlm.ui.view_daemon import DaemonView

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError:
            self.skipTest("No display available for Tkinter test.")
        try:
            state = AppState(mock_mode=True)
            view = DaemonView(root, state)
            srv = DaemonServer(state, config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=False))
            srv.start()
            view._daemon = srv
            self.assertTrue(srv.is_running)
            view.cleanup()
            self.assertFalse(srv.is_running)
            self.assertIsNone(view._daemon)
        finally:
            root.destroy()

    def test_step_inputs_commit_preserves_unsaved_edits(self) -> None:
        import tkinter as tk
        from smallerlm.ui.step_inputs import StepInputsView

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError:
            self.skipTest("No display available for Tkinter test.")
        try:
            state = AppState(mock_mode=True)
            view = StepInputsView(root, state)
            view.name_var.set("My Custom Project")
            view.model_var.set("Qwen/Qwen3-0.6B")
            view.commit()
            self.assertEqual(state.project.name, "My Custom Project")
            self.assertEqual(state.project.base_model_id, "Qwen/Qwen3-0.6B")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
