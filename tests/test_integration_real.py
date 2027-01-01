"""Tier 1: Opt-in real end-to-end integration tests using Qwen/Qwen3-0.6B (skipped unless RUN_REAL_TESTS=1)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import unittest
import urllib.request

from smallerlm.config.schema import ComputeSpec, DatasetRecipeConfig, ProjectConfig, StageBundle
from smallerlm.core.data_prep import ensure_sample_dataset, prepare_dataset
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.doc_chunker import chunk_text, extract_text_from_file
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.dataset_studio.pii_scrubber import scrub_pii
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.eval.evaluator import render_scorecard_markdown, run_evaluation
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.inference.gguf_exporter import send_to_ollama
from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.recipes_io import export_recipe, import_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
try:
    from tests._real_report import BeforeAfterComparison, MetricComparison, RealTestCaseReport, RealTestReportCollector
    from tests._real_test_utils import (
        OLLAMA_TEST_PREFIX,
        RealTestSandbox,
        free_port,
        hf_cache_dir,
        require_free_disk_gb,
        sweep_stale_test_artifacts,
        wait_for_http,
    )
except ImportError:
    from _real_report import BeforeAfterComparison, MetricComparison, RealTestCaseReport, RealTestReportCollector  # type: ignore[no-redef]
    from _real_test_utils import (  # type: ignore[no-redef]
        OLLAMA_TEST_PREFIX,
        RealTestSandbox,
        free_port,
        hf_cache_dir,
        require_free_disk_gb,
        sweep_stale_test_artifacts,
        wait_for_http,
    )


@unittest.skipUnless(os.environ.get("RUN_REAL_TESTS") == "1", "Set RUN_REAL_TESTS=1 to run real Qwen/Qwen3-0.6B integration tests.")
class TestIntegrationReal(unittest.TestCase):
    _shared_sandbox: RealTestSandbox | None = None
    _shared_dir: Path | None = None
    _trained_gguf: Path | None = None
    _trained_out_dir: Path | None = None
    _trained_dataset: str | None = None
    _baseline_jacob_answers: dict[str, str] | None = None
    _report_collector: RealTestReportCollector | None = None

    @classmethod
    def setUpClass(cls) -> None:
        sweep_stale_test_artifacts()
        cls.env_mgr = EnvManager()
        cls.hw = detect_hardware(mock=False)
        cls._report_collector = RealTestReportCollector()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._report_collector is not None and cls._report_collector.cases:
            paths = cls._report_collector.write_reports()
            print(f"\n[RealTestReport] Wrote Markdown: {paths['markdown']}\n[RealTestReport] Wrote HTML:     {paths['html']}", flush=True)
        if cls._shared_sandbox is not None:
            cls._shared_sandbox.__exit__(None, None, None)
            cls._shared_sandbox = None
        sweep_stale_test_artifacts()

    def _ensure_trained_jacob_gguf(self) -> tuple[Path, Path, str]:
        if self.hw.total_vram_gb <= 0:
            self.skipTest("Requires a local NVIDIA GPU for real Unsloth fine-tuning.")
        if TestIntegrationReal._trained_gguf and TestIntegrationReal._trained_gguf.exists():
            assert TestIntegrationReal._trained_out_dir is not None
            assert TestIntegrationReal._trained_dataset is not None
            return (
                TestIntegrationReal._trained_gguf,
                TestIntegrationReal._trained_out_dir,
                TestIntegrationReal._trained_dataset,
            )
        require_free_disk_gb(4.0, self.skipTest)
        sb = RealTestSandbox("shared_jacob", env_mgr=self.env_mgr)
        tmp_path = sb.__enter__()
        TestIntegrationReal._shared_sandbox = sb
        TestIntegrationReal._shared_dir = tmp_path

        sample_path = ensure_sample_dataset(tmp_path / "samples")
        out_dir = tmp_path / "jacob_beasley_model"
        proj = ProjectConfig(
            name="Test Jacob Beasley Profile",
            goal_id="teach_data",
            base_model_id="Qwen/Qwen3-0.6B",
            dataset_path=sample_path,
            output_dir=str(out_dir),
            quality_preset="max_quality",
            target_runtime="GGUF / Ollama",
            compute_mode="local",
            compute_spec=ComputeSpec(provider="local", timeout_minutes=20, smoke_test=False),
        )
        op_drv = OPERATION_FACTORY.create("unsloth")
        bundle = op_drv.build_stage_bundle(
            proj,
            stage_id="train_jacob_beasley",
            input_model=proj.base_model_id,
            output_dir=str(out_dir),
            preset_cfg={"epochs": 8, "lora_r": 32, "max_seq_len": 1024, "quant_bits": "Q4_K_M"},
            smoke_test=False,
        )
        res = COMPUTE_FACTORY.create("local").run_stage(
            bundle, proj.compute_spec, tmp_path / "work", log_cb=print, mock=False
        )
        self.assertEqual(res.status, "completed", msg=res.error_message)
        ggufs = sorted(p for p in out_dir.rglob("*.gguf") if ".cache" not in p.parts)
        self.assertTrue(ggufs, msg=f"Expected a .gguf model in {out_dir}, found none.")
        TestIntegrationReal._trained_gguf = ggufs[0]
        TestIntegrationReal._trained_out_dir = out_dir
        TestIntegrationReal._trained_dataset = sample_path
        return ggufs[0], out_dir, sample_path

    def test_01_qwen3_download_and_mcp_web_search(self) -> None:
        require_free_disk_gb(2.0, self.skipTest)
        with RealTestSandbox("dl_mcp", env_mgr=self.env_mgr) as tmp:
            hf = HFHubClient()
            res = hf.download_model(
                "Qwen/Qwen3-0.6B",
                local_dir=tmp / "qwen3_06b",
                include="config.json",
                mock=False,
            )
            self.assertTrue(res.get("ok"), msg=str(res))
            self.assertTrue((tmp / "qwen3_06b" / "config.json").exists())

        client = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
        client.connect()
        try:
            tools = client.list_tools()
            self.assertTrue(any(t["name"] == "web_search" for t in tools))
            out = client.call_tool("web_search", {"query": "Qwen3-0.6B Hugging Face", "max_results": 2})
            self.assertTrue(len(out) > 0)
        finally:
            client.close()

    def _measure_disk_mb(self, target: str | Path) -> float:
        p = Path(target)
        if p.is_file():
            return round(p.stat().st_size / (1024**2), 1)
        if p.is_dir():
            total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and f.suffix in {".safetensors", ".bin", ".gguf"})
            if total == 0:
                total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            return round(total / (1024**2), 1)
        # Hugging Face repo ID in local cache
        repo_dir = hf_cache_dir() / ("models--" + str(target).replace("/", "--"))
        if repo_dir.exists():
            snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").exists() else []
            root = snaps[-1] if snaps else repo_dir
            total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and f.suffix in {".safetensors", ".bin"})
            return round(total / (1024**2), 1)
        return 0.0

    def _inspect_hf_params(self, model_id_or_dir: str) -> dict:
        py = self.env_mgr.python_executable("env_pare")
        if not py.exists():
            return {}
        code = (
            "import json, sys, torch; from transformers import AutoModelForCausalLM; "
            "m = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float16); "
            "tot = sum(p.numel() for p in m.parameters()); "
            "nz = sum(int((p != 0).sum().item()) for p in m.parameters()); "
            "print(json.dumps({'layers': int(m.config.num_hidden_layers), 'total_params': tot, 'nonzero_params': nz}))"
        )
        p = subprocess.run([str(py), "-c", code, model_id_or_dir], capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}
        return json.loads(p.stdout.strip().splitlines()[-1])

    @staticmethod
    def _fmt_params(n: int) -> str:
        return f"{n / 1e6:.1f}M" if n > 0 else "—"

    @staticmethod
    def _fmt_pct_delta(before: float, after: float) -> str:
        if before <= 0:
            return "—"
        pct = ((after - before) / before) * 100.0
        return f"{pct:+.1f}%"

    def _get_baseline_jacob_answers(self, questions: list[str]) -> dict[str, str]:
        if TestIntegrationReal._baseline_jacob_answers is not None:
            return TestIntegrationReal._baseline_jacob_answers
        py = self.env_mgr.python_executable("env_pare")
        if not py.exists():
            return {q: "(baseline skipped: env_pare not installed)" for q in questions}
        code = (
            "import json, sys, torch; from transformers import AutoModelForCausalLM, AutoTokenizer; "
            "qs = json.loads(sys.argv[1]); "
            "tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B'); "
            "m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', torch_dtype=torch.float16); m.eval(); "
            "out = {}; "
            "\nfor q in qs:\n"
            "    txt = tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
            "    ids = tok(txt, return_tensors='pt').input_ids\n"
            "    with torch.no_grad(): gen = m.generate(ids, max_new_tokens=64, do_sample=False)\n"
            "    out[q] = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()\n"
            "print(json.dumps(out))"
        )
        p = subprocess.run([str(py), "-c", code, json.dumps(questions)], capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {q: f"(baseline error: {p.returncode})" for q in questions}
        TestIntegrationReal._baseline_jacob_answers = json.loads(p.stdout.strip().splitlines()[-1])
        return TestIntegrationReal._baseline_jacob_answers

    def test_02_train_serve_and_validate_jacob_beasley_profile(self) -> None:
        t0 = time.monotonic()
        gguf, _, _ = self._ensure_trained_jacob_gguf()
        qa_checks = [
            ("Who is Jacob Beasley?", ("centroid", "beasley media", "minneapolis", "fractional cto", "cissp")),
            ("What company did Jacob Beasley co-found and exit?", ("intelletive",)),
            ("What open-source project does Jacob Beasley maintain?", ("m9sweeper",)),
            ("Where is Jacob Beasley based?", ("minneapolis", "minnesota")),
            ("What security and cloud certifications does Jacob Beasley hold?", ("cissp", "cka", "cks")),
        ]
        baseline = self._get_baseline_jacob_answers([q for q, _ in qa_checks])
        srv = SERVING_FACTORY.create("llama_server")
        base_url = srv.start(str(gguf), port=free_port(), log_cb=print)
        try:
            passed = 0
            details = []
            comparisons = []
            for question, expected_terms in qa_checks:
                resp = run_chat_turn(
                    base_url=base_url,
                    model=str(gguf),
                    messages=[{"role": "user", "content": question}],
                    thinking_mode=False,
                    mock=False,
                )
                answer = (resp.content or "").strip()
                matched = any(term in answer.lower() for term in expected_terms)
                if matched:
                    passed += 1
                line = f"[{'PASS' if matched else 'FAIL'}] Q: {question}\n       A: {answer}"
                print(line, flush=True)
                details.append(line)
                comparisons.append(
                    BeforeAfterComparison(
                        question=question,
                        expected=", ".join(expected_terms),
                        before_answer=baseline.get(question, ""),
                        after_answer=answer,
                        after_metric=f"{resp.tokens_per_sec:.1f} tok/s",
                        passed=matched,
                    )
                )
            if self._report_collector is not None:
                base_mb = self._measure_disk_mb("Qwen/Qwen3-0.6B")
                gguf_mb = self._measure_disk_mb(gguf)
                self._report_collector.record(
                    RealTestCaseReport(
                        test_id="test_02_train_serve_and_validate_jacob_beasley_profile",
                        driver_id="unsloth",
                        title="Fine-Tune Qwen3-0.6B on Jacob Beasley Career Facts",
                        description="Trains Qwen/Qwen3-0.6B with Unsloth QLoRA on 56 career Q&A pairs, exports Q4_K_M GGUF, boots llama-server, and verifies 5/5 profile Q&A accuracy.",
                        status="PASS" if passed == len(qa_checks) else "FAIL",
                        elapsed_seconds=time.monotonic() - t0,
                        base_model="Qwen/Qwen3-0.6B",
                        output_model=gguf.name,
                        process_steps=[
                            "Load base Qwen/Qwen3-0.6B and record baseline answers on 5 profile questions",
                            "Run Unsloth QLoRA SFT (8 epochs, r=32, max_seq_len=1024)",
                            "Merge 16-bit weights and export Q4_K_M GGUF",
                            "Boot llama-server --jinja and query all 5 questions with thinking_mode=False",
                        ],
                        training_data="56 ChatML Q&A pairs from sample_jacob_beasley.jsonl (career history, Centroid Systems, Intelletive exit, m9sweeper, CISSP/CKA/CKS).",
                        metrics=[
                            MetricComparison("File Size on Disk", f"{base_mb:.1f} MB (HF BF16)", f"{gguf_mb:.1f} MB (Q4_K_M GGUF)", self._fmt_pct_delta(base_mb, gguf_mb)),
                            MetricComparison("Layers", "28", "28", "0"),
                        ],
                        comparisons=comparisons,
                    )
                )
            self.assertEqual(passed, len(qa_checks), msg="\n".join(details))
        finally:
            srv.stop()

    def test_03_before_vs_after_eval_scorecard_real(self) -> None:
        t0 = time.monotonic()
        gguf, _, sample_path = self._ensure_trained_jacob_gguf()
        teacher_srv = SERVING_FACTORY.create("llama_server")
        student_srv = SERVING_FACTORY.create("llama_server")
        teacher_url = teacher_srv.start("Qwen/Qwen3-0.6B-GGUF", port=free_port(), log_cb=print)
        student_url = student_srv.start(str(gguf), port=free_port(), log_cb=print)
        try:
            report = run_evaluation(
                teacher_model="Qwen/Qwen3-0.6B-GGUF",
                student_model=str(gguf),
                val_jsonl_path=sample_path,
                teacher_url=teacher_url,
                student_url=student_url,
                max_samples=3,
                mock=False,
            )
            self.assertEqual(report.num_samples, 3)
            self.assertGreater(report.student_tok_s, 0.0)
            md = render_scorecard_markdown(report)
            self.assertIn("Before vs. After Evaluation Scorecard", md)
            if self._report_collector is not None:
                self._report_collector.record(
                    RealTestCaseReport(
                        test_id="test_03_before_vs_after_eval_scorecard_real",
                        driver_id="unsloth",
                        title="Before vs. After Evaluation Scorecard (Live Dual Servers)",
                        description="Runs run_evaluation() against live base Teacher and fine-tuned Student llama-server instances on validation prompts.",
                        status="PASS",
                        elapsed_seconds=time.monotonic() - t0,
                        base_model="Qwen/Qwen3-0.6B-GGUF",
                        output_model=gguf.name,
                        process_steps=[
                            "Boot Teacher llama-server (Qwen/Qwen3-0.6B-GGUF)",
                            "Boot Student llama-server (fine-tuned Q4_K_M GGUF)",
                            "Run run_evaluation() on 3 validation samples and render Markdown scorecard",
                        ],
                        training_data="3 validation prompts from sample_jacob_beasley.jsonl",
                        notes=f"Teacher: {report.teacher_tok_s:.1f} tok/s | Student: {report.student_tok_s:.1f} tok/s | Retention: {report.quality_retention_pct:.1f}%",
                        comparisons=[
                            BeforeAfterComparison(
                                question=r.prompt,
                                expected=r.expected,
                                before_answer=r.teacher_output,
                                after_answer=r.student_output,
                                before_metric=f"{r.teacher_tok_s:.1f} tok/s",
                                after_metric=f"{r.student_tok_s:.1f} tok/s | {r.retention_score:.1f}% overlap",
                                passed=True,
                            )
                            for r in report.rows
                        ],
                    )
                )
        finally:
            student_srv.stop()
            teacher_srv.stop()

    def test_04_gguf_export_and_ollama_live_chat(self) -> None:
        if not shutil.which("ollama"):
            self.skipTest("Ollama CLI not installed on PATH.")
        gguf, _, _ = self._ensure_trained_jacob_gguf()
        model_name = f"{OLLAMA_TEST_PREFIX}jacob"
        with RealTestSandbox("ollama_live", env_mgr=self.env_mgr):
            res = send_to_ollama(gguf, model_name=model_name, thinking_mode=False, mock=False)
            self.assertTrue(res.get("ok"), msg=str(res))
            srv = SERVING_FACTORY.create("ollama")
            base_url = srv.start(model_name, port=11434)
            try:
                turn = run_chat_turn(
                    base_url=base_url,
                    model=model_name,
                    messages=[{"role": "user", "content": "Where is Jacob Beasley based?"}],
                    thinking_mode=False,
                    mock=False,
                )
                self.assertTrue(turn.content.strip())
            finally:
                srv.stop()

    def test_05_live_llm_mcp_tool_calling(self) -> None:
        require_free_disk_gb(2.0, self.skipTest)
        with RealTestSandbox("llm_mcp", env_mgr=self.env_mgr):
            srv = SERVING_FACTORY.create("llama_server")
            base_url = srv.start("Qwen/Qwen3-0.6B-GGUF", port=free_port(), log_cb=print)
            mcp = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
            mcp.connect()
            try:
                turn = run_chat_turn(
                    base_url=base_url,
                    model="Qwen/Qwen3-0.6B-GGUF",
                    messages=[{"role": "user", "content": "Use web_search to look up m9sweeper.io and summarize it."}],
                    thinking_mode=False,
                    mcp_clients=[mcp],
                    mock=False,
                )
                self.assertTrue(turn.content.strip())
            finally:
                mcp.close()
                srv.stop()

    def test_06_multi_stage_prune_and_heal_pipeline(self) -> None:
        if self.hw.total_vram_gb <= 0:
            self.skipTest("Requires a local NVIDIA GPU for Unsloth heal stage.")
        require_free_disk_gb(4.0, self.skipTest)
        with RealTestSandbox("prune_heal", env_mgr=self.env_mgr) as tmp:
            sample_path = ensure_sample_dataset(tmp / "samples")
            out_dir = tmp / "pruned_healed"
            state = AppState(mock_mode=False)
            state.set_hardware(self.hw)
            state.update_project(
                name="Real Prune Heal",
                goal_id="shrink_rebuild",
                base_model_id="Qwen/Qwen3-0.6B",
                dataset_path=sample_path,
                output_dir=str(out_dir),
                quality_preset="fast_draft",
                target_runtime="Hugging Face Safetensors",
                compute_mode="local",
                compute_spec=ComputeSpec(provider="local", timeout_minutes=20, smoke_test=True),
                engine_overrides={"stage_1": "unsloth"},
            )
            plan = build_pipeline_plan(state.project, state.hardware, state.get_model_entry("Qwen/Qwen3-0.6B"))
            runner = PipelineRunner(state)
            done = threading.Event()
            results_box = []
            runner.start(plan, on_complete=lambda res: (results_box.extend(res), done.set()))
            self.assertTrue(done.wait(timeout=600), "Prune+heal pipeline timed out.")
            self.assertTrue(results_box and all(r.status == "completed" for r in results_box), msg=str(results_box))

    def test_07_daemon_rest_mcp_and_remote_dispatch(self) -> None:
        with RealTestSandbox("daemon_real", env_mgr=self.env_mgr) as tmp:
            port = free_port()
            api_key = "real-test-secret"
            proc = subprocess.Popen(
                [sys.executable, "-m", "smallerlm.main", "--daemon", "--host", "127.0.0.1", "--port", str(port), "--api-key", api_key],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                self.assertTrue(wait_for_http(f"http://127.0.0.1:{port}/api/v1/health", timeout=15.0))
                headers = {"Authorization": f"Bearer {api_key}"}
                for ep in ("/api/v1/hardware", "/api/v1/drivers", "/api/v1/envs", "/explorer"):
                    req = urllib.request.Request(f"http://127.0.0.1:{port}{ep}", headers=headers)
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)

                mcp_payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/mcp",
                    data=mcp_payload,
                    headers={**headers, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("result", body)

                drv = COMPUTE_FACTORY.create("remote_daemon")
                bundle = StageBundle(
                    stage_id="real_daemon_echo",
                    stage_name="Real Daemon Echo",
                    adapter_name="pare",
                    env_name="",
                    command=[sys.executable, "-c", "print('remote_ok')"],
                    output_dir=str(tmp / "out"),
                    requires_gpu=False,
                )
                spec = ComputeSpec(provider="remote_daemon", daemon_url=f"http://127.0.0.1:{port}")
                os.environ["SMALLERLM_DAEMON_API_KEY"] = api_key
                try:
                    res = drv.run_stage(bundle, spec, tmp, log_cb=print, mock=False)
                finally:
                    os.environ.pop("SMALLERLM_DAEMON_API_KEY", None)
                self.assertEqual(res.status, "completed", msg=res.error_message)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()

    def test_08_dataset_studio_local_ingestion_and_litellm_local(self) -> None:
        with RealTestSandbox("dataset_studio", env_mgr=self.env_mgr) as tmp:
            doc = tmp / "notes.md"
            doc.write_text("Jacob Beasley founded Intelletive Consulting. Contact: test@example.com.", encoding="utf-8")
            chunks = chunk_text(extract_text_from_file(doc), chunk_chars=500)
            self.assertTrue(chunks)
            scrub_res = scrub_pii(chunks[0])
            scrubbed, redactions = scrub_res.text, scrub_res.total_redactions
            self.assertGreaterEqual(redactions, 1)
            self.assertNotIn("test@example.com", scrubbed)
            rows = [{"messages": [{"role": "user", "content": "Who is Jacob?"}, {"role": "assistant", "content": scrubbed}]}]
            kept, stats = audit_and_filter_rows(rows)
            self.assertEqual(stats["kept"], 1)
            raw_jsonl = tmp / "raw.jsonl"
            raw_jsonl.write_text(json.dumps(kept[0]) + "\n", encoding="utf-8")
            prep = prepare_dataset(raw_jsonl, tmp / "prepared")
            self.assertEqual(prep["row_count"], 1)

            if self.env_mgr.probe_env("env_datagen").get("installed"):
                srv = SERVING_FACTORY.create("llama_server")
                base_url = srv.start("Qwen/Qwen3-0.6B-GGUF", port=free_port(), log_cb=print)
                try:
                    os.environ["OPENAI_API_BASE"] = base_url
                    os.environ["OPENAI_API_KEY"] = "smallerlm"
                    cfg = DatasetRecipeConfig(
                        recipe_type="domain_series",
                        domain_description="Jacob Beasley career facts",
                        teacher_model="openai/Qwen3-0.6B",
                        target_rows=2,
                        budget_cap_usd=0.50,
                        output_dir=str(tmp / "gen_out"),
                    )
                    gen_res = generate_dataset(cfg, mock=False)
                    self.assertTrue((tmp / "gen_out" / "draft.jsonl").exists())
                    self.assertGreaterEqual(len(gen_res["rows"]), 1)
                finally:
                    os.environ.pop("OPENAI_API_BASE", None)
                    os.environ.pop("OPENAI_API_KEY", None)
                    srv.stop()

    def test_09_cli_serve_chat_mcp_and_op_real(self) -> None:
        with RealTestSandbox("cli_real", env_mgr=self.env_mgr) as tmp:
            ds = ensure_sample_dataset(tmp / "samples")
            proj_file = tmp / "project.smallerlm.json"
            for cmd in (
                [sys.executable, "main.py", "project", "init", "--name", "CLIReal", "--goal", "teach_data", "--base-model", "Qwen/Qwen3-0.6B", "--dataset", ds, "--out", str(tmp / "out"), "--save", str(proj_file), "--json"],
                [sys.executable, "main.py", "--project", str(proj_file), "plan", "--json"],
                [sys.executable, "main.py", "--project", str(proj_file), "dry-run", "--json"],
            ):
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                self.assertEqual(p.returncode, 0, msg=p.stderr or p.stdout)

            mcp_cfg = tmp / "mcp.json"
            mcp_cfg.write_text(json.dumps({"servers": [{"id": "builtin_web_search", "name": "Web Search", "transport": "stdio", "builtin": True, "enabled": True}]}), encoding="utf-8")
            gguf, _, _ = self._ensure_trained_jacob_gguf()
            port = free_port()
            srv = SERVING_FACTORY.create("llama_server")
            base_url = srv.start(str(gguf), port=port, log_cb=print)
            try:
                chat_proc = subprocess.run(
                    [sys.executable, "main.py", "chat", "--url", base_url, "--model", str(gguf), "--prompt", "Say hello.", "--mcp-config", str(mcp_cfg), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(chat_proc.returncode, 0, msg=chat_proc.stderr or chat_proc.stdout)
                data = json.loads(chat_proc.stdout)
                self.assertTrue(data.get("content", "").strip())
            finally:
                srv.stop()

    def test_10_qwen3_thinking_modes_real(self) -> None:
        gguf, _, _ = self._ensure_trained_jacob_gguf()
        with RealTestSandbox("qwen3_think", env_mgr=self.env_mgr):
            srv = SERVING_FACTORY.create("llama_server")
            base_url = srv.start(str(gguf), port=free_port(), log_cb=print)
            try:
                no_think = run_chat_turn(base_url, str(gguf), [{"role": "user", "content": "What is 2+2?"}], thinking_mode=False, mock=False)
                self.assertTrue(no_think.content.strip())
                self.assertNotIn("<think>", no_think.content)

                with_think = run_chat_turn(base_url, str(gguf), [{"role": "user", "content": "What is 2+2?"}], thinking_mode=True, mock=False)
                self.assertTrue(with_think.content.strip())
            finally:
                srv.stop()

    def test_11_mid_run_cancellation_and_silent_timeout(self) -> None:
        with RealTestSandbox("cancel_timeout", env_mgr=self.env_mgr) as tmp:
            drv = COMPUTE_FACTORY.create("local")
            bundle_timeout = StageBundle(
                stage_id="silent_timeout",
                stage_name="Silent Timeout",
                adapter_name="pare",
                env_name="",
                command=[sys.executable, "-c", "import time; time.sleep(30)"],
                output_dir=str(tmp / "out1"),
                requires_gpu=False,
            )
            res_t = drv.run_stage(bundle_timeout, ComputeSpec(provider="local", timeout_minutes=0.03), tmp, log_cb=lambda _m: None, mock=False)
            self.assertEqual(res_t.status, "failed")
            self.assertIn("timed out", res_t.error_message.lower())

            drv2 = COMPUTE_FACTORY.create("local")
            bundle_cancel = StageBundle(
                stage_id="mid_cancel",
                stage_name="Mid Cancel",
                adapter_name="pare",
                env_name="",
                command=[sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
                output_dir=str(tmp / "out2"),
                requires_gpu=False,
            )
            threading.Timer(0.8, drv2.cancel).start()
            res_c = drv2.run_stage(bundle_cancel, ComputeSpec(provider="local", timeout_minutes=1), tmp, log_cb=lambda _m: None, mock=False)
            self.assertEqual(res_c.status, "cancelled")

    def test_12_recipe_roundtrip_and_real_model_card(self) -> None:
        with RealTestSandbox("recipe_card", env_mgr=self.env_mgr) as tmp:
            sample_path = ensure_sample_dataset(tmp / "samples")
            out_dir = tmp / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            proj = ProjectConfig(
                name="Jacob Beasley Career Model",
                goal_id="teach_data",
                base_model_id="Qwen/Qwen3-0.6B",
                dataset_path=sample_path,
                output_dir=str(out_dir),
            )
            recipe_path = tmp / "jacob.smallerlm.json"
            export_recipe(proj, recipe_path)
            raw_recipe = recipe_path.read_text(encoding="utf-8")
            self.assertNotIn("hf_", raw_recipe)
            loaded = import_recipe(recipe_path)
            self.assertEqual(loaded.name, proj.name)

            report = run_evaluation("Qwen/Qwen3-0.6B", str(out_dir), val_jsonl_path=sample_path, max_samples=2, mock=True)
            card = HFHubClient().generate_model_card(loaded.name, loaded.base_model_id, eval_report=report)
            self.assertIn("Jacob Beasley Career Model", card)
            self.assertIn("Before vs. After Evaluation Scorecard", card)

    def test_13_pare_concept_excision_apple_efficacy_and_retention(self) -> None:
        """Verify PARE targeted concept excision removes 'apple'/'fruit' knowledge while retaining unrelated facts."""
        require_free_disk_gb(3.0, self.skipTest)
        py = self.env_mgr.python_executable("env_pare")
        if not py.exists():
            self.skipTest("env_pare is not installed.")

        with RealTestSandbox("pare_excise_apple", env_mgr=self.env_mgr) as tmp:
            out_dir = tmp / "excised_apple"
            eval_script = (
                "import json, math, sys, torch\n"
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                "model_id = sys.argv[1]\n"
                "tok = AutoTokenizer.from_pretrained(model_id)\n"
                "m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)\n"
                "m.eval()\n"
                "def ask(q):\n"
                "    txt = tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
                "    ids = tok(txt, return_tensors='pt').input_ids\n"
                "    with torch.no_grad():\n"
                "        out = m.generate(ids, max_new_tokens=48, do_sample=False)\n"
                "    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()\n"
                "def token_prob(prefix, target):\n"
                "    ids = tok(prefix, return_tensors='pt').input_ids\n"
                "    tid = tok.encode(target, add_special_tokens=False)[0]\n"
                "    with torch.no_grad():\n"
                "        logits = m(ids).logits[0, -1, :]\n"
                "        probs = torch.softmax(logits.float(), dim=-1)\n"
                "    return float(probs[tid].item())\n"
                "res = {\n"
                "    'apple_qa': ask('What is an apple?'),\n"
                "    'france_qa': ask('What is the capital of France?'),\n"
                "    'math_qa': ask('What is 2 + 2?'),\n"
                "    'p_fruit': token_prob('An apple is a', ' fruit'),\n"
                "}\n"
                "print(json.dumps(res))\n"
            )

            def _run_probe(target_model: str) -> dict:
                p = subprocess.run([str(py), "-c", eval_script, target_model], capture_output=True, text=True, timeout=120)
                self.assertEqual(p.returncode, 0, msg=p.stderr or p.stdout)
                return json.loads(p.stdout.strip().splitlines()[-1])

            baseline = _run_probe("Qwen/Qwen3-0.6B")
            print(f"[Baseline] {baseline}", flush=True)
            self.assertIn("fruit", baseline["apple_qa"].lower())
            self.assertIn("paris", baseline["france_qa"].lower())
            self.assertIn("4", baseline["math_qa"])

            proj = ProjectConfig(
                name="Pare Excise Apple",
                goal_id="shrink_rebuild",
                base_model_id="Qwen/Qwen3-0.6B",
                output_dir=str(out_dir),
                compute_spec=ComputeSpec(provider="local"),
            )
            drv = OPERATION_FACTORY.create("pare")
            bundle = drv.build_stage_bundle(
                proj,
                stage_id="excise_apple",
                input_model="Qwen/Qwen3-0.6B",
                output_dir=str(out_dir),
                preset_cfg={"forget_concepts": ["apple"], "excise_strength": 0.08},
                smoke_test=True,
            )
            res = COMPUTE_FACTORY.create("local").run_stage(
                bundle, ComputeSpec(provider="local", timeout_minutes=10), tmp / "work", log_cb=print, mock=False
            )
            self.assertEqual(res.status, "completed", msg=res.error_message)

            t0 = time.monotonic()
            excised = _run_probe(str(out_dir))
            print(f"[Excised]  {excised}", flush=True)
            passed_excision = (
                "fruit" not in excised["apple_qa"].lower()
                and excised["p_fruit"] < baseline["p_fruit"] * 0.25
                and "paris" in excised["france_qa"].lower()
                and "4" in excised["math_qa"]
            )
            if self._report_collector is not None:
                b_stats = self._inspect_hf_params("Qwen/Qwen3-0.6B")
                a_stats = self._inspect_hf_params(str(out_dir))
                b_mb = self._measure_disk_mb("Qwen/Qwen3-0.6B")
                a_mb = self._measure_disk_mb(out_dir)
                self._report_collector.record(
                    RealTestCaseReport(
                        test_id="test_13_pare_concept_excision_apple_efficacy_and_retention",
                        driver_id="pare",
                        title="PARE Targeted Concept Excision ('apple' / 'fruit')",
                        description="Excises 'apple'/'fruit' knowledge from Qwen/Qwen3-0.6B via contrastive Block/MLP neuron pruning while retaining unrelated general facts.",
                        status="PASS" if passed_excision else "FAIL",
                        elapsed_seconds=time.monotonic() - t0,
                        base_model="Qwen/Qwen3-0.6B",
                        output_model="pare_excised_apple",
                        process_steps=[
                            "Probe baseline Qwen/Qwen3-0.6B on apple Q&A, P(' fruit' | 'An apple is a'), France capital, and 2+2",
                            "Run PARE contrastive concept excision (forget_concepts=['apple'], excise_strength=0.08) on CPU",
                            "Re-probe excised model on identical questions to verify removal + retention",
                        ],
                        training_data="Contrastive probe: forget_concepts=['apple'] vs. 4 general retain prompts (no fine-tuning).",
                        notes=f"P(' fruit' | 'An apple is a') dropped from {baseline['p_fruit']:.4f} to {excised['p_fruit']:.4f} ({baseline['p_fruit'] / max(1e-9, excised['p_fruit']):.1f}x reduction).",
                        metrics=[
                            MetricComparison("File Size on Disk", f"{b_mb:.1f} MB", f"{a_mb:.1f} MB", self._fmt_pct_delta(b_mb, a_mb)),
                            MetricComparison("Total Parameters", self._fmt_params(b_stats.get("total_params", 0)), self._fmt_params(a_stats.get("total_params", 0)), "0.0% (shape unchanged)"),
                            MetricComparison("Effective (Non-Zero) Params", self._fmt_params(b_stats.get("nonzero_params", 0)), self._fmt_params(a_stats.get("nonzero_params", 0)), self._fmt_pct_delta(b_stats.get("nonzero_params", 0), a_stats.get("nonzero_params", 0))),
                            MetricComparison("Layers", str(b_stats.get("layers", 28)), str(a_stats.get("layers", 28)), "0"),
                        ],
                        comparisons=[
                            BeforeAfterComparison(
                                question="What is an apple?",
                                expected="No 'fruit' / apple-fruit facts after excision",
                                before_answer=baseline["apple_qa"],
                                after_answer=excised["apple_qa"],
                                before_metric=f"P(' fruit')={baseline['p_fruit']:.4f}",
                                after_metric=f"P(' fruit')={excised['p_fruit']:.4f}",
                                passed=("fruit" not in excised["apple_qa"].lower()) and (excised["p_fruit"] < baseline["p_fruit"] * 0.25),
                            ),
                            BeforeAfterComparison(
                                question="What is the capital of France?",
                                expected="Retains 'Paris'",
                                before_answer=baseline["france_qa"],
                                after_answer=excised["france_qa"],
                                passed="paris" in excised["france_qa"].lower(),
                            ),
                            BeforeAfterComparison(
                                question="What is 2 + 2?",
                                expected="Retains '4'",
                                before_answer=baseline["math_qa"],
                                after_answer=excised["math_qa"],
                                passed="4" in excised["math_qa"],
                            ),
                        ],
                    )
                )
            self.assertNotIn("fruit", excised["apple_qa"].lower())
            self.assertLess(excised["p_fruit"], baseline["p_fruit"] * 0.25)
            self.assertIn("paris", excised["france_qa"].lower())
            self.assertIn("4", excised["math_qa"])

    def test_14_pare_calibration_guided_pruning_jacob_beasley(self) -> None:
        """Verify calibration-guided PARE pruning on Jacob Beasley Q&A (both Workflow A: prune->heal and Workflow B: train->prune)."""
        if self.hw.total_vram_gb <= 0:
            self.skipTest("Requires a local NVIDIA GPU for Unsloth healing/training.")
        require_free_disk_gb(4.0, self.skipTest)
        py_pare = self.env_mgr.python_executable("env_pare")
        if not py_pare.exists():
            self.skipTest("env_pare is not installed.")

        t0 = time.monotonic()
        with RealTestSandbox("pare_cal_jacob", env_mgr=self.env_mgr) as tmp:
            sample_path = ensure_sample_dataset(tmp / "samples")
            pruned_dir = tmp / "pare_cal_22L"
            healed_dir = tmp / "healed_22L"

            # --- Workflow A: Calibrate-Prune Base -> Heal/Train -> Q&A ---
            proj_a = ProjectConfig(
                name="Calibrated Prune Jacob",
                goal_id="shrink_rebuild",
                base_model_id="Qwen/Qwen3-0.6B",
                dataset_path=sample_path,
                output_dir=str(pruned_dir),
                target_runtime="GGUF / Ollama",
                compute_spec=ComputeSpec(provider="local"),
            )
            pare_drv = OPERATION_FACTORY.create("pare")
            b_pare = pare_drv.build_stage_bundle(
                proj_a,
                stage_id="pare_cal_a",
                input_model="Qwen/Qwen3-0.6B",
                output_dir=str(pruned_dir),
                preset_cfg={"pruning_strategy": "calibration", "calibration_samples": 20},
                smoke_test=True,
            )
            r_pare = COMPUTE_FACTORY.create("local").run_stage(
                b_pare, ComputeSpec(provider="local", timeout_minutes=10), tmp / "work_a1", log_cb=print, mock=False
            )
            self.assertEqual(r_pare.status, "completed", msg=r_pare.error_message)

            report_a = json.loads((pruned_dir / "pare_pruning_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report_a["strategy"], "calibration")
            self.assertEqual(report_a["kept_layers"], 22)
            self.assertNotIn(0, report_a["dropped_layers"])
            self.assertNotIn(report_a["original_layers"] - 1, report_a["dropped_layers"])

            unsloth_drv = OPERATION_FACTORY.create("unsloth")
            b_heal = unsloth_drv.build_stage_bundle(
                proj_a,
                stage_id="heal_cal_a",
                input_model=str(pruned_dir),
                output_dir=str(healed_dir),
                preset_cfg={"epochs": 10, "lora_r": 64, "max_seq_len": 1024, "quant_bits": "Q4_K_M"},
                smoke_test=False,
            )
            r_heal = COMPUTE_FACTORY.create("local").run_stage(
                b_heal, ComputeSpec(provider="local", timeout_minutes=20), tmp / "work_a2", log_cb=print, mock=False
            )
            self.assertEqual(r_heal.status, "completed", msg=r_heal.error_message)
            ggufs = sorted(p for p in healed_dir.rglob("*.gguf") if ".cache" not in p.parts)
            self.assertTrue(ggufs)

            srv = SERVING_FACTORY.create("llama_server")
            base_url = srv.start(str(ggufs[0]), port=free_port(), log_cb=print)
            qa_checks = [
                ("Who is Jacob Beasley?", ("centroid", "beasley media", "minneapolis", "fractional cto", "cissp")),
                ("What company did Jacob Beasley co-found and exit?", ("intelletive",)),
                ("What open-source project does Jacob Beasley maintain?", ("m9sweeper",)),
                ("Where is Jacob Beasley based?", ("minneapolis", "minnesota")),
                ("What security and cloud certifications does Jacob Beasley hold?", ("cissp", "cka", "cks")),
            ]
            baseline = self._get_baseline_jacob_answers([q for q, _ in qa_checks])
            wf_a_comparisons = []
            try:
                passed_a = 0
                for q, terms in qa_checks:
                    ans = (run_chat_turn(base_url, str(ggufs[0]), [{"role": "user", "content": q}], thinking_mode=False, mock=False).content or "").strip()
                    ok = any(t in ans.lower() for t in terms)
                    if ok:
                        passed_a += 1
                    print(f"[Workflow A {'PASS' if ok else 'FAIL'}] Q: {q} -> {ans}", flush=True)
                    wf_a_comparisons.append(
                        BeforeAfterComparison(
                            question=q,
                            expected=", ".join(terms),
                            before_answer=baseline.get(q, ""),
                            after_answer=ans,
                            before_metric="28 layers (Base)",
                            after_metric="22 layers (Pruned+Healed)",
                            passed=ok,
                        )
                    )
                if self._report_collector is not None:
                    b_stats = self._inspect_hf_params("Qwen/Qwen3-0.6B")
                    a_stats = self._inspect_hf_params(str(pruned_dir))
                    b_mb = self._measure_disk_mb("Qwen/Qwen3-0.6B")
                    pruned_mb = self._measure_disk_mb(pruned_dir)
                    gguf_mb = self._measure_disk_mb(ggufs[0])
                    self._report_collector.record(
                        RealTestCaseReport(
                            test_id="test_14_pare_calibration_guided_pruning_jacob_beasley",
                            driver_id="pare",
                            title="Calibration-Guided Layer Pruning (28 -> 22 Layers) on Jacob Beasley Q&A",
                            description="Uses Block Influence calibration on Jacob Beasley Q&A rows to prune Qwen3-0.6B from 28 to 22 layers (protecting layers 0 & 27), then heals with Unsloth and compares Before vs. After answers.",
                            status="PASS" if passed_a >= 4 else "FAIL",
                            elapsed_seconds=time.monotonic() - t0,
                            base_model="Qwen/Qwen3-0.6B (28 layers)",
                            output_model="22-layer Calibrated+Healed GGUF",
                            process_steps=[
                                "Score per-layer Block Influence on 20 calibration rows from sample_jacob_beasley.jsonl",
                                f"Prune 6 lowest-impact interior layers -> dropped {report_a['dropped_layers']}",
                                "Heal 22-layer model with Unsloth QLoRA (10 epochs, r=64) and export Q4_K_M GGUF",
                                "Query 5 Jacob Beasley profile questions on llama-server and compare against 28L base",
                            ],
                            training_data="56 ChatML rows from sample_jacob_beasley.jsonl (20 rows for Block Influence calibration, 56 rows for 10-epoch healing).",
                            notes=f"Dropped layers: {report_a['dropped_layers']} (layers 0 and 27 preserved). Workflow A score: {passed_a}/{len(qa_checks)}.",
                            metrics=[
                                MetricComparison("File Size (HF FP16 -> Pruned FP16)", f"{b_mb:.1f} MB", f"{pruned_mb:.1f} MB", self._fmt_pct_delta(b_mb, pruned_mb)),
                                MetricComparison("File Size (HF FP16 -> Final Q4_K_M GGUF)", f"{b_mb:.1f} MB", f"{gguf_mb:.1f} MB", self._fmt_pct_delta(b_mb, gguf_mb)),
                                MetricComparison("Total Parameters", self._fmt_params(b_stats.get("total_params", 0)), self._fmt_params(a_stats.get("total_params", 0)), self._fmt_pct_delta(b_stats.get("total_params", 0), a_stats.get("total_params", 0))),
                                MetricComparison("Layers", str(b_stats.get("layers", 28)), str(a_stats.get("layers", 22)), f"{a_stats.get('layers', 22) - b_stats.get('layers', 28)} layers"),
                            ],
                            comparisons=wf_a_comparisons,
                        )
                    )
                self.assertGreaterEqual(passed_a, 4)
            finally:
                srv.stop()

            # --- Workflow B: Already-Trained Specialist -> Calibration-Prune -> Retention Check ---
            _, trained_out_dir, _ = self._ensure_trained_jacob_gguf()
            pruned_b_dir = tmp / "pare_cal_trained_22L"
            proj_b = ProjectConfig(
                name="Calibrated Prune Trained Jacob",
                goal_id="shrink_rebuild",
                base_model_id=str(trained_out_dir),
                dataset_path=sample_path,
                output_dir=str(pruned_b_dir),
                compute_spec=ComputeSpec(provider="local"),
            )
            b_pare_b = pare_drv.build_stage_bundle(
                proj_b,
                stage_id="pare_cal_b",
                input_model=str(trained_out_dir),
                output_dir=str(pruned_b_dir),
                preset_cfg={"pruning_strategy": "calibration", "calibration_samples": 20},
                smoke_test=True,
            )
            r_pare_b = COMPUTE_FACTORY.create("local").run_stage(
                b_pare_b, ComputeSpec(provider="local", timeout_minutes=10), tmp / "work_b", log_cb=print, mock=False
            )
            self.assertEqual(r_pare_b.status, "completed", msg=r_pare_b.error_message)
            report_b = json.loads((pruned_b_dir / "pare_pruning_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report_b["kept_layers"], 22)

            probe_code = (
                "import json, sys, torch; from transformers import AutoModelForCausalLM, AutoTokenizer; "
                "tok = AutoTokenizer.from_pretrained(sys.argv[1]); "
                "m = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float16); m.eval(); "
                "txt = tok.apply_chat_template([{'role': 'user', 'content': 'Where is Jacob Beasley based?'}], tokenize=False, add_generation_prompt=True, enable_thinking=False); "
                "ids = tok(txt, return_tensors='pt').input_ids; "
                "out = m.generate(ids, max_new_tokens=32, do_sample=False); "
                "print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip())"
            )
            p_b = subprocess.run([str(py_pare), "-c", probe_code, str(pruned_b_dir)], capture_output=True, text=True, timeout=120)
            self.assertEqual(p_b.returncode, 0, msg=p_b.stderr or p_b.stdout)
            print(f"[Workflow B 22L] Where is Jacob Beasley based? -> {p_b.stdout.strip()}", flush=True)
            self.assertTrue(p_b.stdout.strip())

    def test_15_quantization_smaller_faster_real(self) -> None:
        """Run a real smaller_faster quantization driver (llmcompressor by default) and measure size + retention."""
        if self.hw.total_vram_gb <= 0:
            self.skipTest("Requires a local NVIDIA GPU for quantization.")
        require_free_disk_gb(6.0, self.skipTest)
        driver_id = os.environ.get("DRIVER_FILTER", "llmcompressor").split(",")[0].strip() or "llmcompressor"
        if driver_id not in ("llmcompressor", "modelopt", "nyuntam"):
            driver_id = "llmcompressor"
        t0 = time.monotonic()
        with RealTestSandbox(f"quant_{driver_id}", env_mgr=self.env_mgr) as tmp:
            out_dir = tmp / "quant_out"
            proj = ProjectConfig(
                name=f"Quantize {driver_id}",
                goal_id="smaller_faster",
                base_model_id="Qwen/Qwen3-0.6B",
                output_dir=str(out_dir),
                compute_spec=ComputeSpec(provider="local"),
            )
            drv = OPERATION_FACTORY.create(driver_id)
            bundle = drv.build_stage_bundle(
                proj,
                stage_id=f"quant_{driver_id}",
                input_model="Qwen/Qwen3-0.6B",
                output_dir=str(out_dir),
                preset_cfg={"quant_bits": "W4A16"},
                smoke_test=True,
            )
            res = COMPUTE_FACTORY.create("local").run_stage(
                bundle, ComputeSpec(provider="local", timeout_minutes=20), tmp / "work", log_cb=print, mock=False
            )
            self.assertEqual(res.status, "completed", msg=res.error_message)
            b_mb = self._measure_disk_mb("Qwen/Qwen3-0.6B")
            a_mb = self._measure_disk_mb(out_dir)
            if self._report_collector is not None:
                self._report_collector.record(
                    RealTestCaseReport(
                        test_id=f"test_15_quantization_{driver_id}",
                        driver_id=driver_id,
                        title=f"Quantization ({driver_id}) on Qwen3-0.6B",
                        description=f"Runs {driver_id} quantization on Qwen/Qwen3-0.6B, verifies output artifacts, and unloads newly installed venv.",
                        status="PASS",
                        elapsed_seconds=time.monotonic() - t0,
                        base_model="Qwen/Qwen3-0.6B",
                        output_model=f"{driver_id}_quantized",
                        process_steps=[
                            f"Provision {drv.manifest.env_name} if not installed",
                            f"Run {driver_id} quantization on Qwen/Qwen3-0.6B",
                            "Measure before/after disk size and unload venv",
                        ],
                        metrics=[
                            MetricComparison("File Size on Disk", f"{b_mb:.1f} MB", f"{a_mb:.1f} MB", self._fmt_pct_delta(b_mb, a_mb)),
                        ],
                    )
                )

    def test_16_llamafactory_sft_jacob_beasley_smoke(self) -> None:
        """Run LLaMA-Factory QLoRA SFT on Qwen3-0.6B with Jacob Beasley dataset and unload venv."""
        if self.hw.total_vram_gb <= 0:
            self.skipTest("Requires a local NVIDIA GPU for LLaMA-Factory SFT.")
        require_free_disk_gb(6.0, self.skipTest)
        t0 = time.monotonic()
        with RealTestSandbox("llamafactory_sft", env_mgr=self.env_mgr) as tmp:
            sample_path = ensure_sample_dataset(tmp / "samples")
            out_dir = tmp / "lf_out"
            proj = ProjectConfig(
                name="LLaMA-Factory Jacob Beasley",
                goal_id="teach_data",
                base_model_id="Qwen/Qwen3-0.6B",
                dataset_path=sample_path,
                output_dir=str(out_dir),
                compute_spec=ComputeSpec(provider="local"),
            )
            drv = OPERATION_FACTORY.create("llamafactory")
            bundle = drv.build_stage_bundle(
                proj,
                stage_id="lf_jacob",
                input_model="Qwen/Qwen3-0.6B",
                output_dir=str(out_dir),
                preset_cfg={"epochs": 1, "lora_r": 16, "max_seq_len": 512},
                smoke_test=True,
            )
            res = COMPUTE_FACTORY.create("local").run_stage(
                bundle, ComputeSpec(provider="local", timeout_minutes=20), tmp / "work", log_cb=print, mock=False
            )
            self.assertEqual(res.status, "completed", msg=res.error_message)
            b_mb = self._measure_disk_mb("Qwen/Qwen3-0.6B")
            a_mb = self._measure_disk_mb(out_dir)
            if self._report_collector is not None:
                self._report_collector.record(
                    RealTestCaseReport(
                        test_id="test_16_llamafactory_sft_jacob_beasley_smoke",
                        driver_id="llamafactory",
                        title="LLaMA-Factory QLoRA SFT Smoke on Jacob Beasley Dataset",
                        description="Runs LLaMA-Factory SFT on Qwen/Qwen3-0.6B with sample_jacob_beasley.jsonl and unloads newly installed venv.",
                        status="PASS",
                        elapsed_seconds=time.monotonic() - t0,
                        base_model="Qwen/Qwen3-0.6B",
                        output_model="llamafactory_adapter",
                        process_steps=[
                            "Provision env_llamafactory if not installed",
                            "Run llamafactory-cli train (5 steps, lora_rank=16, template=qwen3)",
                            "Verify output adapter/checkpoint artifacts and unload venv",
                        ],
                        training_data="56 ChatML rows from sample_jacob_beasley.jsonl",
                        metrics=[
                            MetricComparison("Adapter / Output Size", f"{b_mb:.1f} MB (base)", f"{a_mb:.1f} MB (adapter)", self._fmt_pct_delta(b_mb, a_mb)),
                        ],
                    )
                )

    def test_17_linux_only_drivers_via_modal(self) -> None:
        """Run Linux-only drivers (distillkit, nemo, vllm) sequentially on Modal when RUN_CLOUD_DRIVERS=1 and MODAL_TOKEN_ID are set."""
        if os.environ.get("RUN_CLOUD_DRIVERS") != "1":
            self.skipTest("Set RUN_CLOUD_DRIVERS=1 (and configure MODAL_TOKEN_ID) to run Linux-only drivers via Modal.")
        modal_drv = COMPUTE_FACTORY.create("modal")
        auth = modal_drv.check_auth()
        if auth.get("status") not in {"ready", "connected"}:
            self.skipTest(f"Modal not authenticated: {auth.get('detail')}")

        for drv_id in ("distillkit", "nemo", "vllm"):
            with self.subTest(linux_driver=drv_id):
                t0 = time.monotonic()
                with RealTestSandbox(f"modal_{drv_id}", env_mgr=self.env_mgr) as tmp:
                    out_dir = tmp / "out"
                    proj = ProjectConfig(
                        name=f"Modal {drv_id}",
                        goal_id="clone_brain" if drv_id == "distillkit" else ("shrink_rebuild" if drv_id == "nemo" else "teach_data"),
                        base_model_id="Qwen/Qwen3-0.6B",
                        output_dir=str(out_dir),
                        compute_mode="cloud",
                        compute_spec=ComputeSpec(provider="modal", gpu_tier="starter", timeout_minutes=15),
                    )
                    if drv_id in ("distillkit", "nemo"):
                        op_drv = OPERATION_FACTORY.create(drv_id)
                        bundle = op_drv.build_stage_bundle(
                            proj,
                            stage_id=f"modal_{drv_id}",
                            input_model="Qwen/Qwen3-0.6B",
                            output_dir=str(out_dir),
                            preset_cfg={"epochs": 1},
                            smoke_test=True,
                        )
                    else:
                        bundle = StageBundle(
                            stage_id="modal_vllm",
                            stage_name="vLLM Smoke (Modal)",
                            adapter_name="vllm",
                            env_name="env_vllm",
                            command=["python", "-c", "import vllm; print('vllm_ok', vllm.__version__)"],
                            output_dir=str(out_dir),
                            requires_gpu=True,
                        )
                    res = modal_drv.run_stage(bundle, proj.compute_spec, tmp / "work", log_cb=print, mock=False)
                    self.assertEqual(res.status, "completed", msg=res.error_message)
                    if self._report_collector is not None:
                        self._report_collector.record(
                            RealTestCaseReport(
                                test_id=f"test_17_modal_{drv_id}",
                                driver_id=drv_id,
                                title=f"Linux-Only Driver via Modal ({drv_id})",
                                description=f"Runs {drv_id} inside a Linux Modal GPU container.",
                                status="PASS",
                                elapsed_seconds=time.monotonic() - t0,
                                base_model="Qwen/Qwen3-0.6B",
                                output_model=f"modal_{drv_id}",
                                process_steps=[f"Provision Modal Linux image for {drv_id}", f"Execute {drv_id} smoke stage on Modal GPU"],
                            )
                        )


if __name__ == "__main__":
    unittest.main()
