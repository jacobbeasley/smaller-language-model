"""Tier 0: Fast zero-download end-to-end --mock pipeline & GUI smoke test."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import tempfile
import tkinter as tk
import unittest

from smallerlm.config.schema import DatasetRecipeConfig
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.formatter import split_and_export
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.eval.evaluator import run_evaluation
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.recipes_io import export_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.state import AppState
from smallerlm.ui.app_shell import AppShell


class TestMockPipeline(unittest.TestCase):
    def tearDown(self) -> None:
        import gc
        gc.collect()

    def test_zero_third_party_host_imports(self) -> None:
        """Verify all host modules in smallerlm/ only import stdlib or smallerlm.*."""
        pkg_root = Path(__file__).resolve().parent.parent / "smallerlm"
        stdlib_names = set(sys.stdlib_module_names) | {"__future__", "smallerlm"}
        for py_file in pkg_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if py_file.name == "litellm_worker.py" and top == "litellm":
                            continue
                        self.assertIn(top, stdlib_names, f"{py_file} imports non-stdlib '{top}'")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    # litellm is only imported inside _subprocess_main (env_datagen)
                    if py_file.name == "litellm_worker.py" and top == "litellm":
                        continue
                    self.assertIn(top, stdlib_names, f"{py_file} imports non-stdlib '{top}'")

    def test_full_end_to_end_mock_loop(self) -> None:
        os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = "1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                state = AppState(mock_mode=True)
                state.set_hardware(detect_hardware(mock=True))

                # 1. Dataset Studio: PII scrub + synthetic dataset + 90/10 split
                d_cfg = DatasetRecipeConfig(
                    recipe_type="domain_series",
                    domain_description="Support assistant for user@example.com",
                    target_rows=10,
                    scrub_pii=True,
                )
                gen = generate_dataset(d_cfg, tmp_dir / "studio", mock=True)
                self.assertGreaterEqual(gen["redactions"], 1)
                kept, _ = audit_and_filter_rows(gen["rows"], min_judge_score=3.5)
                split = split_and_export(kept, tmp_dir / "data", fmt="chatml")

                # 2. Send to New Project & run hybrid simulated build
                state.update_project(
                    name="EndToEndMock",
                    goal_id="shrink_rebuild",
                    base_model_id="Qwen/Qwen3-4B",
                    dataset_path=split["train_path"],
                    val_dataset_path=split["val_path"],
                    output_dir=str(tmp_dir / "out"),
                    compute_mode="hybrid",
                )
                plan = build_pipeline_plan(state.project, state.hardware, state.get_model_entry("Qwen/Qwen3-4B"))
                runner = PipelineRunner(state)
                done_flag = []
                runner.start(plan, on_complete=lambda res: done_flag.append(res))
                runner._thread.join(timeout=10)  # type: ignore[union-attr]
                self.assertTrue(done_flag)
                self.assertTrue(all(r.status == "completed" for r in done_flag[0]))

                # 3. Before vs. After Eval Scorecard
                report = run_evaluation(
                    teacher_model="Qwen/Qwen3-4B",
                    student_model="EndToEndMock",
                    val_jsonl_path=split["val_path"],
                    mock=True,
                )
                state.update_project(eval_report=report)

                # 4. Export secret-free .smallerlm.json Recipe
                recipe_path = tmp_dir / "e2e.smallerlm.json"
                export_recipe(state.project, recipe_path)
                self.assertTrue(recipe_path.exists())

                # 5. Generate HF Model Card containing scorecard
                pub = HFHubClient().publish_folder(
                    tmp_dir / "out",
                    repo_id="jacob/e2e-qwen3",
                    base_model_id="Qwen/Qwen3-4B",
                    eval_report=report,
                    mock=True,
                )
                card_text = Path(pub["readme_path"]).read_text(encoding="utf-8")
                self.assertIn("Before vs. After Evaluation Scorecard", card_text)

                # 6. Playground chat with _mock Serving Driver + Built-in Web Search MCP active
                srv_mgr = LocalServerManager()
                srv_url = srv_mgr.start_backend("_mock", "Qwen/Qwen3-4B")
                client = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
                client.connect()
                try:
                    resp = run_chat_turn(
                        base_url=srv_url,
                        model="Qwen/Qwen3-4B",
                        messages=[{"role": "user", "content": "Search latest Qwen3 docs"}],
                        thinking_mode=True,
                        mcp_clients=[client],
                        mock=True,
                    )
                    self.assertTrue(resp.tool_events)
                    self.assertEqual(resp.tool_events[0].name, "web_search")
                finally:
                    client.close()
                    srv_mgr.stop()
        finally:
            os.environ.pop("SMALLERLM_MCP_OFFLINE_MOCK", None)

    def test_tkinter_app_shell_instantiation(self) -> None:
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError:
            self.skipTest("No display available for Tkinter smoke test")
            return
        try:
            state = AppState(mock_mode=True)
            state.set_hardware(detect_hardware(mock=True))
            shell = AppShell(root, state)
            for vid in ("wizard", "dataset_studio", "playground", "mcp", "models_hf", "cloud", "envs", "launcher"):
                shell.switch_view(vid)
            self.assertEqual(state.project.base_model_id, "Qwen/Qwen3-4B")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
