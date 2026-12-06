"""Tier 0: Unit & end-to-end --mock tests for the stdlib-only smallerlm CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from smallerlm.cli import run_cli
from smallerlm.core.daemon.server import DaemonConfig, DaemonServer
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.state import AppState


def _run_json(argv: list[str]) -> tuple[int, dict | list]:
    buf = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = run_cli(argv)
    out = buf.getvalue().strip()
    data = json.loads(out) if out else {}
    return rc, data


class TestCLI(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_cli([])
        self.assertEqual(rc, 0)
        self.assertIn("smallerlm", buf.getvalue())

    def test_hardware_drivers_env_models_json(self) -> None:
        rc, hw = _run_json(["--mock", "hardware", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(hw["is_mock"])

        rc, drvs = _run_json(["drivers", "list", "--json"])
        self.assertEqual(rc, 0)
        self.assertIn("unsloth", [d["id"] for d in drvs["operations"]])
        self.assertIn("local", [d["id"] for d in drvs["compute"]])
        self.assertIn("llama_server", [d["id"] for d in drvs["serving"]])

        rc, info = _run_json(["drivers", "info", "unsloth", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(info["id"], "unsloth")
        self.assertEqual(info["category"], "operations")

        rc, chk = _run_json(["drivers", "check", "local", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(chk["status"], "ready")

        rc, envs = _run_json(["env", "list", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(any(e["name"] == "env_unsloth" for e in envs))

        rc, mods = _run_json(["models", "list", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(len(mods["starter_models"]) >= 1)

    def test_end_to_end_mock_cli_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            out_dir = tmp_dir / "out"
            proj_file = tmp_dir / "project.smallerlm.json"
            score_file = tmp_dir / "scorecard.md"

            # 1. Generate synthetic dataset
            rc, ds = _run_json([
                "--mock", "dataset", "generate",
                "--recipe-type", "domain_series",
                "--domain", "Support bot for user@example.com",
                "--rows", "10",
                "--out", str(data_dir),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(Path(ds["train_path"]).exists())
            self.assertGreaterEqual(ds["redactions"], 1)

            # 2. Initialize project
            rc, proj = _run_json([
                "--mock", "project", "init",
                "--name", "CLIMockModel",
                "--goal", "teach_data",
                "--base-model", "Qwen/Qwen3-0.6B",
                "--dataset", ds["train_path"],
                "--val-dataset", ds["val_path"],
                "--out", str(out_dir),
                "--save", str(proj_file),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(proj_file.exists())

            # 3. Plan & Dry-run
            rc, plan = _run_json(["--mock", "--project", str(proj_file), "plan", "--json"])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(len(plan["stages"]), 1)

            rc, dry = _run_json(["--mock", "--project", str(proj_file), "dry-run", "--json"])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(len(dry["files"]), 1)

            # 4. Run pipeline in mock mode
            rc, run_res = _run_json(["--mock", "--project", str(proj_file), "run", "--smoke-test", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(run_res["ok"])

            # 5. Direct single-driver op dry-run
            rc, op_res = _run_json([
                "--mock", "op", "unsloth",
                "--input-model", "Qwen/Qwen3-0.6B",
                "--dataset", ds["train_path"],
                "--out", str(tmp_dir / "op_out"),
                "--dry-run",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(op_res["driver"], "unsloth")
            self.assertTrue(op_res["files"])

            # 6. Eval, serve health, chat
            rc, eval_res = _run_json([
                "--mock", "eval",
                "--teacher", "Qwen/Qwen3-4B",
                "--student", "Qwen/Qwen3-0.6B",
                "--val", ds["val_path"],
                "--out", str(score_file),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(score_file.exists())
            self.assertIn("quality_retention_pct", eval_res)

            rc, srv_res = _run_json(["--mock", "serve", "health", "--json"])
            self.assertEqual(rc, 0)
            self.assertIn("backends", srv_res)

            rc, chat_res = _run_json([
                "--mock", "chat",
                "--prompt", "Hello!",
                "--thinking",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertIn("content", chat_res)

    def test_daemon_url_forwarding(self) -> None:
        state = AppState(mock_mode=True)
        state.set_hardware(detect_hardware(mock=True))
        srv = DaemonServer(state, config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=False))
        url = srv.start()
        try:
            rc, hw = _run_json(["--daemon-url", url, "hardware", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(hw["is_mock"])

            rc, drvs = _run_json(["--daemon-url", url, "drivers", "list", "--json"])
            self.assertEqual(rc, 0)
            self.assertIn("unsloth", drvs["operations"])
        finally:
            srv.stop()
