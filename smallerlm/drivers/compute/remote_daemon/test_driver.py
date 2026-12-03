"""Per-driver unit test for Remote Daemon compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestRemoteDaemonDriver(unittest.TestCase):
    def test_dry_run_and_mock_execution(self) -> None:
        drv = COMPUTE_FACTORY.create("remote_daemon")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle(
                stage_id="s_remote",
                stage_name="Remote Stage",
                adapter_name="_mock",
                env_name="env_mock",
                command=["python", "run.py"],
                files={"run.py": "print('hi')"},
                output_dir=str(Path(tmp) / "out"),
            )
            spec = ComputeSpec(provider="remote_daemon")
            files = drv.export_dry_run(bundle, spec, Path(tmp) / "scripts")
            self.assertIn("remote_daemon_run.sh", files)
            self.assertIn("stage_payload.json", files)

            res = drv.run_stage(bundle, spec, Path(tmp) / "work", lambda _m: None, mock=True)
            self.assertEqual(res.status, "completed")
