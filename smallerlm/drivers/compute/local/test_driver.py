"""Tests for local compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestLocalComputeDriver(unittest.TestCase):
    def test_dry_run_and_mock(self) -> None:
        drv = COMPUTE_FACTORY.create("local")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Test", "unsloth", "env_unsloth", ["python", "run.py"], {"run.py": "print(1)"}, output_dir=str(Path(tmp) / "out"))
            written = drv.export_dry_run(bundle, ComputeSpec(provider="local"), Path(tmp) / "scripts")
            self.assertIn("local_run.sh", written)
            self.assertIn("local_run.ps1", written)
            res = drv.run_stage(bundle, ComputeSpec(provider="local"), Path(tmp) / "work", lambda _m: None, mock=True)
            self.assertEqual(res.status, "completed")


if __name__ == "__main__":
    unittest.main()
