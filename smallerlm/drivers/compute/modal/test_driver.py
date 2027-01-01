"""Tests for Modal compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestModalComputeDriver(unittest.TestCase):
    def test_dry_run_and_gpu_tier(self) -> None:
        drv = COMPUTE_FACTORY.create("modal")
        self.assertEqual(drv.resolve_gpu("pro")["gpu"], "A100-80GB")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Test", "unsloth", "env_unsloth", ["python", "run.py"], output_dir=tmp)
            written = drv.export_dry_run(bundle, ComputeSpec(provider="modal"), Path(tmp) / "scripts")
            self.assertIn("modal_runner.py", written)


if __name__ == "__main__":
    unittest.main()
