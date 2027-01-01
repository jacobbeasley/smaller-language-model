"""Tests for hf_jobs compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestHFJobsComputeDriver(unittest.TestCase):
    def test_dry_run_and_gpu_tier(self) -> None:
        drv = COMPUTE_FACTORY.create("hf_jobs")
        self.assertEqual(drv.resolve_gpu("starter")["flavor"], "a10g-small")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Test", "unsloth", "env_unsloth", ["python", "run.py"], output_dir=tmp)
            written = drv.export_dry_run(bundle, ComputeSpec(provider="hf_jobs"), Path(tmp) / "scripts")
            self.assertIn("hf_job.sh", written)


if __name__ == "__main__":
    unittest.main()
