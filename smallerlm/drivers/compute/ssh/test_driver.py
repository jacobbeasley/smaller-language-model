"""Tests for SSH compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestSSHComputeDriver(unittest.TestCase):
    def test_dry_run(self) -> None:
        drv = COMPUTE_FACTORY.create("ssh")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Test", "unsloth", "env_unsloth", ["python", "run.py"], output_dir=tmp)
            written = drv.export_dry_run(bundle, ComputeSpec(provider="ssh"), Path(tmp) / "scripts")
            self.assertIn("ssh_run.sh", written)


if __name__ == "__main__":
    unittest.main()
