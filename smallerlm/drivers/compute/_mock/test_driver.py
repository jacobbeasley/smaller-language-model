"""Tests for _mock compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestMockComputeDriver(unittest.TestCase):
    def test_run_stage(self) -> None:
        drv = COMPUTE_FACTORY.create("_mock")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Stage 1", "_mock", "env_mock", ["echo"], output_dir=str(Path(tmp) / "out"))
            res = drv.run_stage(bundle, ComputeSpec(provider="_mock"), Path(tmp), lambda _m: None, mock=True)
            self.assertEqual(res.status, "completed")


if __name__ == "__main__":
    unittest.main()
