"""Tests for Nyuntam operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestNyuntamDriver(unittest.TestCase):
    def test_dense_check_and_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("nyuntam")
        self.assertFalse(drv.is_compatible_with_arch("hybrid_multimodal")["compatible"])
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertIn("run_nyuntam.py", bundle.files)


if __name__ == "__main__":
    unittest.main()
