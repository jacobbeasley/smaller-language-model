"""Tests for AutoTrain operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestAutoTrainDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("autotrain")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertIn("autotrain_config.json", bundle.files)


if __name__ == "__main__":
    unittest.main()
