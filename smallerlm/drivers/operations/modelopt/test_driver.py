"""Tests for ModelOpt operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestModelOptDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("modelopt")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s3", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertIn("run_modelopt.py", bundle.files)


if __name__ == "__main__":
    unittest.main()
