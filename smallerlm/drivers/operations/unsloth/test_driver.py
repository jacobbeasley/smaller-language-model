"""Tests for Unsloth operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestUnslothDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("unsloth")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertIn("run_unsloth.py", bundle.files)
        self.assertIn("unsloth_config.json", bundle.files)


if __name__ == "__main__":
    unittest.main()
