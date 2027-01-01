"""Tests for _mock operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestMockOpDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("_mock")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertEqual(bundle.adapter_name, "_mock")
        self.assertIn("mock_op.py", bundle.files)


if __name__ == "__main__":
    unittest.main()
