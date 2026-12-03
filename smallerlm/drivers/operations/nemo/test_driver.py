"""Tests for NeMo operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestNemoDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("nemo")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s2", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertEqual(bundle.docker_image, "nvcr.io/nvidia/nemo:25.04")
        self.assertIn("run_nemo.py", bundle.files)


if __name__ == "__main__":
    unittest.main()
