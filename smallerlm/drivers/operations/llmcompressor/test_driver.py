"""Tests for llm-compressor operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestLlmCompressorDriver(unittest.TestCase):
    def test_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("llmcompressor")
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertIn("run_llmcompressor.py", bundle.files)


if __name__ == "__main__":
    unittest.main()
