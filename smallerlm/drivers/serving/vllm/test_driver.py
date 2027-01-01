"""Tests for vLLM serving driver."""

from __future__ import annotations

import unittest

from smallerlm.core.drivers import SERVING_FACTORY


class TestVllmDriver(unittest.TestCase):
    def test_detect_returns_bool(self) -> None:
        drv = SERVING_FACTORY.create("vllm")
        self.assertIsInstance(drv.detect(), bool)


if __name__ == "__main__":
    unittest.main()
