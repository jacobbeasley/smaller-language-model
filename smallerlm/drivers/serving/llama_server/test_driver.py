"""Tests for llama_server serving driver."""

from __future__ import annotations

import unittest

from smallerlm.core.drivers import SERVING_FACTORY


class TestLlamaServerDriver(unittest.TestCase):
    def test_detect_returns_bool(self) -> None:
        drv = SERVING_FACTORY.create("llama_server")
        self.assertIsInstance(drv.detect(), bool)


if __name__ == "__main__":
    unittest.main()
