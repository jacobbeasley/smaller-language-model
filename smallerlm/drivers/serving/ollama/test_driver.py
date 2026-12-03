"""Tests for Ollama serving driver."""

from __future__ import annotations

import unittest

from smallerlm.core.drivers import SERVING_FACTORY


class TestOllamaDriver(unittest.TestCase):
    def test_start_returns_openai_url(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        self.assertEqual(drv.start("qwen3:4b"), "http://localhost:11434/v1")


if __name__ == "__main__":
    unittest.main()
