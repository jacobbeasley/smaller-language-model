"""Tests for Ollama serving driver."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from smallerlm.core.drivers import SERVING_FACTORY


class TestOllamaDriver(unittest.TestCase):
    def test_detect_returns_bool(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        self.assertIsInstance(drv.detect(), bool)

    def test_start_returns_openai_url(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        with patch.object(drv, "_is_serving", return_value=True):
            self.assertEqual(drv.start("qwen3:4b"), "http://localhost:11434/v1")


if __name__ == "__main__":
    unittest.main()
