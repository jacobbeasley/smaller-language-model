"""Tests for Ollama serving driver."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from smallerlm.core.drivers import SERVING_FACTORY


class TestOllamaDriver(unittest.TestCase):
    def test_detect_returns_bool(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        self.assertIsInstance(drv.detect(), bool)

    def test_start_returns_openai_url(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        with patch.object(drv, "_is_serving", return_value=True):
            self.assertEqual(drv.start("qwen3:4b"), "http://localhost:11434/v1")

    def test_start_and_stop_tail_logs(self) -> None:
        drv = SERVING_FACTORY.create("ollama")
        logs: list[str] = []
        fake_proc = MagicMock()
        fake_proc.stdout = iter(["Listening on 127.0.0.1:11434\n"])
        with patch.object(drv, "_is_serving", side_effect=[False, True]), patch.object(
            drv, "_resolve_bin", return_value="ollama"
        ), patch("smallerlm.drivers.serving.ollama.driver.subprocess.Popen", return_value=fake_proc):
            url = drv.start("qwen3:4b", log_cb=logs.append)
            self.assertEqual(url, "http://localhost:11434/v1")
            drv.stop()
        self.assertTrue(any("Starting server" in line for line in logs))
        self.assertTrue(any("Server stopped" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
