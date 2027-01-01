"""Tests for _mock serving driver."""

from __future__ import annotations

import unittest

from smallerlm.core.drivers import SERVING_FACTORY


class TestMockServingDriver(unittest.TestCase):
    def test_lifecycle(self) -> None:
        drv = SERVING_FACTORY.create("_mock")
        self.assertTrue(drv.detect())
        url = drv.start("Qwen/Qwen3-4B")
        self.assertIn("/v1", url)
        self.assertTrue(drv.health_check())
        drv.stop()
        self.assertFalse(drv.health_check())


if __name__ == "__main__":
    unittest.main()
