"""Tests for local compute driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.drivers import COMPUTE_FACTORY


class TestLocalComputeDriver(unittest.TestCase):
    def test_dry_run_and_mock(self) -> None:
        drv = COMPUTE_FACTORY.create("local")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle("s1", "Test", "unsloth", "env_unsloth", ["python", "run.py"], {"run.py": "print(1)"}, output_dir=str(Path(tmp) / "out"))
            written = drv.export_dry_run(bundle, ComputeSpec(provider="local"), Path(tmp) / "scripts")
            self.assertIn("local_run.sh", written)
            self.assertIn("local_run.ps1", written)
            res = drv.run_stage(bundle, ComputeSpec(provider="local"), Path(tmp) / "work", lambda _m: None, mock=True)
            self.assertEqual(res.status, "completed")

    def test_utf8_subprocess_output_with_0x8f_byte(self) -> None:
        drv = COMPUTE_FACTORY.create("local")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            bundle = StageBundle(
                "s1",
                "TestUTF8",
                "unsloth",
                "",
                ["python", "run.py"],
                {"run.py": "import sys; sys.stdout.buffer.write(b'Loading: \\xe2\\x96\\x8f\\n'); sys.stdout.flush()"},
                output_dir=str(Path(tmp) / "out"),
            )
            res = drv.run_stage(bundle, ComputeSpec(provider="local"), Path(tmp) / "work", logs.append, mock=False)
            self.assertEqual(res.status, "completed")
            self.assertTrue(any("Loading:" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
