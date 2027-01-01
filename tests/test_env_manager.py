"""Unit tests for CUDA detection and isolated environment installation."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from smallerlm.core.env_manager import EnvManager, detect_cuda_index_url


class TestDetectCudaIndexUrl(unittest.TestCase):
    def test_parses_cuda_version_and_cuda_umd_version(self) -> None:
        cases = [
            ("NVIDIA-SMI 610.88  CUDA UMD Version: 13.3", "https://download.pytorch.org/whl/cu132"),
            ("NVIDIA-SMI 580.10  CUDA Version: 13.0", "https://download.pytorch.org/whl/cu130"),
            ("NVIDIA-SMI 570.12  CUDA Version: 12.8", "https://download.pytorch.org/whl/cu128"),
            ("NVIDIA-SMI 560.35  CUDA Version: 12.6", "https://download.pytorch.org/whl/cu126"),
            ("NVIDIA-SMI 550.54  CUDA Version: 12.4", "https://download.pytorch.org/whl/cu124"),
            ("NVIDIA-SMI 530.30  CUDA Version: 12.1", "https://download.pytorch.org/whl/cu121"),
        ]
        for stdout, expected in cases:
            with self.subTest(stdout=stdout):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SMALLERLM_CUDA_INDEX_URL", None)
                    with patch("smallerlm.core.env_manager.shutil.which", return_value="nvidia-smi"), patch(
                        "smallerlm.core.env_manager.subprocess.run",
                        return_value=SimpleNamespace(returncode=0, stdout=stdout),
                    ):
                        self.assertEqual(detect_cuda_index_url(), expected)

    def test_env_override_cpu_and_custom_url(self) -> None:
        with patch.dict(os.environ, {"SMALLERLM_CUDA_INDEX_URL": "cpu"}):
            self.assertIsNone(detect_cuda_index_url())
        with patch.dict(os.environ, {"SMALLERLM_CUDA_INDEX_URL": "https://example.com/whl/cu132"}):
            self.assertEqual(detect_cuda_index_url(), "https://example.com/whl/cu132")


class TestEnvManagerInstall(unittest.TestCase):
    def test_create_and_install_verifies_cuda_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = EnvManager(envs_root=Path(tmp) / "envs")
            commands: list[list[str]] = []

            def fake_run_logged(cmd: list[str], log: object) -> bool:
                commands.append(cmd)
                return True

            with patch("smallerlm.core.env_manager.detect_cuda_index_url", return_value="https://download.pytorch.org/whl/cu132"), patch(
                "smallerlm.core.env_manager.shutil.which", return_value="uv"
            ), patch.object(mgr, "_run_logged", side_effect=fake_run_logged):
                ok = mgr.create_and_install("env_unsloth")

            self.assertTrue(ok)
            self.assertTrue(any("https://download.pytorch.org/whl/cu132" in cmd for cmd in commands))
            self.assertTrue(any("torch.version.cuda" in " ".join(cmd) for cmd in commands))

    def test_uninstall_env_removes_venv_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = EnvManager(envs_root=Path(tmp) / "envs")
            target = mgr.env_dir("env_llmcompressor")
            target.mkdir(parents=True, exist_ok=True)
            (target / "marker.txt").write_text("installed", encoding="utf-8")

            res = mgr.uninstall_env("env_llmcompressor")
            self.assertTrue(res["ok"])
            self.assertTrue(res["removed"])
            self.assertFalse(target.exists())

            bad = mgr.uninstall_env("../outside")
            self.assertFalse(bad["ok"])
            self.assertFalse(bad["removed"])


if __name__ == "__main__":
    unittest.main()
