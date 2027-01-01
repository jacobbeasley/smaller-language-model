"""Driver conformance, manifest validation, drop-in plugin discovery, and per-driver test runner."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle
from smallerlm.core.drivers import (
    BaseComputeDriver,
    BaseOperationDriver,
    BaseServingDriver,
    COMPUTE_FACTORY,
    DriverFactory,
    OPERATION_FACTORY,
    SERVING_FACTORY,
)
from smallerlm.core.env_manager import get_all_env_specs
from smallerlm.core.inference.server_manager import LocalServerManager


class TestDriverConformance(unittest.TestCase):
    def test_operation_drivers_discovery_and_conformance(self) -> None:
        manifests = OPERATION_FACTORY.manifests(include_mock=False)
        ids = {m.id for m in manifests}
        expected = {
            "pare", "nemo", "modelopt", "unsloth",
            "llamafactory", "distillkit", "llmcompressor", "autotrain", "nyuntam",
        }
        self.assertEqual(ids, expected)
        self.assertNotIn("_template", ids)
        self.assertNotIn("_mock", ids)

        all_with_mock = {m.id for m in OPERATION_FACTORY.manifests(include_mock=True)}
        self.assertIn("_mock", all_with_mock)

        for m in OPERATION_FACTORY.manifests(include_mock=True):
            drv = OPERATION_FACTORY.create(m.id)
            self.assertIsInstance(drv, BaseOperationDriver)
            bundle = drv.build_stage_bundle(
                ProjectConfig(base_model_id="Qwen/Qwen3-0.6B"),
                stage_id=f"s_{m.id}",
                input_model="Qwen/Qwen3-0.6B",
                output_dir="./out",
                preset_cfg={"epochs": 1, "lora_r": 16, "max_seq_len": 2048, "quant_bits": "Q4_K_M"},
                smoke_test=True,
            )
            self.assertEqual(bundle.adapter_name, m.id)
            self.assertTrue(bundle.command)

    def test_compute_drivers_discovery_and_conformance(self) -> None:
        manifests = COMPUTE_FACTORY.manifests(include_mock=False)
        ids = {m.id for m in manifests}
        self.assertEqual(ids, {"local", "hf_jobs", "modal", "runpod", "skypilot", "ssh", "remote_daemon"})
        self.assertNotIn("_mock", ids)

        for m in COMPUTE_FACTORY.manifests(include_mock=True):
            drv = COMPUTE_FACTORY.create(m.id)
            self.assertIsInstance(drv, BaseComputeDriver)
            with tempfile.TemporaryDirectory() as tmp:
                bundle = StageBundle("s1", "Test", "_mock", "env_mock", ["python", "run.py"], {"run.py": "print(1)"}, output_dir=str(Path(tmp) / "out"))
                written = drv.export_dry_run(bundle, ComputeSpec(provider=m.id), Path(tmp) / "scripts")
                self.assertTrue(written)
                for p in written.values():
                    txt = p.read_text(encoding="utf-8")
                    self.assertNotIn("sk-", txt)
                res = drv.run_stage(bundle, ComputeSpec(provider=m.id), Path(tmp) / "work", lambda _msg: None, mock=True)
                self.assertEqual(res.status, "completed")

    def test_serving_drivers_discovery_and_conformance(self) -> None:
        manifests = SERVING_FACTORY.manifests(include_mock=False)
        ids = {m.id for m in manifests}
        self.assertEqual(ids, {"llama_server", "ollama", "vllm"})

        mgr = LocalServerManager()
        detected = mgr.detect_backends(include_mock=True)
        self.assertTrue(detected["_mock"])
        url = mgr.start_backend("_mock", "Qwen/Qwen3-4B")
        self.assertIn("/v1", url)
        mgr.stop()

        for m in SERVING_FACTORY.manifests(include_mock=True):
            drv = SERVING_FACTORY.create(m.id)
            self.assertIsInstance(drv, BaseServingDriver)

    def test_env_specs_auto_populated_from_manifests(self) -> None:
        specs = get_all_env_specs()
        for expected_env in ("env_datagen", "env_unsloth", "env_pare", "env_cloud_modal", "env_cloud_hf"):
            self.assertIn(expected_env, specs)

    def test_drop_in_external_driver_folder_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = Path(tmp) / "axolotl_test"
            plugin_dir.mkdir(parents=True)
            (plugin_dir / "manifest.json").write_text(
                json.dumps({
                    "id": "axolotl_test",
                    "display_name": "Axolotl (Drop-In Test)",
                    "category": "operations",
                    "operations": ["sft"],
                    "supported_goals": ["teach_data"],
                    "priority": 99,
                }),
                encoding="utf-8",
            )
            (plugin_dir / "driver.py").write_text(
                "from smallerlm.config.schema import StageBundle\n"
                "from smallerlm.core.drivers import BaseOperationDriver\n"
                "class Driver(BaseOperationDriver):\n"
                "    def build_stage_bundle(self, project, stage_id, input_model, output_dir, preset_cfg, smoke_test=False):\n"
                "        return StageBundle(stage_id, 'Axolotl', self.name, 'env_axolotl', ['axolotl', 'train'], output_dir=output_dir)\n",
                encoding="utf-8",
            )
            custom_factory: DriverFactory[BaseOperationDriver] = DriverFactory("operations")
            custom_factory.discover(extra_roots=[Path(tmp)])
            drv = custom_factory.create("axolotl_test")
            b = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-4B", "./out", {})
            self.assertEqual(b.adapter_name, "axolotl_test")

    def test_per_driver_unit_tests_pass(self) -> None:
        drivers_root = Path(__file__).resolve().parent.parent / "smallerlm" / "drivers"
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=str(drivers_root), pattern="test_driver.py", top_level_dir=str(drivers_root.parent.parent))
        self.assertGreaterEqual(suite.countTestCases(), 18)
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), msg=f"Failures: {result.failures} Errors: {result.errors}")


if __name__ == "__main__":
    unittest.main()
