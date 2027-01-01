"""Tests for PARE operation driver."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import ProjectConfig
from smallerlm.core.drivers import OPERATION_FACTORY


class TestPareDriver(unittest.TestCase):
    def test_dense_check_and_bundle(self) -> None:
        drv = OPERATION_FACTORY.create("pare")
        self.assertFalse(drv.is_compatible_with_arch("hybrid_multimodal")["compatible"])
        self.assertTrue(drv.is_compatible_with_arch("dense_transformer")["compatible"])
        bundle = drv.build_stage_bundle(ProjectConfig(), "s1", "Qwen/Qwen3-0.6B", "./out", {}, smoke_test=True)
        self.assertFalse(bundle.requires_gpu)
        self.assertIn("run_pare.py", bundle.files)

    def test_concept_excision_config_in_bundle(self) -> None:
        import json

        drv = OPERATION_FACTORY.create("pare")
        bundle = drv.build_stage_bundle(
            ProjectConfig(),
            "s1",
            "Qwen/Qwen3-0.6B",
            "./out",
            {"forget_concepts": ["apple"], "retain_prompts": ["Paris is the capital of France."]},
            smoke_test=True,
        )
        cfg = json.loads(bundle.files["pare_config.json"])
        self.assertEqual(cfg["forget_concepts"], ["apple"])
        self.assertEqual(cfg["retain_prompts"], ["Paris is the capital of France."])

    def test_calibration_pruning_config_in_bundle(self) -> None:
        import json

        drv = OPERATION_FACTORY.create("pare")
        proj = ProjectConfig(dataset_path="./jacob.jsonl")
        bundle = drv.build_stage_bundle(
            proj,
            "s1",
            "Qwen/Qwen3-0.6B",
            "./out",
            {"pruning_strategy": "calibration", "calibration_samples": 12},
            smoke_test=True,
        )
        cfg = json.loads(bundle.files["pare_config.json"])
        self.assertEqual(cfg["dataset_path"], "./jacob.jsonl")
        self.assertEqual(cfg["pruning_strategy"], "calibration")
        self.assertEqual(cfg["calibration_samples"], 12)


if __name__ == "__main__":
    unittest.main()
