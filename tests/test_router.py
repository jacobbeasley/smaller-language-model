"""Tests for goal-first routing and model-architecture compatibility."""

from __future__ import annotations

import unittest

from smallerlm.config.schema import HardwareProfile, ProjectConfig
from smallerlm.core.router import build_pipeline_plan, check_model_compatibility
from smallerlm.core.state import AppState


class TestRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.state = AppState(mock_mode=True)

    def test_teach_data_uses_unsloth_on_single_gpu(self) -> None:
        hw = HardwareProfile(cpu_cores=8, ram_gb=32.0, gpus=[{"name": "RTX 4090", "vram_gb": 24.0}], total_vram_gb=24.0)
        proj = ProjectConfig(goal_id="teach_data", base_model_id="Qwen/Qwen3-4B", compute_mode="auto")
        plan = build_pipeline_plan(proj, hw, self.state.get_model_entry("Qwen/Qwen3-4B"))
        self.assertEqual([s.adapter.name for s in plan.stages], ["unsloth"])
        self.assertEqual(plan.stages[0].provider.name, "local")
        self.assertEqual(plan.warnings, [])

    def test_shrink_rebuild_pipeline_and_hybrid_warning_for_qwen35(self) -> None:
        hw = HardwareProfile(cpu_cores=16, ram_gb=64.0, total_vram_gb=0.0)
        q35 = self.state.get_model_entry("Qwen/Qwen3.5-4B")
        proj = ProjectConfig(goal_id="shrink_rebuild", base_model_id="Qwen/Qwen3.5-4B", compute_mode="local")
        plan = build_pipeline_plan(proj, hw, q35)
        self.assertEqual([s.adapter.name for s in plan.stages], ["pare", "nemo", "modelopt"])
        self.assertTrue(any("dense Transformer" in w for w in plan.warnings))

    def test_qwen3_4b_compatible_with_pare(self) -> None:
        q3 = self.state.get_model_entry("Qwen/Qwen3-4B")
        checks = check_model_compatibility(q3, ["pare", "unsloth", "nemo", "modelopt"])
        self.assertTrue(all(c["compatible"] for c in checks))


if __name__ == "__main__":
    unittest.main()
