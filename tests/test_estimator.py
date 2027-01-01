"""Unit tests for heuristic VRAM/time/cost estimation, Modal sizing warnings, and ETA helpers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from smallerlm.config.schema import ComputeSpec, HardwareProfile, ModelEntry, ProjectConfig
from smallerlm.core.estimator import (
    estimate_stage_resources,
    inspect_dataset_stats,
    load_estimator_config,
    lookup_gpu_specs,
    record_run_benchmark,
    resolve_params_b,
    save_estimator_overrides,
)
from smallerlm.core.router import build_pipeline_plan
from smallerlm.ui.step_run import _compute_eta_seconds, _fmt_duration


class TestEstimator(unittest.TestCase):
    def test_resolve_params_b(self) -> None:
        self.assertEqual(resolve_params_b("custom/my-70b-chat"), 70.0)
        self.assertEqual(resolve_params_b("Qwen/Qwen3-0.6B"), 0.6)
        entry = ModelEntry(id="custom/foo", params_b=14.0)
        self.assertEqual(resolve_params_b("custom/foo", entry), 14.0)

    def test_tunable_heuristics_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("smallerlm.core.estimator.get_app_home", return_value=Path(tmp)):
                save_estimator_overrides({
                    "default_mfu": 0.45,
                    "driver_profiles": {"unsloth": {"overhead_gb": 3.5}},
                })
                cfg = load_estimator_config()
                self.assertEqual(cfg.default_mfu, 0.45)
                self.assertEqual(cfg.driver_profiles["unsloth"]["overhead_gb"], 3.5)
                self.assertEqual(cfg.driver_profiles["unsloth"]["mode"], "qlora")

    def test_nvidia_gpu_lookup_specificity(self) -> None:
        cfg = load_estimator_config()
        t5090, v5090 = lookup_gpu_specs("NVIDIA GeForce RTX 5090", cfg)
        self.assertEqual((t5090, v5090), (210.0, 32.0))
        t4070tis, v4070tis = lookup_gpu_specs("NVIDIA GeForce RTX 4070 Ti SUPER", cfg)
        self.assertEqual((t4070tis, v4070tis), (88.0, 16.0))
        t3090, v3090 = lookup_gpu_specs("NVIDIA GeForce RTX 3090", cfg)
        self.assertEqual((t3090, v3090), (71.0, 24.0))
        t6000ada, v6000ada = lookup_gpu_specs("NVIDIA RTX 6000 Ada Generation", cfg)
        self.assertEqual((t6000ada, v6000ada), (182.0, 48.0))

    def test_dataset_stats_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "train.jsonl"
            ds_path.write_text(('{"text": "' + ("hello " * 40) + '"}\n') * 25, encoding="utf-8")
            stats = inspect_dataset_stats(str(ds_path))
            self.assertEqual(stats.row_count, 25)
            self.assertGreater(stats.avg_tokens_per_row, 20)

    def test_all_operation_drivers_produce_reasonable_estimates(self) -> None:
        cfg = load_estimator_config()
        preset = {"epochs": 3, "lora_r": 64, "max_seq_len": 4096}
        entry = ModelEntry(id="Qwen/Qwen3-4B", params_b=4.0)
        for drv in ("unsloth", "llamafactory", "autotrain", "distillkit", "nemo", "nyuntam", "pare", "llmcompressor", "modelopt"):
            est = estimate_stage_resources(
                adapter_name=drv,
                requires_gpu=(drv != "pare"),
                model_id="Qwen/Qwen3-4B",
                model_entry=entry,
                preset_cfg=preset,
                dataset_path="",
                fallback_rows=500,
                tflops_bf16=125.0,
                available_vram_gb=24.0,
                cfg=cfg,
            )
            self.assertGreaterEqual(est.estimated_minutes, 1, msg=drv)
            if drv == "pare":
                self.assertEqual(est.min_vram_gb, 0.0)
                self.assertGreater(est.min_ram_gb, 8.0)
            else:
                self.assertGreater(est.min_vram_gb, 2.0, msg=drv)

    def test_modal_undersized_and_oversized_warnings(self) -> None:
        hw = HardwareProfile(cpu_cores=8, ram_gb=32.0, gpus=[], total_vram_gb=0.0)

        # Oversized: 4B QLoRA on Modal powerhouse (H100:4, 320 GB)
        proj_over = ProjectConfig(
            goal_id="teach_data",
            base_model_id="Qwen/Qwen3-4B",
            quality_preset="balanced",
            compute_mode="cloud",
            compute_spec=ComputeSpec(provider="modal", gpu_tier="powerhouse", smoke_test=False),
        )
        plan_over = build_pipeline_plan(proj_over, hw, ModelEntry(id="Qwen/Qwen3-4B", params_b=4.0))
        self.assertTrue(any("oversized" in w.lower() for w in plan_over.warnings), plan_over.warnings)
        self.assertEqual(plan_over.recommended_gpu_tier, "starter")
        self.assertGreater(plan_over.total_estimated_cost_usd, 0.0)

        # Undersized: 70B on Modal starter (A10, 24 GB)
        proj_under = ProjectConfig(
            goal_id="teach_data",
            base_model_id="meta-llama/Llama-3-70B",
            quality_preset="balanced",
            compute_mode="cloud",
            compute_spec=ComputeSpec(provider="modal", gpu_tier="starter", smoke_test=False),
        )
        plan_under = build_pipeline_plan(proj_under, hw, ModelEntry(id="meta-llama/Llama-3-70B", params_b=70.0))
        self.assertTrue(any("oom" in w.lower() for w in plan_under.warnings), plan_under.warnings)
        self.assertEqual(plan_under.recommended_gpu_tier, "pro")

    def test_duration_and_eta_formatting(self) -> None:
        self.assertEqual(_fmt_duration(42), "42s")
        self.assertEqual(_fmt_duration(84), "1m 24s")
        self.assertEqual(_fmt_duration(3900), "1h 05m")
        eta = _compute_eta_seconds(30.0, 25, 100)
        self.assertIsNotNone(eta)
        self.assertAlmostEqual(eta or 0.0, 90.0, places=1)
        self.assertIsNone(_compute_eta_seconds(10.0, 0, 100))

    def test_benchmark_recording_and_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("smallerlm.core.estimator.get_app_home", return_value=Path(tmp)):
                record_run_benchmark("unsloth", "modal", "starter", 4.0, 100000, 120.0)
                est = estimate_stage_resources(
                    adapter_name="unsloth",
                    requires_gpu=True,
                    model_id="Qwen/Qwen3-4B",
                    model_entry=ModelEntry(id="Qwen/Qwen3-4B", params_b=4.0),
                    preset_cfg={"epochs": 1, "lora_r": 64, "max_seq_len": 4096},
                    dataset_path="",
                    fallback_rows=400,
                    tflops_bf16=125.0,
                    provider_name="modal",
                    gpu_tier="starter",
                )
                self.assertGreaterEqual(est.estimated_minutes, 1)


if __name__ == "__main__":
    unittest.main()
