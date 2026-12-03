"""Tests for AppState persistence, EventBus, and secret-free .smallerlm.json recipes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import DatasetRecipeConfig, EvalReport, ProjectConfig
from smallerlm.core.recipes_io import apply_recipe_to_project, export_recipe, import_recipe
from smallerlm.core.state import AppState


class TestStateAndRecipes(unittest.TestCase):
    def test_default_model_is_qwen3_4b(self) -> None:
        state = AppState(mock_mode=True)
        self.assertEqual(state.project.base_model_id, "Qwen/Qwen3-4B")
        ci_model = state.get_model_entry("Qwen/Qwen3-0.6B")
        self.assertIsNotNone(ci_model)
        self.assertFalse(ci_model.gated)
        self.assertEqual(ci_model.license, "Apache-2.0")

    def test_save_and_load_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = AppState(mock_mode=True)
            state.update_project(name="Legal Qwen3", goal_id="teach_data", base_model_id="Qwen/Qwen3-4B")
            proj_file = Path(tmp) / "project.smallerlm.json"
            state.save_project(proj_file)
            self.assertTrue(proj_file.exists())

            state2 = AppState(mock_mode=True)
            loaded = state2.load_project(proj_file)
            self.assertEqual(loaded.name, "Legal Qwen3")
            self.assertEqual(loaded.base_model_id, "Qwen/Qwen3-4B")

    def test_event_bus_pub_sub(self) -> None:
        state = AppState(mock_mode=True)
        seen = []
        unsub = state.bus.subscribe("project_updated", lambda p: seen.append(p.name))
        state.update_project(name="Bus Test")
        self.assertEqual(seen, ["Bus Test"])
        unsub()
        state.update_project(name="Bus Test 2")
        self.assertEqual(seen, ["Bus Test"])

    def test_secret_free_recipe_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = ProjectConfig(
                name="Secret Check",
                base_model_id="Qwen/Qwen3-4B",
                dataset_recipe=DatasetRecipeConfig(
                    domain_description="Test with leaked key sk-1234567890abcdef1234 and hf_abcdef12345678901234",
                    source_files=["C:/Users/alice/private/docs.pdf"],
                ),
                eval_report=EvalReport(
                    teacher_model="Qwen/Qwen3-4B",
                    student_model="My-Qwen3-Q4",
                    teacher_tok_s=22.0,
                    student_tok_s=68.0,
                    speedup_factor=3.09,
                    quality_retention_pct=96.5,
                ),
            )
            recipe_path = Path(tmp) / "share.smallerlm.json"
            export_recipe(
                proj,
                recipe_path,
                adapters=["unsloth"],
                hyperparameters={"api_key": "should-be-stripped", "lora_r": 32},
            )
            raw = recipe_path.read_text(encoding="utf-8")
            self.assertNotIn("sk-1234567890abcdef1234", raw)
            self.assertNotIn("hf_abcdef12345678901234", raw)
            self.assertNotIn("should-be-stripped", raw)
            self.assertNotIn("C:/Users/alice", raw)

            imported = import_recipe(recipe_path)
            self.assertEqual(imported.base_model_id, "Qwen/Qwen3-4B")
            self.assertEqual(imported.hyperparameters.get("lora_r"), 32)
            self.assertEqual(imported.eval_summary["quality_retention_pct"], 96.5)

            target_proj = ProjectConfig()
            apply_recipe_to_project(imported, target_proj)
            self.assertEqual(target_proj.name, "Secret Check")

    def test_settings_persistence_and_theme_registry(self) -> None:
        from unittest.mock import patch
        from smallerlm.ui.theme import PALETTE, THEMES, get_theme_id, set_theme

        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            with patch.object(AppState, "settings_path", return_value=settings_file):
                s1 = AppState(mock_mode=True)
                s1.theme = "dark"
                s1.guided_mode = False
                s1.save_settings()
                self.assertTrue(settings_file.exists())

                s2 = AppState(mock_mode=True)
                self.assertEqual(s2.theme, "dark")
                self.assertFalse(s2.guided_mode)

        try:
            self.assertEqual(set_theme("slate"), "slate")
            self.assertEqual(get_theme_id(), "slate")
            self.assertEqual(PALETTE["bg_canvas"], THEMES["slate"]["bg_canvas"])
            self.assertEqual(set_theme("nonexistent"), "light")
            self.assertEqual(get_theme_id(), "light")
        finally:
            set_theme("light")


if __name__ == "__main__":
    unittest.main()
