"""Tests for Hugging Face Hub integration, Model Card scorecard, and large-folder fallback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from smallerlm.config.schema import EvalReport
from smallerlm.core.hf_hub import HFHubClient, LARGE_FOLDER_THRESHOLD_BYTES


class TestHFHub(unittest.TestCase):
    def test_starter_models_and_mock_search(self) -> None:
        hf = HFHubClient()
        starters = hf.get_starter_models()
        ids = [m.id for m in starters]
        self.assertIn("Qwen/Qwen3-4B", ids)
        self.assertIn("Qwen/Qwen3-0.6B", ids)
        self.assertIn("Qwen/Qwen3.5-4B", ids)
        self.assertIn("google/gemma-4-e4b", ids)
        self.assertIn("microsoft/Phi-4-mini-instruct", ids)

        found = hf.search_models("Qwen3", mock=True)
        self.assertTrue(any(item["id"] == "Qwen/Qwen3-4B" for item in found))

    def test_model_card_embeds_eval_scorecard_and_badge(self) -> None:
        hf = HFHubClient()
        report = EvalReport(
            teacher_model="Qwen/Qwen3-4B",
            student_model="My-Qwen3-4B-Q4",
            teacher_tok_s=24.0,
            student_tok_s=72.0,
            speedup_factor=3.0,
            teacher_ttft_ms=180.0,
            student_ttft_ms=65.0,
            teacher_size_gb=8.0,
            student_size_gb=2.5,
            quality_retention_pct=97.2,
        )
        card = hf.generate_model_card(
            repo_id="user/my-qwen3",
            base_model_id="Qwen/Qwen3-4B",
            eval_report=report,
        )
        self.assertIn("Built with SmallerLanguageModel", card)
        self.assertIn("Before vs. After Evaluation Scorecard", card)
        self.assertIn("97.2%", card)
        self.assertIn("72.0 tok/s", card)

    def test_upload_large_folder_fallback(self) -> None:
        hf = HFHubClient()
        with tempfile.TemporaryDirectory() as tmp:
            cmd_small = hf.build_upload_command(tmp, "user/repo", total_bytes=100_000)
            self.assertEqual(cmd_small[1], "upload")
            cmd_large = hf.build_upload_command(tmp, "user/repo", total_bytes=LARGE_FOLDER_THRESHOLD_BYTES + 1)
            self.assertEqual(cmd_large[1], "upload-large-folder")


if __name__ == "__main__":
    unittest.main()
