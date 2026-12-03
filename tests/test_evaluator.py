"""Tests for Before vs. After Evaluation Scorecard & Markdown rendering."""

from __future__ import annotations

import unittest

from smallerlm.core.eval.evaluator import render_scorecard_markdown, run_evaluation


class TestEvaluator(unittest.TestCase):
    def test_mock_evaluation_and_markdown_scorecard(self) -> None:
        report = run_evaluation(
            teacher_model="Qwen/Qwen3-4B",
            student_model="My-Qwen3-4B-Q4",
            mock=True,
        )
        self.assertGreater(report.student_tok_s, report.teacher_tok_s)
        self.assertGreater(report.speedup_factor, 1.0)
        self.assertGreater(report.quality_retention_pct, 90.0)
        md = render_scorecard_markdown(report)
        self.assertIn("Before vs. After Evaluation Scorecard", md)
        self.assertIn("Qwen/Qwen3-4B", md)
        self.assertIn("My-Qwen3-4B-Q4", md)


if __name__ == "__main__":
    unittest.main()
