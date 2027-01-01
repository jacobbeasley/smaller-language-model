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

    def test_real_test_report_renders_markdown_and_html(self) -> None:
        from pathlib import Path
        import tempfile

        try:
            from tests._real_report import BeforeAfterComparison, MetricComparison, RealTestCaseReport, RealTestReportCollector
        except ImportError:
            from _real_report import BeforeAfterComparison, MetricComparison, RealTestCaseReport, RealTestReportCollector  # type: ignore[no-redef]

        with tempfile.TemporaryDirectory() as tmp:
            col = RealTestReportCollector(report_dir=Path(tmp))
            col.record(
                RealTestCaseReport(
                    test_id="test_02_demo",
                    title="Jacob Beasley Fine-Tune",
                    description="Fine-tunes Qwen3-0.6B on 56 career facts.",
                    status="PASS",
                    elapsed_seconds=120.5,
                    base_model="Qwen/Qwen3-0.6B",
                    output_model="Qwen3-0.6B.Q4_K_M.gguf",
                    process_steps=["Load base model", "Unsloth QLoRA SFT", "Export GGUF"],
                    training_data="56 ChatML rows (sample_jacob_beasley.jsonl)",
                    metrics=[
                        MetricComparison(label="File Size", before="1,140 MB", after="460 MB", delta="-59.6%"),
                    ],
                    comparisons=[
                        BeforeAfterComparison(
                            question="Who is Jacob Beasley?",
                            expected="Centroid / Beasley Media / CISSP",
                            before_answer="I do not know who Jacob Beasley is.",
                            after_answer="Jacob Beasley is Principal of Beasley Media and Technology, LLC.",
                            passed=True,
                        )
                    ],
                )
            )
            paths = col.write_reports()
            md = paths["markdown"].read_text(encoding="utf-8")
            html_txt = paths["html"].read_text(encoding="utf-8")
            self.assertIn("Jacob Beasley Fine-Tune", md)
            self.assertIn("Before (Base Model)", md)
            self.assertIn("I do not know who Jacob Beasley is.", html_txt)
            self.assertIn("Beasley Media and Technology, LLC", html_txt)


if __name__ == "__main__":
    unittest.main()
