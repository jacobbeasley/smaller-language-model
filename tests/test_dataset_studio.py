"""Tests for Dataset Studio: PII scrubbing, chunking, budget cap, dedupe, and 90/10 split."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from smallerlm.config.schema import DatasetRecipeConfig
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.doc_chunker import chunk_text, extract_text_from_file
from smallerlm.core.dataset_studio.formatter import split_and_export
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.dataset_studio.pii_scrubber import scrub_pii


class TestDatasetStudio(unittest.TestCase):
    def test_pii_scrubber_redacts_all_categories(self) -> None:
        sample = (
            "Contact alice@example.com or 555-234-5678. "
            "SSN 123-45-6789, key sk-abcdefghijklmnop1234, "
            "HF hf_abcdefghijklmnop1234, card 4111 1111 1111 1111."
        )
        res = scrub_pii(sample)
        self.assertEqual(res.counts["email"], 1)
        self.assertEqual(res.counts["phone"], 1)
        self.assertEqual(res.counts["ssn"], 1)
        self.assertEqual(res.counts["api_key"], 2)
        self.assertEqual(res.counts["credit_card"], 1)
        self.assertNotIn("alice@example.com", res.text)
        self.assertNotIn("sk-abcdefghijklmnop1234", res.text)
        self.assertIn("[REDACTED_EMAIL]", res.text)
        self.assertIn("[REDACTED_CC]", res.text)

    def test_docx_and_txt_chunker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "sample.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Hello SmallerLM DOCX</w:t></w:r></w:p></w:body>"
                "</w:document>"
            )
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
            extracted = extract_text_from_file(docx_path)
            self.assertIn("Hello SmallerLM DOCX", extracted)
            chunks = chunk_text("A" * 3000, chunk_chars=1200, overlap_chars=100)
            self.assertGreaterEqual(len(chunks), 3)

    def test_mock_generation_budget_cap_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            cfg = DatasetRecipeConfig(
                recipe_type="domain_series",
                domain_description="Support bot for alice@example.com",
                target_rows=20,
                hard_budget_usd=0.01,  # $0.002/row -> stops at 5 rows
                scrub_pii=True,
            )
            res = generate_dataset(cfg, workdir, mock=True)
            self.assertTrue(res["budget_stopped"])
            self.assertEqual(len(res["rows"]), 5)
            self.assertGreaterEqual(res["redactions"], 1)

            # Raise budget and resume from draft.jsonl
            cfg.hard_budget_usd = 1.0
            res2 = generate_dataset(cfg, workdir, mock=True)
            self.assertFalse(res2["budget_stopped"])
            self.assertEqual(len(res2["rows"]), 20)

    def test_auditor_dedupe_and_90_10_split(self) -> None:
        rows = [
            {"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i}"}], "judge_score": 4.5}
            for i in range(10)
        ]
        # Add duplicate and low-score row
        rows.append({"messages": [{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "A0"}], "judge_score": 4.5})
        rows.append({"messages": [{"role": "user", "content": "Bad"}, {"role": "assistant", "content": "Low"}], "judge_score": 1.0})

        kept, stats = audit_and_filter_rows(rows, min_judge_score=3.5, deduplicate=True)
        self.assertEqual(stats["kept"], 10)
        self.assertEqual(stats["duplicates"], 1)
        self.assertEqual(stats["low_score"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            split = split_and_export(kept, Path(tmp), fmt="chatml")
            self.assertEqual(split["train_count"], 9)
            self.assertEqual(split["val_count"], 1)
            self.assertTrue(Path(split["train_path"]).exists())
            self.assertTrue(Path(split["val_path"]).exists())


if __name__ == "__main__":
    unittest.main()
