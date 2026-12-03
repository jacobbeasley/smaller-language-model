"""Unit tests for zero-documentation UX helpers, contextual help, error actions, and Guided Mode."""

from __future__ import annotations

import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path

from smallerlm.core.data_prep import ensure_sample_dataset
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.state import AppState
from smallerlm.ui.app_shell import AppShell
from smallerlm.ui.dialogs import get_context_help, match_error_action
from smallerlm.ui.theme import InfoHint, attach_tooltip


class TestZeroDocUX(unittest.TestCase):
    def test_ensure_sample_dataset_creates_valid_chatml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(ensure_sample_dataset(tmp))
            self.assertTrue(path.exists())
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 5)
            first = json.loads(lines[0])
            self.assertIn("messages", first)
            self.assertEqual(first["messages"][0]["role"], "user")

    def test_context_help_adapts_to_view_and_step(self) -> None:
        t1, _, _ = get_context_help("wizard", 1)
        t2, _, _ = get_context_help("wizard", 2)
        t3, _, _ = get_context_help("dataset_studio", 1)
        self.assertIn("Step 1", t1)
        self.assertIn("Step 2", t2)
        self.assertIn("Dataset Studio", t3)
        self.assertNotEqual(t1, t2)

    def test_match_error_action_returns_quick_fix(self) -> None:
        self.assertEqual(match_error_action("HTTP 401 Unauthorized"), ("Open Cloud Accounts", "goto_cloud"))
        self.assertEqual(match_error_action("No module named 'unsloth'"), ("Open Environments", "goto_envs"))
        self.assertEqual(match_error_action("CUDA out of memory"), ("Enable 2-Min Smoke Test", "enable_smoke"))
        self.assertIsNone(match_error_action("completely unknown failure"))

    def test_tooltip_infohint_and_guided_mode_in_shell(self) -> None:
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            state = AppState(mock_mode=True)
            state.set_hardware(detect_hardware(mock=True))
            shell = AppShell(root, state)

            lbl = tk.Label(root, text="Test")
            tip = attach_tooltip(lbl, "Helpful hint")
            hint = InfoHint(root, "Another hint", bg="#FFFFFF")
            self.assertEqual(tip.text, "Helpful hint")
            self.assertEqual(hint.cget("text"), "ⓘ")

            state.set_wizard_step(3)
            wizard = shell._views["wizard"]
            step3 = wizard.step3  # type: ignore[attr-defined]
            state.guided_mode = True
            step3.refresh()
            self.assertFalse(bool(step3.eng_toggle_btn.winfo_manager()))

            state.guided_mode = False
            step3.refresh()
            self.assertTrue(bool(step3.eng_toggle_btn.winfo_manager()))
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
