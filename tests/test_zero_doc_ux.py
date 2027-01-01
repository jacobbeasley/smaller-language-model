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
from smallerlm.ui.step_run import _parse_progress_line
from smallerlm.ui.theme import InfoHint, attach_tooltip
from smallerlm.ui.view_playground import PlaygroundView
from smallerlm.ui.view_projects import ProjectsView


class TestZeroDocUX(unittest.TestCase):
    def tearDown(self) -> None:
        import gc
        gc.collect()

    def test_ensure_sample_dataset_creates_valid_chatml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(ensure_sample_dataset(tmp))
            self.assertTrue(path.exists())
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 25)
            first = json.loads(lines[0])
            self.assertIn("messages", first)
            self.assertEqual(first["messages"][0]["role"], "user")
            self.assertIn("Jacob Beasley", first["messages"][0]["content"])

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

    def test_parse_progress_line_extracts_steps_and_downloads(self) -> None:
        self.assertEqual(
            _parse_progress_line(" 36%|███▌      | 18/50 [00:12<00:20, 1.50it/s]"),
            ("Step", 18, 50),
        )
        self.assertEqual(
            _parse_progress_line("Loading weights:  50%|█████     | 199/398 [00:02<00:02]"),
            ("Loading weights", 199, 398),
        )
        self.assertEqual(
            _parse_progress_line("Fetching 3 files:  33%|███▎      | 1/3 [00:45<01:30]"),
            ("Downloading files", 1, 3),
        )
        self.assertEqual(_parse_progress_line("Step 4 of 10 complete"), ("Step", 4, 10))
        self.assertIsNone(_parse_progress_line("Regular log line without progress"))

    def test_playground_project_selector_resolves_built_model(self) -> None:
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "my_model"
                out_dir.mkdir(parents=True, exist_ok=True)
                gguf = out_dir / "model-q4_k_m.gguf"
                gguf.write_text("mock", encoding="utf-8")

                state = AppState(mock_mode=True)
                state.set_hardware(detect_hardware(mock=True))
                state.update_project(name="Jacob Beasley Demo", base_model_id="Qwen/Qwen3-0.6B", output_dir=str(out_dir))
                pg = PlaygroundView(root, state)
                pg.refresh()
                self.assertEqual(pg.model_var.get(), str(gguf))
                self.assertTrue(len(pg.project_combo.cget("values")) >= 1)
        finally:
            root.destroy()

    def test_projects_view_lists_and_deletes_projects(self) -> None:
        from unittest.mock import patch

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                out_dir = home / "outputs" / "demo_proj"
                (out_dir / "stage_1_unsloth_gguf").mkdir(parents=True, exist_ok=True)
                (out_dir / "stage_1_unsloth_gguf" / "demo.gguf").write_bytes(b"123456")

                state = AppState(mock_mode=True)
                with patch("smallerlm.core.state.get_app_home", return_value=home):
                    items = state.list_all_projects()
                    self.assertEqual(len(items), 1)
                    self.assertEqual(items[0]["name"], "demo_proj")
                    self.assertEqual(items[0]["size_bytes"], 6)
                    self.assertEqual(items[0]["gguf_files"], [str(Path("stage_1_unsloth_gguf") / "demo.gguf")])

                    pv = ProjectsView(root, state)
                    pv._toggle_details(pv._project_key(items[0]))
                    self.assertIn(pv._project_key(items[0]), pv._expanded)

                    state.delete_project(output_dir=str(out_dir), delete_files=True)
                    self.assertFalse(out_dir.exists())
        finally:
            root.destroy()

    def test_playground_send_prompts_and_auto_submits_within_timeout(self) -> None:
        import time
        from unittest.mock import patch
        from smallerlm.core.inference.chat_loop import ChatResponse

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            state = AppState(mock_mode=False)
            state.set_hardware(detect_hardware(mock=True))
            pg = PlaygroundView(root, state)
            pg.use_mcp_var.set(False)
            pg.prompt_var.set("Hello model")

            # 1. User declines to start model -> prompt stays, nothing sent
            with patch("smallerlm.ui.view_playground.messagebox.askyesno", return_value=False) as ask_mock, \
                 patch.object(pg.server_mgr, "start_backend") as start_mock:
                pg._send_chat()
                ask_mock.assert_called_once()
                start_mock.assert_not_called()
                self.assertEqual(pg.prompt_var.get(), "Hello model")
                self.assertEqual(pg._messages, [])

            # 2. User accepts and server starts within timeout -> auto-submits
            def _fast_start(_backend: str, _target: str) -> str:
                pg.server_mgr.active_url = "http://127.0.0.1:8080/v1"
                return pg.server_mgr.active_url

            sent_calls = []

            def _fake_chat_turn(**kwargs):
                sent_calls.append(kwargs["messages"][-1]["content"])
                return ChatResponse(content="Hi there!", tokens_per_sec=20.0, ttft_ms=10.0)

            with patch("smallerlm.ui.view_playground.messagebox.askyesno", return_value=True), \
                 patch.object(pg.server_mgr, "start_backend", side_effect=_fast_start), \
                 patch("smallerlm.ui.view_playground.run_chat_turn", side_effect=_fake_chat_turn):
                pg._send_chat()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not sent_calls:
                    root.update()
                    time.sleep(0.02)
                self.assertEqual(sent_calls, ["Hello model"])
                self.assertEqual(pg.prompt_var.get(), "")
                self.assertEqual(pg.server_mgr.active_url, "http://127.0.0.1:8080/v1")

            # 3. User accepts, but server takes longer than timeout -> starts server, does NOT auto-submit
            pg.server_mgr.active_url = ""
            pg.AUTO_SUBMIT_TIMEOUT_MS = 50
            pg.prompt_var.set("Delayed message")

            def _slow_start(_backend: str, _target: str) -> str:
                time.sleep(0.15)
                pg.server_mgr.active_url = "http://127.0.0.1:8080/v1"
                return pg.server_mgr.active_url

            sent_calls.clear()
            with patch("smallerlm.ui.view_playground.messagebox.askyesno", return_value=True), \
                 patch.object(pg.server_mgr, "start_backend", side_effect=_slow_start), \
                 patch("smallerlm.ui.view_playground.run_chat_turn", side_effect=_fake_chat_turn):
                pg._send_chat()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and pg._starting_server:
                    root.update()
                    time.sleep(0.02)
                root.update()
                self.assertEqual(pg.server_mgr.active_url, "http://127.0.0.1:8080/v1")
                self.assertEqual(sent_calls, [])
                self.assertEqual(pg.prompt_var.get(), "Delayed message")
        finally:
            root.destroy()

    def test_app_shell_close_stops_running_playground_server(self) -> None:
        from unittest.mock import patch

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        state = AppState(mock_mode=True)
        state.set_hardware(detect_hardware(mock=True))
        shell = AppShell(root, state)
        shell.switch_view("playground")
        pg = shell._views["playground"]
        with patch.object(pg.server_mgr, "stop", wraps=pg.server_mgr.stop) as stop_mock:
            pg.server_mgr.active_url = "http://127.0.0.1:8080/v1"
            shell._on_close()
            self.assertGreaterEqual(stop_mock.call_count, 1)
            self.assertEqual(pg.server_mgr.active_url, "")

    def test_step_goal_shows_demo_banner_in_guided_mode_even_with_recents(self) -> None:
        from unittest.mock import patch
        from smallerlm.ui.step_goal import StepGoalView

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            state = AppState(mock_mode=True)
            state.guided_mode = True
            with patch.object(state, "get_recent_projects", return_value=[{"name": "Existing", "path": "a.smallerlm.json"}]):
                view = StepGoalView(root, state)
                self.assertEqual(view.demo_banner.winfo_manager(), "pack")
                view._dismiss_demo()
                self.assertEqual(view.demo_banner.winfo_manager(), "")
        finally:
            root.destroy()

    def test_playground_dropdown_matches_and_deduplicates_projects(self) -> None:
        from unittest.mock import patch

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                out1 = home / "outputs" / "quick_demo_jacob_beasley"
                out1.mkdir(parents=True, exist_ok=True)
                (out1 / "model.gguf").write_text("mock", encoding="utf-8")
                pf1 = out1 / "project.smallerlm.json"
                pf1.write_text('{"name": "Quick Demo", "base_model_id": "Qwen/Qwen3-0.6B"}', encoding="utf-8")

                out2 = home / "outputs" / "other_project"
                out2.mkdir(parents=True, exist_ok=True)

                state = AppState(mock_mode=True)
                state.set_hardware(detect_hardware(mock=True))
                state.update_project(name="Quick Demo", base_model_id="Qwen/Qwen3-0.6B", output_dir=str(out1), project_file=str(pf1))

                with patch("smallerlm.core.state.get_app_home", return_value=home):
                    pg = PlaygroundView(root, state)
                    pg.refresh()
                    values = list(pg.project_combo.cget("values"))
                    self.assertEqual(len(values), 2)
                    self.assertTrue(values[0].startswith("Current: Quick Demo"))
                    self.assertIn("other_project", values[1])
        finally:
            root.destroy()

    def test_playground_loading_indicator_and_shift_enter(self) -> None:
        import threading
        import time
        from unittest.mock import patch
        from smallerlm.core.inference.chat_loop import ChatResponse

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            state = AppState(mock_mode=True)
            state.set_hardware(detect_hardware(mock=True))
            pg = PlaygroundView(root, state)
            pg.pack(fill="both", expand=True)
            pg.use_mcp_var.set(False)
            pg.server_mgr.active_url = "http://127.0.0.1:11434/v1"

            # Shift+Enter should NOT submit; only Enter should submit
            self.assertTrue(bool(pg.chat_entry.bind("<Shift-Return>")))
            self.assertTrue(bool(pg.chat_entry.bind("<Return>")))
            pg.prompt_var.set("Test shift enter")
            root.update()

            class _FakeEvent:
                def __init__(self, state_val: int) -> None:
                    self.state = state_val

            with patch.object(pg, "_send_chat", wraps=pg._send_chat) as send_spy:
                self.assertEqual(pg._on_chat_return(_FakeEvent(1)), "break")  # type: ignore[arg-type]
                send_spy.assert_not_called()
                self.assertEqual(pg.prompt_var.get(), "Test shift enter")

            # Plain Enter submits and shows loading indicator under last message while generating
            started = threading.Event()
            release = threading.Event()

            def _slow_chat_turn(**kwargs):
                started.set()
                release.wait(timeout=3.0)
                return ChatResponse(content="Done!", tokens_per_sec=15.0, ttft_ms=20.0)

            with patch("smallerlm.ui.view_playground.run_chat_turn", side_effect=_slow_chat_turn):
                self.assertEqual(pg._on_chat_return(_FakeEvent(0)), "break")  # type: ignore[arg-type]
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not started.is_set():
                    root.update()
                    time.sleep(0.02)
                self.assertTrue(started.is_set())
                root.update()

                box_text = pg.chat_box.get("1.0", "end")
                self.assertIn("You: Test shift enter", box_text)
                self.assertIn("Generating", box_text)
                self.assertTrue(bool(pg.chat_box.tag_ranges("loading")))
                self.assertEqual(pg.perf_badge.cget("text"), "Generating...")

                release.set()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and bool(pg.chat_box.tag_ranges("loading")):
                    root.update()
                    time.sleep(0.02)
                root.update()

                self.assertFalse(bool(pg.chat_box.tag_ranges("loading")))
                final_text = pg.chat_box.get("1.0", "end")
                self.assertNotIn("Generating", final_text)
                self.assertIn("Assistant: Done!", final_text)

            # Error path also clears loading indicator
            pg.prompt_var.set("Trigger error")
            with patch("smallerlm.ui.view_playground.run_chat_turn", side_effect=RuntimeError("boom")):
                pg._send_chat()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and "[Error]" not in pg.chat_box.get("1.0", "end"):
                    root.update()
                    time.sleep(0.02)
                root.update()
                self.assertFalse(bool(pg.chat_box.tag_ranges("loading")))
                self.assertIn("[Error] boom", pg.chat_box.get("1.0", "end"))
        finally:
            root.destroy()

    def test_projects_delete_stops_model_and_deletes_folder(self) -> None:
        import io
        import json
        from unittest.mock import patch
        from smallerlm.core.inference.server_manager import stop_ollama_models_if_running

        # 1. Test stop_ollama_models_if_running sends keep_alive=0 for loaded models
        seen_payloads = []

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self.status = 200
                self._buf = io.BytesIO(body)

            def read(self) -> bytes:
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *_a) -> None:
                pass

        def _fake_urlopen(req, timeout=1.0):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/ps"):
                return _FakeResp(json.dumps({"models": [{"name": "jacob-demo:latest"}]}).encode("utf-8"))
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp(b"{}")

        with patch("smallerlm.core.inference.server_manager.urllib.request.urlopen", side_effect=_fake_urlopen):
            stopped = stop_ollama_models_if_running()
        self.assertEqual(stopped, ["jacob-demo:latest"])
        self.assertEqual(seen_payloads, [{"model": "jacob-demo:latest", "keep_alive": 0}])

        # 2. Test ProjectsView._delete_item confirmation, stop, and folder deletion (and no delete button in PlaygroundView)
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                out_dir = home / "outputs" / "proj_to_delete"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "model.gguf").write_text("mock", encoding="utf-8")

                state = AppState(mock_mode=False)
                state.set_hardware(detect_hardware(mock=True))
                state.update_project(name="Proj To Delete", output_dir=str(out_dir))

                with patch("smallerlm.core.state.get_app_home", return_value=home):
                    pg = PlaygroundView(root, state)
                    self.assertFalse(hasattr(pg, "delete_project_btn"))
                    self.assertFalse(hasattr(pg, "_browse_project_or_model"))
                    pg.server_mgr.active_url = "http://127.0.0.1:11434/v1"

                    pv = ProjectsView(root, state)
                    item = {"name": "Proj To Delete", "output_dir": str(out_dir), "project_file": "", "size_human": "4 B"}

                    # Cancel keeps folder and keeps serving
                    with patch("smallerlm.ui.view_projects.messagebox.askyesnocancel", return_value=None), \
                         patch.object(pg.server_mgr, "stop", wraps=pg.server_mgr.stop) as stop_mock, \
                         patch("smallerlm.ui.view_projects.stop_ollama_models_if_running") as ollama_stop_mock:
                        pv._delete_item(item)
                        stop_mock.assert_not_called()
                        ollama_stop_mock.assert_not_called()
                        self.assertTrue(out_dir.exists())

                    # Confirm deletes folder and stops server + Ollama
                    with patch("smallerlm.ui.view_projects.messagebox.askyesnocancel", return_value=True), \
                         patch.object(pg.server_mgr, "stop", wraps=pg.server_mgr.stop) as stop_mock, \
                         patch("smallerlm.ui.view_projects.stop_ollama_models_if_running") as ollama_stop_mock:
                        pv._delete_item(item)
                        stop_mock.assert_called_once()
                        ollama_stop_mock.assert_called_once()
                        self.assertFalse(out_dir.exists())
        finally:
            root.destroy()

    def test_theme_switch_rebuilds_shell_without_error_or_leaked_listeners(self) -> None:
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
            state.theme = "dark" if state.theme != "dark" else "light"
            shell._rebuild_shell()
            self.assertIn("wizard", shell._views)
        finally:
            root.destroy()

    def test_quick_demo_wizard_end_to_end_mock(self) -> None:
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
            wizard = shell._views["wizard"]
            step1 = wizard.step1  # type: ignore[attr-defined]
            step1._start_quick_demo()
            self.assertEqual(state.wizard_step, 3)
            self.assertIn("Jacob Beasley", state.project.name)
            self.assertTrue(Path(state.project.dataset_path).exists())
        finally:
            root.destroy()

    def test_daemon_view_cleanup_stops_running_server(self) -> None:
        from unittest.mock import MagicMock
        from smallerlm.ui.view_daemon import DaemonView

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display not available: {exc}")
            return
        try:
            state = AppState(mock_mode=True)
            state.set_hardware(detect_hardware(mock=True))
            dv = DaemonView(root, state)
            fake_srv = MagicMock()
            dv._daemon = fake_srv
            dv.cleanup()
            fake_srv.stop.assert_called_once()
            self.assertIsNone(dv._daemon)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
