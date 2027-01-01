"""Tests for SmallerLanguageModel Daemon HTTP/REST API, API Key Auth, Explorer, MCP API, and Remote Runner."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
import urllib.error
import urllib.request

from smallerlm.config.schema import ComputeSpec, StageBundle
from smallerlm.core.daemon.registry import RemoteDaemonStore
from smallerlm.core.daemon.server import DaemonConfig, DaemonServer, resolve_daemon_auth
from smallerlm.core.drivers import COMPUTE_FACTORY
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState


def _http_json(
    url: str,
    method: str = "GET",
    payload: object = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestDaemonAndMCPApi(unittest.TestCase):
    def test_resolve_daemon_auth_defaults_and_non_loopback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SecretStore(Path(tmp) / "secrets.json")
            # Loopback without explicit requirement -> open
            req, key, gen = resolve_daemon_auth(host="127.0.0.1", secrets_store=store)
            self.assertFalse(req)
            self.assertEqual(key, "")
            self.assertFalse(gen)

            # Non-loopback -> auto-generates and saves API key
            req2, key2, gen2 = resolve_daemon_auth(host="0.0.0.0", secrets_store=store)
            self.assertTrue(req2)
            self.assertTrue(key2.startswith("slm_"))
            self.assertTrue(gen2)

            # Explicit --no-auth overrides non-loopback
            req3, key3, _ = resolve_daemon_auth(host="0.0.0.0", no_auth=True, secrets_store=store)
            self.assertFalse(req3)
            self.assertEqual(key3, "")

    def test_api_key_auth_explorer_and_mcp_workflow(self) -> None:
        state = AppState(mock_mode=True)
        state.set_hardware(detect_hardware(mock=True))
        api_key = "slm_test_secret_key_12345"
        srv = DaemonServer(
            state,
            config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=True, api_key=api_key),
        )
        base_url = srv.start()
        try:
            # 1. Health & Explorer are accessible without key
            code, health = _http_json(f"{base_url}/api/v1/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["require_api_key"])

            with urllib.request.urlopen(f"{base_url}/explorer", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("SmallerLanguageModel Daemon", html)
                self.assertIn("API Key Required", html)

            # 2. Protected endpoints reject missing/wrong key
            code_unauth, _ = _http_json(f"{base_url}/api/v1/hardware")
            self.assertEqual(code_unauth, 401)
            code_wrong, _ = _http_json(f"{base_url}/api/v1/hardware", headers={"X-API-Key": "wrong"})
            self.assertEqual(code_wrong, 401)

            # 3. Both X-API-Key and Authorization: Bearer work
            code_x, hw_x = _http_json(f"{base_url}/api/v1/hardware", headers={"X-API-Key": api_key})
            self.assertEqual(code_x, 200)
            self.assertTrue(hw_x["hardware"]["is_mock"])

            auth_hdr = {"Authorization": f"Bearer {api_key}"}

            # 4. MCP JSON-RPC 2.0 handshake, tools/list, tools/call
            c1, init_res = _http_json(
                f"{base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                headers=auth_hdr,
            )
            self.assertEqual(c1, 200)
            self.assertEqual(init_res["result"]["serverInfo"]["name"], "smallerlm-daemon")

            c2, list_res = _http_json(
                f"{base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers=auth_hdr,
            )
            self.assertEqual(c2, 200)
            tool_names = {t["name"] for t in list_res["result"]["tools"]}
            self.assertIn("plan_pipeline", tool_names)
            self.assertIn("run_stage", tool_names)
            self.assertIn("generate_synthetic_dataset", tool_names)

            c3, plan_res = _http_json(
                f"{base_url}/mcp",
                method="POST",
                payload={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "plan_pipeline", "arguments": {}},
                },
                headers=auth_hdr,
            )
            self.assertEqual(c3, 200)
            plan_data = json.loads(plan_res["result"]["content"][0]["text"])
            self.assertTrue(plan_data["stages"])
        finally:
            srv.stop()

    def test_remote_daemon_driver_end_to_end_dispatch(self) -> None:
        state = AppState(mock_mode=True)
        state.set_hardware(detect_hardware(mock=True))
        api_key = "slm_remote_node_key_999"
        srv = DaemonServer(
            state,
            config=DaemonConfig(host="127.0.0.1", port=0, require_api_key=True, api_key=api_key),
        )
        base_url = srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                secrets = SecretStore(tmp_dir / "secrets.json")
                reg = RemoteDaemonStore(path=tmp_dir / "daemons.json", secrets=secrets)
                node = reg.upsert_node("gpu-box", base_url, api_key=api_key)

                # Confirm daemons.json does not contain plaintext api_key
                raw_json = (tmp_dir / "daemons.json").read_text(encoding="utf-8")
                self.assertNotIn(api_key, raw_json)

                pinged = reg.ping_node(node.id)
                self.assertEqual(pinged.last_status, "online")

                drv = COMPUTE_FACTORY.create("remote_daemon")
                drv._registry = reg  # type: ignore[attr-defined]
                drv._secrets = secrets  # type: ignore[attr-defined]

                logs: list[str] = []
                bundle = StageBundle(
                    stage_id="stage_1_test",
                    stage_name="Remote Test Stage",
                    adapter_name="_mock",
                    env_name="env_mock",
                    command=["python", "run.py"],
                    files={"run.py": "print('remote ok')"},
                    output_dir=str(tmp_dir / "remote_out"),
                )
                spec = ComputeSpec(provider="remote_daemon", daemon_id=node.id)
                res = drv.run_stage(bundle, spec, tmp_dir / "work", logs.append, mock=True)
                self.assertEqual(res.status, "completed")
                self.assertTrue(any("Remote Test Stage" in line for line in logs))
        finally:
            srv.stop()
