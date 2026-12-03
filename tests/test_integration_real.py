"""Tier 1: Opt-in real integration test using ungated Qwen/Qwen3-0.6B (skipped unless RUN_REAL_TESTS=1)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.mcp.client import MCPClient


@unittest.skipUnless(os.environ.get("RUN_REAL_TESTS") == "1", "Set RUN_REAL_TESTS=1 to run real Qwen/Qwen3-0.6B integration tests.")
class TestIntegrationReal(unittest.TestCase):
    def test_qwen3_06b_download_and_mcp_web_search(self) -> None:
        hf = HFHubClient()
        with tempfile.TemporaryDirectory() as tmp:
            res = hf.download_model(
                "Qwen/Qwen3-0.6B",
                local_dir=Path(tmp) / "qwen3_06b",
                include="config.json",
                mock=False,
            )
            self.assertTrue(res.get("ok"), msg=str(res))
            self.assertTrue((Path(tmp) / "qwen3_06b" / "config.json").exists())

        client = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
        client.connect()
        try:
            tools = client.list_tools()
            self.assertTrue(any(t["name"] == "web_search" for t in tools))
            out = client.call_tool("web_search", {"query": "Qwen3-0.6B Hugging Face", "max_results": 2})
            self.assertTrue(len(out) > 0)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
