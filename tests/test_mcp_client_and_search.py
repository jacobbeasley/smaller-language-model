"""Tests for pure-Python MCP client, built-in Web Search stdio server, and mcp.json store."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from smallerlm.core.mcp.client import MCPClient, mcp_tools_to_openai_tools
from smallerlm.core.mcp.config_store import MCPConfigStore


class TestMCPClientAndSearch(unittest.TestCase):
    def test_builtin_search_stdio_handshake_and_tool_call(self) -> None:
        old = os.environ.get("SMALLERLM_MCP_OFFLINE_MOCK")
        os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = "1"
        try:
            client = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
            init_resp = client.connect()
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "smallerlm-builtin-search")

            tools = client.list_tools()
            names = [t["name"] for t in tools]
            self.assertIn("web_search", names)
            self.assertIn("fetch_webpage", names)

            oai_tools = mcp_tools_to_openai_tools(tools)
            self.assertEqual(oai_tools[0]["type"], "function")

            out = client.call_tool("web_search", {"query": "Qwen3-4B", "max_results": 2})
            self.assertIn("Mock Result for: Qwen3-4B", out)
            client.close()
        finally:
            if old is None:
                os.environ.pop("SMALLERLM_MCP_OFFLINE_MOCK", None)
            else:
                os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = old

    def test_mcp_config_store_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MCPConfigStore(Path(tmp) / "mcp.json")
            enabled = store.get_enabled_servers()
            self.assertTrue(any(s["id"] == "builtin_web_search" for s in enabled))
            store.set_enabled("builtin_web_search", False)
            self.assertEqual(store.get_enabled_servers(), [])


if __name__ == "__main__":
    unittest.main()
