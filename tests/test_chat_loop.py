"""Tests for OpenAI-compatible HTTP chat loop, Qwen3 sampling, and MCP tool calling."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import unittest

from smallerlm.core.inference.chat_loop import get_qwen3_sampling, run_chat_turn
from smallerlm.core.mcp.client import MCPClient


class TestChatLoop(unittest.TestCase):
    def test_qwen3_sampling_parameters(self) -> None:
        think = get_qwen3_sampling(thinking_mode=True)
        no_think = get_qwen3_sampling(thinking_mode=False)
        self.assertEqual(think["temperature"], 0.6)
        self.assertEqual(think["top_p"], 0.95)
        self.assertEqual(no_think["temperature"], 0.7)
        self.assertEqual(no_think["top_p"], 0.8)

    def test_live_http_tool_calling_loop_with_local_fixture(self) -> None:
        os.environ["SMALLERLM_MCP_OFFLINE_MOCK"] = "1"
        call_count = {"n": 0}

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                call_count["n"] += 1
                if call_count["n"] == 1:
                    body = {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "web_search", "arguments": '{"query": "Qwen3"}'},
                                }],
                            }
                        }],
                        "usage": {"completion_tokens": 12},
                    }
                else:
                    body = {
                        "choices": [{"message": {"role": "assistant", "content": "Qwen3-4B is Apache 2.0."}}],
                        "usage": {"completion_tokens": 18},
                    }
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        client = MCPClient({"id": "builtin_web_search", "transport": "stdio", "builtin": True})
        client.connect()
        try:
            resp = run_chat_turn(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="Qwen/Qwen3-4B",
                messages=[{"role": "user", "content": "Search Qwen3 license"}],
                thinking_mode=True,
                mcp_clients=[client],
                mock=False,
            )
            self.assertEqual(resp.content, "Qwen3-4B is Apache 2.0.")
            self.assertEqual(len(resp.tool_events), 1)
            self.assertEqual(resp.tool_events[0].name, "web_search")
            self.assertEqual(resp.used_sampling["temperature"], 0.6)
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            os.environ.pop("SMALLERLM_MCP_OFFLINE_MOCK", None)


if __name__ == "__main__":
    unittest.main()
