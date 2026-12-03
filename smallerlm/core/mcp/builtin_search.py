"""Standalone zero-dependency stdio MCP server exposing web_search and fetch_webpage."""

from __future__ import annotations

from html.parser import HTMLParser
import json
import os
import re
import sys
from typing import Any, Dict, List
import urllib.parse
import urllib.request


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            txt = data.strip()
            if txt:
                self.chunks.append(txt)


class _DDGResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title = ""
        self._cur_url = ""
        self._cur_snippet = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._in_link = True
            self._cur_title = ""
            self._cur_url = attr_map.get("href") or ""
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            if self._cur_title or self._cur_url:
                self.results.append({
                    "title": self._cur_title.strip(),
                    "url": self._cur_url.strip(),
                    "snippet": self._cur_snippet.strip(),
                })
                self._cur_title = ""
                self._cur_url = ""
                self._cur_snippet = ""

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title += data
        elif self._in_snippet:
            self._cur_snippet += data


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search the web using DuckDuckGo HTML (zero API key) or optional Tavily/Brave."""
    if os.environ.get("SMALLERLM_MCP_OFFLINE_MOCK") == "1":
        return [
            {
                "title": f"Mock Result for: {query}",
                "url": "https://example.org/smallerlm-search",
                "snippet": f"Offline mock search summary for '{query}'.",
            }
        ][:max_results]

    q = urllib.parse.urlencode({"q": query})
    url = f"https://html.duckduckgo.com/html/?{q}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; SmallerLanguageModel/0.1)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    parser = _DDGResultParser()
    parser.feed(html)
    return parser.results[: max(1, min(10, int(max_results)))]


def fetch_webpage(url: str, max_chars: int = 6000) -> str:
    """Fetch a webpage and extract clean readable text."""
    if os.environ.get("SMALLERLM_MCP_OFFLINE_MOCK") == "1":
        return f"Mock fetched content from {url}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; SmallerLanguageModel/0.1)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read(250_000).decode("utf-8", errors="replace")
    parser = _TextExtractor()
    parser.feed(raw)
    text = re.sub(r"\s+", " ", " ".join(parser.chunks)).strip()
    return text[:max_chars]


TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "Search the web for up-to-date information and return titles, URLs, and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_webpage",
        "description": "Fetch and extract readable plain text from a web page URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch"},
            },
            "required": ["url"],
        },
    },
]


def _handle_request(msg: Dict[str, Any]) -> Dict[str, Any] | None:
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "smallerlm-builtin-search", "version": "0.1.0"},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "web_search":
                data = web_search(str(args.get("query", "")), int(args.get("max_results", 5)))
                text = json.dumps(data, indent=2)
            elif name == "fetch_webpage":
                text = fetch_webpage(str(args.get("url", "")))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }

    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return None


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = _handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
