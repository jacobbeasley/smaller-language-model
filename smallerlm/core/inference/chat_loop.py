"""Zero-dependency OpenAI-compatible HTTP chat client + MCP tool-calling loop."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.request

from smallerlm.core.mcp.client import MCPClient, mcp_tools_to_openai_tools
from smallerlm.core.state import load_defaults


@dataclass
class ToolCallEvent:
    name: str
    arguments: Dict[str, Any]
    result: str


@dataclass
class ChatResponse:
    content: str
    tokens_per_sec: float
    ttft_ms: float
    tool_events: List[ToolCallEvent] = field(default_factory=list)
    used_sampling: Dict[str, Any] = field(default_factory=dict)


def get_qwen3_sampling(thinking_mode: bool) -> Dict[str, Any]:
    defaults = load_defaults().get("qwen3_sampling", {})
    key = "think" if thinking_mode else "no_think"
    cfg = defaults.get(key) or ({"temperature": 0.6, "top_p": 0.95, "top_k": 20} if thinking_mode else {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
    return dict(cfg)


def _post_chat_completions(
    base_url: str,
    payload: Dict[str, Any],
    api_key: str = "smallerlm",
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_chat_turn(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    thinking_mode: bool = False,
    mcp_clients: Optional[List[MCPClient]] = None,
    confirm_tool_cb: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    mock: bool = False,
    max_tool_hops: int = 4,
) -> ChatResponse:
    sampling = get_qwen3_sampling(thinking_mode)

    # Collect enabled MCP tools
    tool_to_client: Dict[str, MCPClient] = {}
    all_mcp_tools: List[Dict[str, Any]] = []
    for client in mcp_clients or []:
        for t in client.list_tools():
            tool_to_client[t["name"]] = client
            all_mcp_tools.append(t)
    openai_tools = mcp_tools_to_openai_tools(all_mcp_tools)

    if mock:
        t0 = time.monotonic()
        tool_events: List[ToolCallEvent] = []
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if tool_to_client and ("search" in last_user.lower() or "web" in last_user.lower() or "latest" in last_user.lower()):
            tname = "web_search" if "web_search" in tool_to_client else next(iter(tool_to_client))
            targs = {"query": last_user, "max_results": 3} if tname == "web_search" else {}
            if confirm_tool_cb is None or confirm_tool_cb(tname, targs):
                res_txt = tool_to_client[tname].call_tool(tname, targs)
                tool_events.append(ToolCallEvent(name=tname, arguments=targs, result=res_txt))
        think_prefix = "<think>\nAnalyzing request with Qwen3 reasoning parameters...\n</think>\n\n" if thinking_mode else ""
        answer = f"{think_prefix}[Mock {model}] Response to: {last_user}"
        if tool_events:
            answer += f"\n\n(Grounded with {len(tool_events)} MCP tool call(s): {', '.join(e.name for e in tool_events)})"
        elapsed = max(0.02, time.monotonic() - t0)
        return ChatResponse(
            content=answer,
            tokens_per_sec=68.4,
            ttft_ms=round(elapsed * 1000, 1),
            tool_events=tool_events,
            used_sampling=sampling,
        )

    conv = list(messages)
    tool_events = []
    t_start = time.monotonic()
    ttft_ms = 0.0
    final_content = ""
    total_tokens = 0

    for _hop in range(max_tool_hops):
        payload: Dict[str, Any] = {
            "model": model,
            "messages": conv,
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling.get("top_k", 20),
            "chat_template_kwargs": {"enable_thinking": bool(thinking_mode)},
            "stream": False,
        }
        if openai_tools:
            payload["tools"] = openai_tools

        resp = _post_chat_completions(base_url, payload)
        if ttft_ms == 0.0:
            ttft_ms = round((time.monotonic() - t_start) * 1000, 1)

        usage = resp.get("usage") or {}
        comp_tokens = usage.get("completion_tokens")
        total_tokens += int(comp_tokens) if isinstance(comp_tokens, (int, float)) else 24
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            final_content = msg.get("content") or ""
            break

        conv.append(msg)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                targs = {}

            if confirm_tool_cb is not None and not confirm_tool_cb(tname, targs):
                tool_output = "Tool execution declined by user."
            elif tname in tool_to_client:
                try:
                    tool_output = tool_to_client[tname].call_tool(tname, targs)
                except Exception as exc:
                    tool_output = f"Tool '{tname}' failed: {exc}"
            else:
                tool_output = f"Tool '{tname}' is not available."

            tool_events.append(ToolCallEvent(name=tname, arguments=targs, result=tool_output))
            conv.append({
                "role": "tool",
                "tool_call_id": tc.get("id", tname),
                "content": tool_output,
            })

    total_sec = max(0.01, time.monotonic() - t_start)
    return ChatResponse(
        content=final_content,
        tokens_per_sec=round(total_tokens / total_sec, 1),
        ttft_ms=ttft_ms,
        tool_events=tool_events,
        used_sampling=sampling,
    )
