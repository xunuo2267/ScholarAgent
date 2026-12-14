"""Opt-in real Qwen P1 check. Never imported or run by the offline suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, ConfigDict

from scholaragent.graph import build_p1_graph
from scholaragent.model import Message, ModelAdapter, ModelResponse
from scholaragent.qwen import QwenAdapter, QwenConfig


MAX_ATTEMPTS = 4


class NumberArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: int


class CappedAdapter:
    def __init__(self, inner: ModelAdapter):
        self.inner = inner
        self.attempts = 0

    def generate(self, messages: list[Message], tools: list[dict] | None = None) -> ModelResponse:
        if self.attempts >= MAX_ATTEMPTS:
            raise RuntimeError("P1 request-attempt cap reached")
        self.attempts += 1  # count before request, including failures
        return self.inner.generate(messages, tools)


def main() -> int:
    parser = argparse.ArgumentParser(description="Opt-in P1 real Qwen protocol check")
    parser.add_argument("--execute", action="store_true", help="Required to permit real API calls")
    args = parser.parse_args()
    if not args.execute:
        parser.error("real requests disabled; pass --execute after user authorization")

    config = QwenConfig.from_env()
    adapter = CappedAdapter(QwenAdapter(config))
    plain = adapter.generate([Message(role="user", content="Reply with exactly: P1 ready")])
    if plain.error or not plain.message or not plain.message.content or plain.message.tool_calls:
        raise RuntimeError("plain-answer check failed; no further API requests")

    spec = {"type": "function", "function": {
        "name": "double_number", "description": "Double a local integer.",
        "parameters": NumberArgs.model_json_schema(),
    }}
    graph = build_p1_graph(
        adapter, "double_number", NumberArgs, lambda data: data.value * 2, spec,
    )
    state = graph.invoke({"messages": [Message(
        role="user", content="Call double_number with value 7, then answer using its returned result."
    )]})
    if state["status"] != "answered" or len(state.get("tool_results", [])) != 1:
        raise RuntimeError("function-calling check failed")
    assistant_calls = state["messages"][1].tool_calls
    tool_message = state["tool_results"][0]
    if (len(assistant_calls) != 1 or assistant_calls[0].id != tool_message.tool_call_id
            or json.loads(tool_message.content) != {"result": 14}
            or not state["response"].message.content):
        raise RuntimeError("tool-call ID, execution, or final-answer check failed")

    # Only protocol and usage summaries are printed; no prompt, response text, key, or URL.
    print(json.dumps({
        "status": "PASS", "model": config.model, "attempts": adapter.attempts,
        "plain_usage": plain.usage.model_dump() if plain.usage else None,
        "graph_usage_per_call": [u.model_dump() for u in state["usage_history"]],
        "graph_usage_total": state["usage_total"].model_dump(),
        "all_observed_tokens": (plain.usage.total_tokens if plain.usage else 0)
        + state["usage_total"].total_tokens,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
