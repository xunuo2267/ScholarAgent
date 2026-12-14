"""Opt-in Qwen check with synthetic local tools. No request without --execute."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scholaragent.model import Message, ModelAdapter, ModelResponse, StrictModel
from scholaragent.qwen import QwenAdapter, QwenConfig
from scholaragent.react import Budget, run
from scholaragent.tools import ToolRegistry, ToolSpec

MAX_ATTEMPTS = 6
TASK = (
    "这是合成工具调用测试，不是真实论文检索。请先用 lookup_doi 查询标识 "
    "DOI-DEMO-001；若返回 found=false，再根据返回的 title 用 search_title 查询；"
    "若 found=true，则直接回答。最终回答需明确说明结果是合成数据，不要声称是真实论文。"
)
TITLE = "Synthetic Study Alpha (test fixture)"


class LookupArgs(StrictModel):
    query: str


class TitleArgs(StrictModel):
    title: str


class CappedAdapter:
    def __init__(self, inner: ModelAdapter):
        self.inner = inner
        self.attempts = 0

    def generate(self, messages: list[Message], tools: list[dict] | None = None) -> ModelResponse:
        if self.attempts >= MAX_ATTEMPTS:
            raise RuntimeError("request attempt cap reached")
        self.attempts += 1  # Counts failed requests too; the SDK has max_retries=0.
        return self.inner.generate(messages, tools)


def registry_for(doi_found: bool) -> ToolRegistry:
    registry = ToolRegistry()

    def lookup_doi(args: LookupArgs):
        return {"found": doi_found, "title": TITLE, "synthetic": True}

    def search_title(args: TitleArgs):
        return {"found": args.title == TITLE, "title": TITLE, "synthetic": True}

    registry.register(ToolSpec("lookup_doi", "Look up a synthetic DOI test identifier.", LookupArgs, lookup_doi))
    registry.register(ToolSpec("search_title", "Search synthetic test records by title.", TitleArgs, search_title))
    return registry


def check_scenario(state: dict, doi_found: bool) -> tuple[bool, str, list[str]]:
    calls = [call.name for message in state["messages"] if message.role == "assistant"
             for call in message.tool_calls]
    expected = ["lookup_doi"] if doi_found else ["lookup_doi", "search_title"]
    tool_messages = [message for message in state["messages"] if message.role == "tool"]
    expected_model_calls = 2 if doi_found else 3
    if calls != expected or len(tool_messages) != len(expected):
        return False, "tool_sequence", calls
    if state["status"] != "answered" or state["model_calls"] != expected_model_calls:
        return False, "final_state_or_model_count", calls
    if state["tool_calls"] != len(expected) or len(state["usage_history"]) != expected_model_calls:
        return False, "execution_or_usage_count", calls
    if state["tokens"] != sum(usage.total_tokens for usage in state["usage_history"]):
        return False, "usage_total", calls
    for index, message in enumerate(tool_messages):
        payload = json.loads(message.content)
        assistant_calls = [call for assistant in state["messages"] if assistant.role == "assistant"
                           for call in assistant.tool_calls]
        if message.tool_call_id != assistant_calls[index].id:
            return False, "tool_call_id", calls
        if payload.get("result", {}).get("synthetic") is not True:
            return False, "tool_result", calls
        if payload["result"].get("found") is not (doi_found if index == 0 else True):
            return False, "tool_result", calls
    final = state["messages"][-1]
    if (final.role != "assistant" or not final.content or final.tool_calls
            or not any(word in final.content.lower() for word in ("合成", "synthetic"))):
        return False, "final_answer", calls
    return True, "passed", calls


def summary(label: str, state: dict, passed: bool, reason: str, calls: list[str]) -> dict:
    # Only counters, call names and booleans. No prompt, response body, arguments, key or URL.
    trace = []
    for event in state["trace"]:
        trace.append({key: event[key] for key in ("event", "attempt", "name", "reason") if key in event})
    usage_total = {key: sum(getattr(u, key) for u in state["usage_history"])
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return {"scenario": label, "status": "PASS" if passed else "FAIL", "reason": reason,
            "end_reason": state["status"], "tool_order": calls,
            "model_calls": state["model_calls"], "tool_executions": state["tool_calls"],
            "tool_results": [json.loads(m.content).get("result", {}).get("found")
                             for m in state["messages"] if m.role == "tool"],
            "final_answer_present": bool(state["messages"][-1].content) if state["messages"] else False,
            "usage_per_call": [u.model_dump() for u in state["usage_history"]],
            "usage_total": usage_total, "trace": trace}


def main() -> int:
    parser = argparse.ArgumentParser(description="Opt-in P2 Qwen synthetic feedback check")
    parser.add_argument("--execute", action="store_true", help="Allow up to six real requests after authorization")
    args = parser.parse_args()
    if not args.execute:
        parser.error("real requests disabled; pass --execute only after user authorization")

    # Pin the endpoint, model and request limits regardless of optional environment aliases.
    config = QwenConfig(api_key=QwenConfig.from_env().api_key, model="qwen-flash",
                        timeout_seconds=20, max_output_tokens=256)
    adapter = CappedAdapter(QwenAdapter(config))
    all_usage = []
    for label, found in (("A", True), ("B", False)):
        state = run(adapter, registry_for(found), [Message(role="user", content=TASK)],
                    Budget(model_calls=3, tool_calls=3, tokens=8000))
        passed, reason, calls = check_scenario(state, found)
        all_usage.extend(state["usage_history"])
        print(json.dumps({**summary(label, state, passed, reason, calls),
                          "total_request_attempts": adapter.attempts}, ensure_ascii=False))
        if not passed:
            return 1  # No subsequent scenario or retry after any failure.
    print(json.dumps({"overall": "PASS", "request_attempts": adapter.attempts,
                      "usage_total": {key: sum(getattr(u, key) for u in all_usage)
                                      for key in ("prompt_tokens", "completion_tokens", "total_tokens")}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
