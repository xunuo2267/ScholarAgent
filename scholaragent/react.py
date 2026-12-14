"""Bounded LangGraph feedback loop; no network access of its own."""
import hashlib
import json
from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from pydantic import Field
from scholaragent.model import StrictModel, Message, ModelAdapter, Usage
from scholaragent.tools import ToolRegistry, dispatch, tool_message


class Budget(StrictModel):
    model_calls: int = Field(default=8, ge=0)
    tool_calls: int = Field(default=12, ge=0)
    tokens: int = Field(default=8000, ge=0)
    output_reserve: int = Field(default=0, ge=0)


class RunState(TypedDict):
    messages: list[Message]
    model_calls: int
    tool_calls: int
    tokens: int
    usage_history: list[Usage]
    seen: set[str]
    trace: list[dict]
    status: str


def run(adapter: ModelAdapter, registry: ToolRegistry, messages: list[Message],
        budget: Budget | None = None, allowed: set[str] | None = None, *,
        terminal_tool: str | None = None) -> RunState:
    budget = budget or Budget()

    def model(state):
        reason = ("token_budget" if state["tokens"] >= budget.tokens else
                  "model_budget" if state["model_calls"] >= budget.model_calls else None)
        if reason:
            return {"status": reason}
        if budget.output_reserve:
            # The dialogue only grows. Reuse billed usage for the existing prefix,
            # and budget new tool observations by UTF-8 size. This is a conservative
            # estimate, not a provider tokenizer. Actual usage is still authoritative.
            if state["usage_history"]:
                estimate = state["usage_history"][-1].total_tokens
                for msg in reversed(state["messages"]):
                    if msg.role != "tool":
                        break
                    estimate += len(msg.model_dump_json().encode("utf-8"))
            else:
                estimate = len(json.dumps([[m.model_dump() for m in state["messages"]],
                                           registry.schemas()], ensure_ascii=False).encode("utf-8"))
            remaining = budget.tokens - state["tokens"]
            if estimate + budget.output_reserve > remaining:
                return {"status": "token_budget", "trace": [*state["trace"], {
                    "event": "token_preflight_stop", "remaining": remaining,
                    "estimated_input": estimate, "output_reserve": budget.output_reserve}]}
        count = state["model_calls"] + 1
        trace = [*state["trace"], {"event": "model_call", "attempt": count}]
        try:
            response = adapter.generate(state["messages"], registry.schemas())
        except Exception:
            return {"model_calls": count, "trace": trace, "status": "model_error"}
        history = [*state["usage_history"]]
        if response.usage is not None:
            history.append(response.usage)
        tokens = sum(u.total_tokens for u in history)
        trace.append({"event": "model_result", "usage": response.usage.model_dump() if response.usage else None,
                      "finish_reason": response.finish_reason,
                      "error": response.error.model_dump() if response.error else None})
        out = {"model_calls": count, "tokens": tokens, "usage_history": history, "trace": trace}
        if response.error or response.message is None or response.message.role != "assistant":
            return {**out, "status": "model_error"}
        out["messages"] = [*state["messages"], response.message]
        if response.usage is None:
            return {**out, "status": "usage_unavailable"}
        if response.finish_reason == 'length':
            return {**out, "status": "model_length"}
        if tokens >= budget.tokens:
            return {**out, "status": "token_budget"}
        calls = response.message.tool_calls
        ids = [c.id for c in calls]
        if len(ids) != len(set(ids)) or any(i in state["seen"] for i in ids):
            # Never send ambiguous duplicate IDs back to a provider.
            return {**out, "status": "duplicate_tool_call_id"}
        return {**out, "status": "execute" if calls else "answered"}

    def execute(state):
        seen = set(state["seen"])
        count = state["tool_calls"]
        trace = [*state["trace"]]
        observations = []
        exhausted = False
        for call in state["messages"][-1].tool_calls:
            fingerprint = hashlib.sha256(json.dumps({'name': call.name, 'arguments': call.arguments},
                sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
            trace.append({"event": "tool_request", "id": call.id, "name": call.name,
                          "request_fingerprint": fingerprint})
            result, attempted = dispatch(call, registry, seen, budget.tool_calls - count, allowed)
            count += int(attempted)
            exhausted |= count >= budget.tool_calls
            observations.append(result)
            trace.append({"event": "tool_result", "id": call.id, "content": result.content})
            if call.name == terminal_tool and attempted and "result" in json.loads(result.content):
                # dispatch already checked remaining > 0. Completing on the last
                # permitted action requires neither a retry nor an acknowledgement.
                return {"messages": [*state["messages"], *observations], "seen": seen,
                        "tool_calls": count, "trace": trace, "status": "tool_completed"}
        return {"messages": [*state["messages"], *observations], "seen": seen,
                "tool_calls": count, "trace": trace,
                "status": "tool_budget" if exhausted else "continue"}

    graph = StateGraph(RunState)
    graph.add_node("model", model)
    graph.add_node("tools", execute)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: "tools" if s["status"] == "execute" else END)
    graph.add_conditional_edges("tools", lambda s: "model" if s["status"] == "continue" else END)
    result = graph.compile().invoke({"messages": messages, "model_calls": 0, "tool_calls": 0,
        "tokens": 0, "usage_history": [], "seen": set(), "trace": [], "status": "running"},
        {"recursion_limit": max(10, budget.model_calls * 2 + 4)})
    result["trace"].append({"event": "stopped", "reason": result["status"]})
    return result
