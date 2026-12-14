"""One tool batch and one final model response; P1 teaching-sized graph."""

from __future__ import annotations

import json
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from scholaragent.model import Message, ModelAdapter, ModelResponse, Usage


class P1State(TypedDict, total=False):
    messages: list[Message]
    response: ModelResponse
    tool_results: list[Message]
    status: str
    usage_history: list[Usage]
    usage_total: Usage


def _usage_update(state: P1State, response: ModelResponse) -> P1State:
    """Keep each reported usage and derive an exact observed-token sum."""
    history = [*state.get("usage_history", [])]
    if response.usage is not None:
        history.append(response.usage)
    return {
        "usage_history": history,
        "usage_total": Usage(
            prompt_tokens=sum(item.prompt_tokens for item in history),
            completion_tokens=sum(item.completion_tokens for item in history),
            total_tokens=sum(item.total_tokens for item in history),
        ),
    }


def build_p1_graph(adapter: ModelAdapter, tool_name: str, schema: type[BaseModel],
                   handler: Callable[[BaseModel], Any], tool_spec: dict[str, Any]):
    """Compile a bounded graph. The single named handler is local and injected."""

    def ask(state: P1State) -> P1State:
        response = adapter.generate(state["messages"], [tool_spec])
        if response.error:
            return {"response": response, "status": "model_error", **_usage_update(state, response)}
        return {"response": response, "messages": [*state["messages"], response.message],
                "status": "answered", **_usage_update(state, response)}

    def route(state: P1State) -> str:
        response = state["response"]
        return "execute" if response.message and response.message.tool_calls else "end"

    def execute(state: P1State) -> P1State:
        calls = state["response"].message.tool_calls
        ids: set[str] = set()
        results: list[Message] = []
        for call in calls:
            if call.id in ids:
                content = {"error": "duplicate_tool_call_id"}
            elif call.name != tool_name:
                content = {"error": "unknown_tool"}
            else:
                try:
                    value = handler(schema.model_validate(call.arguments))
                    content = {"result": value}
                except ValidationError:
                    content = {"error": "invalid_arguments"}
                except Exception:
                    content = {"error": "tool_execution_failed"}
            ids.add(call.id)
            results.append(Message(role="tool", tool_call_id=call.id,
                                   content=json.dumps(content, ensure_ascii=False)))
        return {"tool_results": results, "messages": [*state["messages"], *results], "status": "tools_returned"}

    def finish(state: P1State) -> P1State:
        response = adapter.generate(state["messages"], [tool_spec])
        if response.error:
            return {"response": response, "status": "model_error", **_usage_update(state, response)}
        if response.message.tool_calls:
            return {"response": response, "status": "tool_limit_reached", **_usage_update(state, response)}
        return {"response": response, "messages": [*state["messages"], response.message],
                "status": "answered", **_usage_update(state, response)}

    graph = StateGraph(P1State)
    graph.add_node("ask", ask)
    graph.add_node("execute", execute)
    graph.add_node("finish", finish)
    graph.add_edge(START, "ask")
    graph.add_conditional_edges("ask", route, {"execute": "execute", "end": END})
    graph.add_edge("execute", "finish")
    graph.add_edge("finish", END)
    return graph.compile()
