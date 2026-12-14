"""Run: .venv/Scripts/python.exe examples/p1_mock.py (offline)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, ConfigDict

from scholaragent.graph import build_p1_graph
from scholaragent.model import Message, ModelResponse, ToolCall


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: int


class MockModel:
    def generate(self, messages, tools=None):
        if messages[-1].role == "tool":
            return ModelResponse(message=Message(role="assistant", content=f"Found: {messages[-1].content}"), latency_ms=0)
        return ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="demo-1", name="lookup", arguments={"key": 7})]), latency_ms=0)


if __name__ == "__main__":
    spec = {"type": "function", "function": {"name": "lookup", "description": "Mock lookup",
            "parameters": LookupArgs.model_json_schema()}}
    graph = build_p1_graph(MockModel(), "lookup", LookupArgs, lambda args: args.key * 2, spec)
    state = graph.invoke({"messages": [Message(role="user", content="Look up seven")]})
    print(state["status"], state["messages"][-1].content)
