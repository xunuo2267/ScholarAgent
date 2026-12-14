"""Explicit local tool allowlist, strict validation and dispatch."""
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError
from scholaragent.model import Message, ToolCall


class ToolRejected(ValueError):
    """Allowlisted domain refusal safe to return as a model observation."""
    CODES = frozenset({'unselected_doi', 'unselected_document', 'required_skills_not_executed',
                       'required_skill_evidence_missing', 'citation_not_retrieved',
                       'citation_outside_selected_documents', 'quote_not_found_in_cited_chunk',
                       'selected_documents_not_cited'})

    def __init__(self, code: str):
        if code not in self.CODES:
            raise ValueError('unsupported_tool_rejection')
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: type[BaseModel]
    handler: Callable[[BaseModel], Any]

    def schema(self):
        return {"type": "function", "function": {"name": self.name,
                "description": self.description, "parameters": self.parameters.model_json_schema()}}


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name) or tool.name in self._tools:
            raise ValueError("invalid or duplicate tool name")
        self._tools[tool.name] = tool

    def get(self, name: str):
        return self._tools.get(name)

    def schemas(self):
        return [tool.schema() for tool in self._tools.values()]


def tool_message(call: ToolCall, payload: dict) -> Message:
    return Message(role="tool", tool_call_id=call.id,
                   content=json.dumps(payload, ensure_ascii=False, allow_nan=False))


def dispatch(call: ToolCall, registry: ToolRegistry, seen: set[str],
             remaining: int, allowed: set[str] | None = None) -> tuple[Message, bool]:
    """Return observation and whether handler execution was attempted."""
    error = None
    if call.id in seen:
        error = "duplicate_tool_call_id"
    seen.add(call.id)
    tool = registry.get(call.name)
    if error is None and tool is None:
        error = "unknown_tool"
    if error is None and allowed is not None and call.name not in allowed:
        error = "permission_denied"
    args = None
    if error is None:
        try:
            args = tool.parameters.model_validate(call.arguments, strict=True, extra="forbid")
        except ValidationError:
            error = "invalid_arguments"
    if error is None and remaining <= 0:
        error = "tool_budget"
    if error:
        return tool_message(call, {"error": error}), False
    try:
        return tool_message(call, {"result": tool.handler(args)}), True
    except ToolRejected as exc:
        code = exc.code if exc.code in ToolRejected.CODES else "tool_execution_failed"
        return tool_message(call, {"error": code}), True
    except Exception:
        return tool_message(call, {"error": "tool_execution_failed"}), True
