"""Provider-neutral P1 chat and tool-call contracts."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolCall(StrictModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class Message(StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def check_protocol(self) -> "Message":
        if self.role == "tool":
            if not self.tool_call_id or self.content is None or self.tool_calls:
                raise ValueError("tool message needs call ID and content")
        elif self.tool_call_id is not None or (self.tool_calls and self.role != "assistant"):
            raise ValueError("tool call metadata belongs to assistant/tool messages")
        return self


class Usage(StrictModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ModelError(StrictModel):
    category: Literal["api", "protocol", "configuration"]
    exception_type: str
    # Never store exception text: SDK errors may include request data or credentials.


class ModelResponse(StrictModel):
    message: Message | None = None
    usage: Usage | None = None
    latency_ms: float = Field(ge=0)
    finish_reason: str | None = None
    model_name: str | None = None
    error: ModelError | None = None


class ModelAdapter(Protocol):
    def generate(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> ModelResponse: ...
