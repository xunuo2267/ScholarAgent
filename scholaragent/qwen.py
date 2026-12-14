"""Qwen OpenAI-compatible Chat Completions adapter. No request on construction."""

from __future__ import annotations

import json
import os
from time import perf_counter
from typing import Any

from openai import OpenAI
from pydantic import Field, SecretStr, ValidationError

from scholaragent.model import Message, ModelError, ModelResponse, StrictModel, ToolCall, Usage


class QwenConfig(StrictModel):
    api_key: SecretStr
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen-flash"
    timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    max_output_tokens: int = Field(default=256, ge=1, le=4096)

    @classmethod
    def from_env(cls) -> "QwenConfig":
        key = os.getenv("DASHSCOPE_API_KEY")
        if not key:
            raise ValueError("DASHSCOPE_API_KEY is missing")
        return cls(
            api_key=SecretStr(key),
            base_url=os.getenv("DASHSCOPE_BASE_URL") or os.getenv("QWEN_BASE_URL")
            or cls.model_fields["base_url"].default,
            model=os.getenv("DASHSCOPE_MODEL") or os.getenv("QWEN_MODEL")
            or cls.model_fields["model"].default,
        )


class QwenAdapter:
    def __init__(self, config: QwenConfig, client: Any | None = None):
        self.config = config
        self.client = client if client is not None else OpenAI(
            api_key=config.api_key.get_secret_value(),
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    def generate(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> ModelResponse:
        started = perf_counter()
        try:
            wire_messages: list[dict[str, Any]] = []
            for message in messages:
                wire: dict[str, Any] = {"role": message.role, "content": message.content}
                if message.tool_call_id:
                    wire["tool_call_id"] = message.tool_call_id
                if message.tool_calls:
                    wire["tool_calls"] = [
                        {"id": call.id, "type": "function", "function": {
                            "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)
                        }} for call in message.tool_calls
                    ]
                wire_messages.append(wire)
            kwargs: dict[str, Any] = {
                "timeout": self.config.timeout_seconds,
                "model": self.config.model,
                "messages": wire_messages,
                "max_tokens": self.config.max_output_tokens,
                "extra_body": {"enable_thinking": False},
            }
            if tools:
                kwargs["tools"] = tools
            result = self.client.chat.completions.create(**kwargs)
            if not result.choices:
                raise ValueError("empty choices")
            choice = result.choices[0]
            usage = None if result.usage is None else Usage(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
            )
            # A length stop can leave syntactically incomplete tool JSON. Preserve
            # accounting and the stop signal without exposing executable fragments.
            calls = [] if choice.finish_reason == "length" else [
                ToolCall(id=c.id, name=c.function.name,
                         arguments=json.loads(c.function.arguments))
                for c in (choice.message.tool_calls or [])]
            if any(not isinstance(c.arguments, dict) for c in calls):
                raise ValueError("tool arguments must be an object")
            return ModelResponse(
                message=Message(role="assistant", content=choice.message.content, tool_calls=calls),
                usage=usage, latency_ms=(perf_counter() - started) * 1000,
                finish_reason=choice.finish_reason, model_name=result.model,
            )
        except (ValueError, TypeError, AttributeError, ValidationError) as exc:
            return ModelResponse(latency_ms=(perf_counter() - started) * 1000,
                                 error=ModelError(category="protocol", exception_type=type(exc).__name__))
        except Exception as exc:
            return ModelResponse(latency_ms=(perf_counter() - started) * 1000,
                                 error=ModelError(category="api", exception_type=type(exc).__name__))
