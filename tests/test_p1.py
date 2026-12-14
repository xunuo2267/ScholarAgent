"""Offline P1 contract tests; no credentials or network."""

import json
import socket
import unittest
from unittest.mock import patch as mock_patch
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from pydantic import BaseModel, ConfigDict

from scholaragent.graph import build_p1_graph
from scholaragent.model import Message, ModelError, ModelResponse, ToolCall, Usage
from scholaragent.qwen import QwenAdapter, QwenConfig
from examples.p1_qwen_e2e import CappedAdapter, MAX_ATTEMPTS


def api_result(content=None, calls=None, reason="stop"):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls), finish_reason=reason)],
              usage=NS(prompt_tokens=4, completion_tokens=2, total_tokens=6), model="qwen-flash")


def api_call(call_id, arguments, name="lookup"):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: int


SPEC = {"type": "function", "function": {"name": "lookup", "description": "Local lookup",
        "parameters": Args.model_json_schema()}}


class P1Tests(unittest.TestCase):
    def setUp(self):
        blocker = patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden"))
        blocker.start()
        self.addCleanup(blocker.stop)
        self.create = Mock()
        client = NS(chat=NS(completions=NS(create=self.create)))
        self.adapter = QwenAdapter(QwenConfig(api_key="test-only"), client=client)

    def test_plain_answer_and_usage(self):
        self.create.return_value = api_result("hello")
        response = self.adapter.generate([Message(role="user", content="hi")])
        self.assertEqual(response.message.content, "hello")
        self.assertEqual(response.usage.total_tokens, 6)
        self.assertEqual(response.finish_reason, "stop")
        self.assertGreaterEqual(response.latency_ms, 0)
        self.assertNotIn("tools", self.create.call_args.kwargs)
        self.assertEqual(self.create.call_args.kwargs["max_tokens"], 256)
        self.assertEqual(self.create.call_args.kwargs["extra_body"], {"enable_thinking": False})

    def test_config_from_environment(self):
        with mock_patch.dict("os.environ", {"DASHSCOPE_API_KEY": "local-secret", "QWEN_MODEL": "qwen-flash"}):
            config = QwenConfig.from_env()
        self.assertEqual(config.model, "qwen-flash")
        self.assertNotIn("local-secret", repr(config))
        with mock_patch.dict("os.environ", {"DASHSCOPE_API_KEY": "local-secret",
                                            "DASHSCOPE_BASE_URL": "https://example.test/compatible-mode/v1",
                                            "DASHSCOPE_MODEL": "qwen-test",
                                            "QWEN_MODEL": "lower-priority"}):
            config = QwenConfig.from_env()
        self.assertEqual(config.base_url, "https://example.test/compatible-mode/v1")
        self.assertEqual(config.model, "qwen-test")
        self.assertEqual(config.max_output_tokens, 256)
        with mock_patch.dict("os.environ", {"DASHSCOPE_API_KEY": ""}):
            with self.assertRaises(ValueError):
                QwenConfig.from_env()

    def test_parse_multiple_calls_and_tool_return_wire_format(self):
        self.create.return_value = api_result(calls=[api_call("a", '{"key":1}'), api_call("b", '{"key":2}')], reason="tool_calls")
        response = self.adapter.generate([Message(role="user", content="lookup")], [SPEC])
        self.assertEqual([c.id for c in response.message.tool_calls], ["a", "b"])
        self.assertEqual(response.message.tool_calls[0].arguments, {"key": 1})
        self.create.return_value = api_result("done")
        self.adapter.generate([Message(role="user", content="lookup"), response.message,
                               Message(role="tool", tool_call_id="a", content='{"result":1}'),
                               Message(role="tool", tool_call_id="b", content='{"result":2}')])
        wire = self.create.call_args.kwargs["messages"]
        self.assertEqual([m["tool_call_id"] for m in wire if m["role"] == "tool"], ["a", "b"])
        self.assertEqual([c["id"] for c in wire[1]["tool_calls"]], ["a", "b"])

    def test_bad_json_and_non_object_arguments(self):
        for raw in ("{bad", "[]"):
            with self.subTest(raw=raw):
                self.create.return_value = api_result(calls=[api_call("a", raw)])
                self.assertEqual(self.adapter.generate([]).error.category, "protocol")

    def test_length_preserves_usage_without_executable_tool_fragments(self):
        for calls in (None, [api_call("a", '{"key":')],
                      [api_call("a", '{"key":1}')]):
            with self.subTest(calls=calls):
                self.create.return_value = api_result("incomplete answer", calls=calls, reason="length")
                response = self.adapter.generate([])
                self.assertIsNone(response.error)
                self.assertEqual(response.finish_reason, "length")
                self.assertEqual(response.usage.total_tokens, 6)
                self.assertEqual(response.model_name, "qwen-flash")
                self.assertEqual(response.message.content, "incomplete answer")
                self.assertEqual(response.message.tool_calls, [])

    def test_api_error_redacted(self):
        self.create.side_effect = RuntimeError("secret-token in provider response")
        response = self.adapter.generate([])
        self.assertEqual(response.error.category, "api")
        self.assertNotIn("secret-token", response.model_dump_json())

    def test_graph_tool_batch_and_final_state(self):
        mock = Mock(side_effect=[ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="a", name="lookup", arguments={"key": 1}),
            ToolCall(id="b", name="lookup", arguments={"key": 2})]), latency_ms=1,
            usage=Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)),
            ModelResponse(message=Message(role="assistant", content="done"), latency_ms=1,
                          usage=Usage(prompt_tokens=8, completion_tokens=3, total_tokens=11))])
        graph = build_p1_graph(NS(generate=mock), "lookup", Args, lambda a: a.key * 10, SPEC)
        state = graph.invoke({"messages": [Message(role="user", content="go")]})
        self.assertEqual(state["status"], "answered")
        self.assertEqual([m.tool_call_id for m in state["tool_results"]], ["a", "b"])
        self.assertEqual(json.loads(state["tool_results"][0].content), {"result": 10})
        self.assertEqual(len(mock.call_args_list), 2)
        self.assertEqual(len(state["messages"]), 5)
        self.assertEqual(len(state["usage_history"]), 2)
        self.assertEqual(state["usage_total"].total_tokens, 17)
        self.assertEqual(state["usage_total"].prompt_tokens, 12)

    def test_graph_invalid_args_and_end_conditions(self):
        first = ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="bad", name="lookup", arguments={"key": "1"})]), latency_ms=1)
        final = ModelResponse(message=Message(role="assistant", content="limited"), latency_ms=1)
        handler = Mock()
        graph = build_p1_graph(NS(generate=Mock(side_effect=[first, final])), "lookup", Args, handler, SPEC)
        state = graph.invoke({"messages": [Message(role="user", content="go")]})
        self.assertEqual(json.loads(state["tool_results"][0].content), {"error": "invalid_arguments"})
        handler.assert_not_called()
        self.assertEqual(state["status"], "answered")
        for response, expected in [(final, "answered"),
                                   (ModelResponse(latency_ms=1, error=ModelError(category="api", exception_type="Timeout")), "model_error")]:
            with self.subTest(expected=expected):
                graph = build_p1_graph(NS(generate=Mock(return_value=response)), "lookup", Args, handler, SPEC)
                self.assertEqual(graph.invoke({"messages": [Message(role="user", content="go")]})["status"], expected)

    def test_graph_rejects_unknown_and_duplicate_ids(self):
        first = ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="same", name="other", arguments={}),
            ToolCall(id="same", name="lookup", arguments={"key": 1})]), latency_ms=1)
        final = ModelResponse(message=Message(role="assistant", content="done"), latency_ms=1)
        handler = Mock()
        graph = build_p1_graph(NS(generate=Mock(side_effect=[first, final])), "lookup", Args, handler, SPEC)
        state = graph.invoke({"messages": [Message(role="user", content="go")]})
        self.assertEqual([json.loads(x.content)["error"] for x in state["tool_results"]],
                         ["unknown_tool", "duplicate_tool_call_id"])
        handler.assert_not_called()

    def test_graph_stops_after_one_batch(self):
        call = ModelResponse(message=Message(role="assistant", tool_calls=[ToolCall(id="a", name="lookup", arguments={"key": 1})]), latency_ms=1)
        graph = build_p1_graph(NS(generate=Mock(return_value=call)), "lookup", Args, lambda a: a.key, SPEC)
        self.assertEqual(graph.invoke({"messages": [Message(role="user", content="go")]})["status"], "tool_limit_reached")

    def test_real_script_attempt_cap_without_network(self):
        inner = NS(generate=Mock(return_value=ModelResponse(message=Message(role="assistant", content="ok"), latency_ms=0)))
        capped = CappedAdapter(inner)
        for _ in range(MAX_ATTEMPTS):
            capped.generate([])
        with self.assertRaises(RuntimeError):
            capped.generate([])
        self.assertEqual(inner.generate.call_count, MAX_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
