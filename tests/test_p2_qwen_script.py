"""Offline protocol check for the opt-in real API script."""
import unittest
from unittest.mock import Mock, patch

from examples.p2_qwen_e2e import (CappedAdapter, MAX_ATTEMPTS, TASK,
                                  check_scenario, registry_for)
from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.react import Budget, run


class ScriptTests(unittest.TestCase):
    def test_scenarios_and_cap_offline(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network forbidden")):
            for found in (True, False):
                usage = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
                replies = [ModelResponse(message=Message(role="assistant", tool_calls=[
                    ToolCall(id="doi", name="lookup_doi", arguments={"query": "DOI-DEMO-001"})]),
                    usage=usage, latency_ms=0)]
                if not found:
                    replies.append(ModelResponse(message=Message(role="assistant", tool_calls=[
                        ToolCall(id="title", name="search_title", arguments={"title": "Synthetic Study Alpha (test fixture)"})]),
                        usage=usage, latency_ms=0))
                replies.append(ModelResponse(message=Message(role="assistant", content="合成数据"),
                                             usage=usage, latency_ms=0))
                inner = Mock()
                inner.generate.side_effect = replies
                adapter = CappedAdapter(inner)
                state = run(adapter, registry_for(found), [Message(role="user", content=TASK)],
                            Budget(model_calls=3, tool_calls=3, tokens=8000))
                passed, reason, names = check_scenario(state, found)
                self.assertTrue(passed, reason)
                self.assertEqual(adapter.attempts, 2 if found else 3)
                self.assertEqual(state["tokens"], adapter.attempts * 7)
            capped = CappedAdapter(Mock())
            for _ in range(MAX_ATTEMPTS):
                capped.generate([])
            with self.assertRaises(RuntimeError):
                capped.generate([])
            self.assertEqual(capped.inner.generate.call_count, MAX_ATTEMPTS)

    def test_rejects_incorrect_final(self):
        inner = Mock()
        usage = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        inner.generate.side_effect = [
            ModelResponse(message=Message(role="assistant", tool_calls=[ToolCall(
                id="doi", name="lookup_doi", arguments={"query": "DOI-DEMO-001"})]), usage=usage, latency_ms=0),
            ModelResponse(message=Message(role="assistant", content="Real paper found"), usage=usage, latency_ms=0),
        ]
        state = run(inner, registry_for(True), [Message(role="user", content=TASK)])
        self.assertEqual(check_scenario(state, True)[1], "final_answer")
