import json
import unittest
from unittest.mock import Mock, patch
from scholaragent.demo import DemoModel, demo_registry, Query
from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.react import Budget, run
from scholaragent.tools import ToolRegistry, ToolSpec, dispatch

class P2Tests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('network forbidden'))
        network.start()
        self.addCleanup(network.stop)
        self.messages = [Message(role='user', content='synthetic')]

    def test_feedback(self):
        for found, expected in [(False, 3), (True, 2)]:
            state = run(DemoModel(), demo_registry(found), self.messages)
            self.assertEqual(state['status'], 'answered')
            self.assertEqual(state['model_calls'], expected)
            self.assertEqual(state['tool_calls'], expected - 1)
            self.assertEqual(state['tokens'], expected * 10)

    def test_budget(self):
        for budget, reason, models, tools in [(Budget(model_calls=0), 'model_budget', 0, 0), (Budget(model_calls=1), 'model_budget', 1, 1), (Budget(tool_calls=0), 'tool_budget', 1, 0), (Budget(tool_calls=1), 'tool_budget', 1, 1), (Budget(tokens=1), 'token_budget', 1, 0), (Budget(tokens=0), 'token_budget', 0, 0)]:
            with self.subTest(budget=budget):
                state = run(DemoModel(), demo_registry(), self.messages, budget)
                self.assertEqual((state['status'], state['model_calls'], state['tool_calls']), (reason, models, tools))
                self.assertTrue(state['messages'])

    def test_dispatch(self):
        handler = Mock(return_value=42)
        registry = ToolRegistry()
        registry.register(ToolSpec('test', 'test', Query, handler))
        self.assertEqual(registry.schemas()[0]['function']['parameters'], Query.model_json_schema())
        with self.assertRaises(ValueError):
            registry.register(ToolSpec('test', 'duplicate', Query, handler))
        for name, args, seen, allowed, error in [('other', {}, set(), None, 'unknown_tool'), ('test', {'query': 3}, set(), None, 'invalid_arguments'), ('test', {'query': 'x', 'extra': 1}, set(), None, 'invalid_arguments'), ('test', {'query': 'x'}, {'a'}, None, 'duplicate_tool_call_id'), ('test', {'query': 'x'}, set(), set(), 'permission_denied')]:
            msg, attempted = dispatch(ToolCall(id='a', name=name, arguments=args), registry, seen, 2, allowed)
            self.assertFalse(attempted)
            self.assertEqual(json.loads(msg.content)['error'], error)
        handler.assert_not_called()
        handler.side_effect = RuntimeError('secret')
        msg, attempted = dispatch(ToolCall(id='a', name='test', arguments={'query': 'x'}), registry, set(), 2)
        self.assertTrue(attempted)
        self.assertNotIn('secret', msg.content)

    def test_multi_and_duplicates(self):
        usage = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        calls = [ToolCall(id=str(i), name='lookup_doi', arguments={'query': 'x'}) for i in range(3)]
        first = ModelResponse(message=Message(role='assistant', tool_calls=calls), usage=usage, latency_ms=0)
        final = ModelResponse(message=Message(role='assistant', content='done'), usage=usage, latency_ms=0)
        adapter = Mock()
        adapter.generate.side_effect = [first, final]
        state = run(adapter, demo_registry(), self.messages)
        self.assertEqual(state['tool_calls'], 3)
        self.assertEqual(state['status'], 'answered')
        adapter.generate.side_effect = [first]
        state = run(adapter, demo_registry(), self.messages, Budget(tool_calls=1))
        self.assertEqual(state['tool_calls'], 1)
        self.assertEqual(len([m for m in state['messages'] if m.role == 'tool']), 3)
        adapter.generate.side_effect = [first, first]
        self.assertEqual(run(adapter, demo_registry(), self.messages)['status'], 'duplicate_tool_call_id')

    def test_answer_error_missing_usage(self):
        for response, expected in [(ModelResponse(message=Message(role='assistant', content='ok'), usage=Usage(prompt_tokens=0, completion_tokens=1, total_tokens=1), latency_ms=0), 'answered'), (ModelResponse(message=Message(role='assistant', content='ok'), latency_ms=0), 'usage_unavailable'), (ModelResponse(latency_ms=0), 'model_error')]:
            adapter = Mock()
            adapter.generate.return_value = response
            self.assertEqual(run(adapter, demo_registry(), self.messages)['status'], expected)

    def test_invalid_feedback_and_same_batch_duplicate(self):
        usage = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        bad = ToolCall(id='bad', name='lookup_doi', arguments={'query': 1})
        first = ModelResponse(message=Message(role='assistant', tool_calls=[bad]), usage=usage, latency_ms=0)
        final = ModelResponse(message=Message(role='assistant', content='handled'), usage=usage, latency_ms=0)
        adapter = Mock()
        adapter.generate.side_effect = [first, final]
        state = run(adapter, demo_registry(), self.messages)
        self.assertEqual(state['status'], 'answered')
        self.assertEqual(state['tool_calls'], 0)
        sent = adapter.generate.call_args_list[1].args[0]
        self.assertEqual(json.loads(sent[-1].content)['error'], 'invalid_arguments')
        first.message.tool_calls.append(bad)
        adapter.generate.side_effect = [first]
        state = run(adapter, demo_registry(), self.messages)
        self.assertEqual(state['status'], 'duplicate_tool_call_id')
        self.assertEqual(state['tool_calls'], 0)
