"""Local regressions for empty verification and model-answer semantics."""
import json
import unittest
from unittest.mock import Mock, patch

import httpx

from scholaragent.academic import Academic
from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.react import Budget, run
from scholaragent.research import Ledger, Research, ResearchState, render_results
from scholaragent.research_cli import acceptance_record
from scholaragent.tools import ToolRejected, ToolRegistry, ToolSpec, dispatch
from scholaragent.academic import DOI


def answer(text):
    return ModelResponse(message=Message(role='assistant', content=text),
                         usage=Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
                         latency_ms=0, finish_reason='stop')


def plan(*kinds):
    return {'goal': 'Synthetic metadata', 'tasks': [
        {'kind': kind, 'objective': kind + ' task', 'completion_criteria': 'stay within selected data'}
        for kind in kinds]}


class P3VerifyBoundaryTests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('network forbidden'))
        network.start()
        self.addCleanup(network.stop)

    def test_empty_selection_skips_verify_and_summary_without_paid_answers(self):
        no_http = Mock(side_effect=AssertionError('no HTTP expected'))
        client = httpx.Client(transport=httpx.MockTransport(no_http))
        self.addCleanup(client.close)
        ledger, papers = Ledger(), []
        academic = Academic(ledger, papers, client, {})
        adapter = Mock()
        adapter.generate.side_effect = [answer(json.dumps(plan('search', 'verify', 'summarize'))),
                                        answer('Model has answered without retrieving a paper.')]
        engine = Research(adapter, academic.registry(), ledger, papers, academic=academic)
        state = engine.plan(ResearchState(request='Synthetic metadata'))
        engine.execute(state, True)

        self.assertEqual(adapter.generate.call_count, 2)
        no_http.assert_not_called()
        self.assertEqual((ledger.actions, ledger.tools), (0, 0))
        self.assertEqual((state.outcome, state.status), ('partial', 'insufficient_evidence'))
        self.assertEqual([task.status for task in state.plan.tasks], ['answered', 'stopped', 'stopped'])
        self.assertEqual([task.stop_reason for task in state.plan.tasks[1:]],
                         ['no_verification_targets', 'no_summary_targets'])
        self.assertTrue(all(not task.model_records and not task.tool_trace for task in state.plan.tasks[1:]))
        self.assertEqual(state.events[1]['stop_reason'], 'no_verification_targets')
        self.assertEqual(state.stop_reason, ledger.snapshot()['reason'])
        record = acceptance_record(state, ledger)
        self.assertTrue(record['tasks'][0]['model_answer_received'])
        self.assertFalse(record['tasks'][1]['model_answer_received'])
        self.assertEqual(record['answered_means'], 'model_answer_received_only')
        self.assertEqual(record['research_goal_assessment'], 'not_independently_assessed')
        report = render_results(state)
        self.assertIn('answered 仅表示模型已回答，不表示研究目标已完成', report)
        self.assertIn('无选中且具有 DOI 的文献，未执行核对', report)
        self.assertNotIn('无待执行子任务', report)

    def test_no_target_verify_does_not_block_a_later_search_task(self):
        adapter = Mock()
        adapter.generate.side_effect = [answer(json.dumps(plan('verify', 'search'))),
                                        answer('Later search model response.')]
        ledger = Ledger()
        engine = Research(adapter, ToolRegistry(), ledger, [])
        state = engine.plan(ResearchState(request='Synthetic metadata'))
        engine.execute(state, True)
        self.assertEqual(adapter.generate.call_count, 2)
        self.assertEqual(state.plan.tasks[0].stop_reason, 'no_verification_targets')
        self.assertEqual(state.plan.tasks[1].status, 'answered')
        self.assertEqual(state.status, 'insufficient_evidence')

    def test_unselected_refusal_reaches_next_model_without_crossref_http(self):
        no_http = Mock(side_effect=AssertionError('no HTTP expected'))
        client = httpx.Client(transport=httpx.MockTransport(no_http))
        self.addCleanup(client.close)
        ledger = Ledger()
        academic = Academic(ledger, [], client, {})
        first = answer('')
        first.message.tool_calls = [ToolCall(id='refused', name='lookup_doi',
                                            arguments={'doi': '10.1234/synthetic'})]
        adapter = Mock()
        adapter.generate.side_effect = [first, answer('No selected DOI exists.')]
        output = run(adapter, academic.registry(), [Message(role='user', content='Synthetic verification')],
                     Budget(model_calls=2, tool_calls=2))
        no_http.assert_not_called()
        self.assertEqual(ledger.tools, 0)
        observation = adapter.generate.call_args_list[1].args[0][-1]
        self.assertEqual(observation.role, 'tool')
        self.assertEqual(json.loads(observation.content), {'error': 'unselected_doi'})
        self.assertEqual(academic.events[-1]['error'], 'unselected_doi')
        self.assertEqual(academic.doi_cache, {})
        self.assertEqual(output['status'], 'answered')

        # Only the typed, allowlisted domain error can expose a specific code.
        registry = ToolRegistry()
        registry.register(ToolSpec('fail', 'test', DOI, Mock(side_effect=ValueError('private detail'))))
        message, attempted = dispatch(ToolCall(id='private', name='fail', arguments={'doi': '10.1234/x'}),
                                      registry, set(), 1)
        self.assertTrue(attempted)
        self.assertEqual(json.loads(message.content), {'error': 'tool_execution_failed'})
        with self.assertRaisesRegex(ValueError, '^unsupported_tool_rejection$'):
            ToolRejected('private detail')
