"""Executable skills with explicit synthetic input and no network/model API."""
import json
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.react import Budget, run
from scholaragent.research import Ledger, Limits
from scholaragent.skills import SkillManager
from scholaragent.tools import dispatch


def excerpt(document_id='synthetic-a'):
    text = 'Synthetic passage describing a method, not a real literature result.'
    return {'chunk_id': document_id + '-chunk', 'document_id': document_id, 'page': 2,
            'start': 11, 'end': 11 + len(text), 'text': text, 'source_url': 'https://example.org/synthetic.pdf',
            'doi': None, 'file_sha256': document_id, 'access_level': 'full_text_excerpt',
            'metadata_binding': 'user_supplied_not_verified', 'locator_basis': 'physical_page_extracted_text_characters'}


class SkillTests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('offline skill test'))
        network.start()
        self.addCleanup(network.stop)

    def test_trigger_and_discovery_are_lazy_and_explicit_load_is_recorded(self):
        manager = SkillManager(Ledger(), [])
        with patch('pathlib.Path.read_text', side_effect=AssertionError('not loaded yet')):
            self.assertEqual(len(manager.discover()), 2)
            self.assertEqual(manager.trigger('比较两种方法并阅读论文'), ['literature-review', 'technical-comparison'])
            self.assertFalse(manager.loaded)
            self.assertEqual(manager.execute('literature-review')['status'], 'skill_not_loaded')
        loaded = manager.load('literature-review')
        self.assertIn('instructions', loaded)
        self.assertEqual(len(loaded['spec_fingerprint']), 64)
        with patch('pathlib.Path.read_text', side_effect=AssertionError('already loaded')):
            self.assertEqual(manager.load('literature-review'), loaded)
        self.assertTrue(manager.events[-1]['cached'])
        self.assertNotIn('比较', json.dumps(manager.events, ensure_ascii=False))

    def test_registry_rejects_unknown_skill_and_executes_selected_metadata_audit(self):
        papers = [{'paper_id': 'synthetic-a', 'selected': True, 'title': 'Synthetic selected paper',
                   'doi': '10.1234/synthetic', 'sources': [{'provider': 'synthetic', 'record_id': 'a'}],
                   'verification': {'status': 'unchecked'}},
                  {'paper_id': 'synthetic-b', 'selected': False, 'title': 'Never selected'}]
        manager = SkillManager(Ledger(), papers)
        registry = manager.registry()
        bad = ToolCall(id='bad', name='load_skill', arguments={'skill_id': '../untrusted'})
        observation, attempted = dispatch(bad, registry, set(), 2)
        self.assertFalse(attempted)
        self.assertEqual(json.loads(observation.content)['error'], 'invalid_arguments')
        self.assertFalse(manager.loaded)
        for identifier, name in [('load', 'load_skill'), ('execute', 'run_skill')]:
            result, attempted = dispatch(ToolCall(id=identifier, name=name,
                arguments={'skill_id': 'literature-review'}), registry, set(), 2)
            self.assertTrue(attempted)
            self.assertNotIn('error', json.loads(result.content))
        audit = manager.results['literature-review']
        self.assertEqual([row['paper_id'] for row in audit['papers']], ['synthetic-a'])
        self.assertEqual(audit['papers'][0]['metadata_gaps'], ['authors', 'doi_not_verified'])
        self.assertEqual(audit['papers'][0]['access_level'], 'metadata')
        self.assertEqual(manager.ledger.tools, 0)
        self.assertEqual(manager.ledger.models, 0)
        self.assertNotIn('Synthetic selected paper', json.dumps(manager.events))
        with self.assertRaises(ValidationError):
            manager.load('unknown')

    def test_comparison_executes_retrieval_for_each_dimension_and_preserves_locations(self):
        rag = Mock()
        rag.retrieve.side_effect = lambda query, top_k, document_ids: [excerpt(document_ids[0])]
        manager = SkillManager(Ledger(), [], rag, ['synthetic-a', 'synthetic-b'])
        manager.load('technical-comparison')
        result = manager.execute('technical-comparison', 'Synthetic method comparison')
        self.assertEqual(result['status'], 'evidence_ready')
        self.assertEqual(len(result['matrix']), 3)
        self.assertEqual(rag.retrieve.call_count, 6)
        for row in result['matrix']:
            for item in row['documents']:
                self.assertEqual(item['excerpts'], [excerpt(item['document_id'])])
                self.assertEqual(item['evidence_status'], 'retrieved_excerpt')
        calls = [event for event in manager.events if event['event'] == 'skill_tool_invocation']
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(event['result_count'] == 1 for event in calls))
        self.assertNotIn('Synthetic method comparison', json.dumps(manager.events))
        self.assertNotIn(excerpt()['text'], json.dumps(manager.events))
        self.assertEqual(manager.results['technical-comparison'], result)

    def test_no_document_scope_and_missing_passages_are_evidence_gaps(self):
        rag = Mock()
        manager = SkillManager(Ledger(), [], rag)
        manager.load('technical-comparison')
        self.assertEqual(manager.execute('technical-comparison', 'Synthetic')['status'], 'insufficient_evidence')
        rag.retrieve.assert_not_called()
        manager = SkillManager(Ledger(), [], rag, ['synthetic-a'])
        manager.load('technical-comparison')
        rag.retrieve.return_value = []
        result = manager.execute('technical-comparison', 'Synthetic')
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(all(row['documents'][0]['excerpts'] == [] for row in result['matrix']))

    def test_unscoped_or_invalid_provenance_cannot_become_skill_evidence(self):
        for value in [excerpt('outside-scope'), dict(excerpt(), page=0), dict(excerpt(), end=999)]:
            with self.subTest(value=value['document_id'], page=value['page']):
                rag = Mock()
                rag.retrieve.return_value = [value]
                manager = SkillManager(Ledger(), [], rag, ['synthetic-a'])
                manager.load('technical-comparison')
                with self.assertRaisesRegex(ValueError, 'invalid_retrieval_provenance'):
                    manager.execute('technical-comparison', 'Synthetic')
                self.assertNotIn('technical-comparison', manager.results)
                self.assertEqual(manager.events[-1]['status'], 'error')

    def test_shared_stop_prevents_work_and_stops_between_local_retrievals(self):
        ledger = Ledger(Limits(tokens=0))
        manager = SkillManager(ledger, [])
        with self.assertRaisesRegex(RuntimeError, 'token_budget'):
            manager.load('literature-review')
        self.assertFalse(manager.loaded)
        ledger = Ledger()
        rag = Mock()
        def stop(query, **kwargs):
            ledger.reason = 'time_budget'
            return [excerpt()]
        rag.retrieve.side_effect = stop
        manager = SkillManager(ledger, [], rag, ['synthetic-a'])
        manager.load('technical-comparison')
        with self.assertRaisesRegex(RuntimeError, 'time_budget'):
            manager.execute('technical-comparison', 'Synthetic')
        self.assertEqual(rag.retrieve.call_count, 1)
        self.assertEqual(manager.events[-1]['stop_reason'], 'time_budget')
        self.assertEqual(ledger.tools, 0)

    def test_existing_react_counts_outer_skill_actions_without_hidden_calls(self):
        manager = SkillManager(Ledger(), [])
        adapter = Mock()
        adapter.generate.return_value = ModelResponse(message=Message(role='assistant', tool_calls=[
            ToolCall(id='load', name='load_skill', arguments={'skill_id': 'literature-review'}),
            ToolCall(id='run', name='run_skill', arguments={'skill_id': 'literature-review'})]),
            usage=Usage(prompt_tokens=2, completion_tokens=2, total_tokens=4), latency_ms=0)
        state = run(adapter, manager.registry(), [Message(role='user', content='Synthetic review')],
                    Budget(model_calls=2, tool_calls=1))
        self.assertEqual(state['status'], 'tool_budget')
        self.assertEqual(state['tool_calls'], 1)
        self.assertEqual(adapter.generate.call_count, 1)
        self.assertIn('literature-review', manager.loaded)
        self.assertFalse(manager.results)


if __name__ == '__main__':
    unittest.main()
