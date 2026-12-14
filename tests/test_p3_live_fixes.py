"""Offline behavioral regressions for the user-reported P3 partial run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

from scholaragent.academic import Academic, DOI, Query, SelectPapers, convert
from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.research import Ledger, Limits, Research, ResearchState, render_results
from scholaragent.research_cli import acceptance_record


def answer(text, finish_reason='stop'):
    return ModelResponse(message=Message(role='assistant', content=text),
                         usage=Usage(prompt_tokens=6, completion_tokens=4, total_tokens=10),
                         latency_ms=0, finish_reason=finish_reason)


def calls(*items, finish_reason='tool_calls'):
    response = answer('', finish_reason)
    response.message.tool_calls = [ToolCall(id=identifier, name=name, arguments=arguments)
                                   for identifier, name, arguments in items]
    return response


def plan(*kinds):
    return {'goal': 'Synthetic representative metadata', 'tasks': [
        {'kind': kind, 'objective': f'{kind} step {number}',
         'completion_criteria': 'Finish only this step within the requested scope'}
        for number, kind in enumerate(kinds, 1)]}


def work(suffix, title):
    return {'id': 'https://openalex.org/W' + suffix.upper(),
            'doi': 'https://doi.org/10.1234/' + suffix,
            'display_name': title, 'publication_year': 2020,
            'authorships': [{'author': {'display_name': 'Synthetic Author'}}]}


class P3LiveFixTests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('offline test'))
        network.start()
        self.addCleanup(network.stop)
        local_logs = Path(__file__).resolve().parents[1] / 'logs'
        local_logs.mkdir(exist_ok=True)
        directory = TemporaryDirectory(prefix='synthetic_planner_test_', dir=local_logs)
        self.addCleanup(directory.cleanup)
        self.diagnostic_dir = Path(directory.name)
        records = patch('scholaragent.research.PLANNER_FAILURE_DIR', self.diagnostic_dir)
        records.start()
        self.addCleanup(records.stop)

    def engine(self, replies, handler, limits=None):
        ledger = Ledger(limits or Limits(cost=1.0, model_calls=20, tool_calls=20))
        papers = []
        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        academic = Academic(ledger, papers, client, {})
        adapter = Mock()
        adapter.generate.side_effect = replies
        research = Research(adapter, academic.registry(), ledger, papers, academic=academic)
        return research, adapter, academic

    def test_cross_task_selected_context_and_success_not_found_reuse(self):
        requests = []

        def handle(request):
            requests.append(request)
            if request.url.host == 'api.openalex.org':
                return httpx.Response(200, json={'results': [
                    work('a', 'Selected A'), work('b', 'Selected B'), work('c', 'Unselected C')]})
            if request.url.path.endswith('/a'):
                return httpx.Response(200, json={'message': {'DOI': '10.1234/A', 'title': ['Selected A']}})
            return httpx.Response(404)

        replies = [answer(json.dumps(plan('search', 'verify', 'verify', 'summarize'))),
                   calls(('search', 'search_papers', {'query': 'synthetic originals'})),
                   calls(('select', 'select_papers', {'paper_ids': ['10.1234/a', '10.1234/b']})),
                   answer('Search text mentions Unselected C and must not leak into the next task.'),
                   calls(('a', 'lookup_doi', {'doi': 'https://doi.org/10.1234/A'}),
                         ('b', 'lookup_doi', {'doi': '10.1234/B'})),
                   answer('Selected A found; selected B explicitly not found.'),
                   calls(('again-a', 'lookup_doi', {'doi': 'DOI:10.1234/a'}),
                         ('again-b', 'lookup_doi', {'doi': 'https://doi.org/10.1234/b'})),
                   answer('Prior verification reused.'), answer('Selected metadata summary only.')]
        research, adapter, academic = self.engine(replies, handle)
        state = research.plan(ResearchState(request='Synthetic originals, each represented once'))
        research.execute(state, True)

        self.assertEqual(state.status, 'completed')
        self.assertEqual(len(requests), 3)  # One search and two distinct DOI HTTP requests.
        self.assertEqual(research.ledger.tools, 3)
        self.assertEqual(state.verification['10.1234/a']['status'], 'verified')
        self.assertEqual(state.verification['10.1234/b']['status'], 'not_found')
        verify_context = json.loads(adapter.generate.call_args_list[4].args[0][1].content)
        self.assertEqual([paper['doi'] for paper in verify_context['papers']], ['10.1234/a', '10.1234/b'])
        self.assertEqual(verify_context['previous_results'][0]['status'], 'answered')
        self.assertEqual(verify_context['previous_results'][0]['selected_paper_ids'], ['10.1234/a', '10.1234/b'])
        self.assertNotIn('Unselected C', json.dumps(verify_context))
        repeated_context = json.loads(adapter.generate.call_args_list[6].args[0][1].content)
        self.assertEqual(repeated_context['verification']['10.1234/a']['status'], 'verified')
        self.assertEqual(repeated_context['verification']['10.1234/b']['status'], 'not_found')
        self.assertIn('Selected A found', repeated_context['previous_results'][1]['result_excerpt'])
        self.assertTrue(all(event['cache_hit'] for event in state.plan.tasks[2].academic_trace))
        self.assertEqual(state.plan.tasks[1].academic_trace[0]['request_fingerprint'],
                         state.plan.tasks[2].academic_trace[0]['request_fingerprint'])
        self.assertEqual(state.plan.tasks[2].academic_trace[0]['normalized_doi'], '10.1234/a')
        summary_context = json.loads(adapter.generate.call_args_list[8].args[0][1].content)
        self.assertNotIn('Unselected C', json.dumps(summary_context))
        self.assertEqual(adapter.generate.call_args_list[8].args[1], [])
        self.assertEqual([tool['function']['name'] for tool in adapter.generate.call_args_list[4].args[1]],
                         ['lookup_doi'])

    def test_transient_errors_are_not_not_found_and_unselected_lookup_is_blocked(self):
        requests = []

        def handle(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={'message': {'DOI': '10.1234/a', 'title': ['Synthetic A']}})

        _, _, academic = self.engine([], handle)
        academic.papers.append(convert(work('a', 'Synthetic A'), 'openalex'))
        with self.assertRaisesRegex(ValueError, 'unselected_doi'):
            academic.lookup(DOI(doi='10.1234/a'))
        self.assertEqual(requests, [])
        academic.select(SelectPapers(paper_ids=['10.1234/a']))
        with self.assertRaisesRegex(RuntimeError, 'academic_request_failed'):
            academic.lookup(DOI(doi='10.1234/a'))
        self.assertEqual(academic.verification['10.1234/a']['status'], 'transient_error')
        self.assertNotIn('10.1234/a', academic.doi_cache)
        self.assertEqual(len(academic.transient_errors), 1)
        academic.lookup(DOI(doi='10.1234/A'))
        academic.lookup(DOI(doi='https://doi.org/10.1234/a'))
        self.assertEqual(len(requests), 2)
        self.assertTrue(academic.events[-1]['cache_hit'])
        self.assertEqual(academic.verification['10.1234/a']['status'], 'verified')

    def test_search_success_and_empty_results_are_reused(self):
        requests = []

        def handle(request):
            requests.append(request)
            rows = [] if request.url.params['search'] == 'empty' else [work('a', 'Synthetic A')]
            return httpx.Response(200, json={'results': rows})

        _, _, academic = self.engine([], handle)
        self.assertEqual(len(academic.search(Query(query='  synthetic   originals '))), 1)
        academic.search(Query(query='synthetic originals'))
        self.assertEqual(academic.search(Query(query='empty')), [])
        self.assertEqual(academic.search(Query(query='empty')), [])
        self.assertEqual(len(requests), 2)
        self.assertTrue(academic.events[1]['cache_hit'])
        self.assertEqual(academic.events[-1]['status'], 'not_found')
        self.assertTrue(academic.events[-1]['cache_hit'])

    def test_budget_stop_delivers_structured_partial_result_without_extra_model_call(self):
        def handle(request):
            if request.url.host == 'api.openalex.org':
                return httpx.Response(200, json={'results': [work('a', 'Selected A'), work('c', 'Candidate C')]})
            return httpx.Response(200, json={'message': {'DOI': '10.1234/a', 'title': ['Selected A']}})

        replies = [answer(json.dumps(plan('search', 'verify', 'summarize'))),
                   calls(('search', 'search_papers', {'query': 'synthetic'})),
                   calls(('select', 'select_papers', {'paper_ids': ['10.1234/a']})), answer('Selection recorded.'),
                   calls(('verify', 'lookup_doi', {'doi': '10.1234/a'}))]
        research, adapter, _ = self.engine(replies, handle, Limits(cost=1.0, tool_calls=3))
        state = research.plan(ResearchState(request='Synthetic representative metadata'))
        research.execute(state, True)

        self.assertEqual(state.outcome, 'partial')
        self.assertEqual(state.status, 'tool_budget')
        self.assertEqual(state.stop_reason, research.ledger.snapshot()['reason'])
        self.assertEqual(state.plan.tasks[1].stop_reason, 'tool_budget')
        self.assertEqual(state.plan.tasks[2].status, 'pending')
        self.assertEqual(adapter.generate.call_count, 5)
        report = render_results(state)
        for expected in ('Selected A', 'Candidate C', 'Synthetic Author', 'openalex', 'crossref',
                         'verified', 'summarize step 3', 'pending', 'tool_budget'):
            self.assertIn(expected, report)
        record = acceptance_record(state, research.ledger)
        self.assertEqual(record['stop_reason'], record['resources']['reason'])
        self.assertEqual(record['resources']['http_attempts'], 2)
        self.assertEqual(record['resources']['tool_attempts'], 3)

    def test_length_at_each_model_phase_never_means_completed(self):
        never_http = Mock(side_effect=AssertionError('No HTTP expected'))
        research, adapter, _ = self.engine([answer(json.dumps(plan('search')), 'length')], never_http)
        state = research.plan(ResearchState(request='Synthetic'))
        self.assertEqual(state.status, 'model_length')
        self.assertIsNone(state.plan)
        self.assertEqual(state.model_records[-1]['finish_reason'], 'length')
        diagnostic = state.events[-1]
        self.assertEqual(diagnostic['summary'], 'model_length')
        self.assertIsNone(diagnostic['exception_type'])
        saved = json.loads((self.diagnostic_dir / Path(diagnostic['record_path']).name).read_text('utf-8'))
        self.assertEqual(saved['body'], json.dumps(plan('search')))
        self.assertEqual(saved['response_metadata']['finish_reason'], 'length')

        truncated = calls(('truncated', 'search_papers', {'query': 'synthetic'}), finish_reason='length')
        research, adapter, _ = self.engine([answer(json.dumps(plan('search'))), truncated], never_http)
        state = research.plan(ResearchState(request='Synthetic'))
        research.execute(state, True)
        self.assertEqual(state.status, 'model_length')
        self.assertEqual(state.plan.tasks[0].status, 'stopped')
        self.assertEqual(state.plan.tasks[0].usage_history[-1]['total_tokens'], 10)
        self.assertEqual(research.ledger.tools, 0)
        self.assertEqual(state.stop_reason, research.ledger.snapshot()['reason'])

        handler = lambda request: httpx.Response(200, json={'results': [work('a', 'Synthetic A')]})
        replies = [answer(json.dumps(plan('search'))),
                   calls(('search', 'search_papers', {'query': 'synthetic'})),
                   calls(('select', 'select_papers', {'paper_ids': ['10.1234/a']})), answer('Selected A.'),
                   answer('Truncated final text', 'length')]
        research, adapter, _ = self.engine(replies, handler)
        state = research.plan(ResearchState(request='Synthetic'))
        research.execute(state, True)
        self.assertEqual(state.status, 'model_length')
        self.assertEqual(state.outcome, 'partial')
        self.assertEqual(state.result, 'Truncated final text')
        self.assertEqual(state.model_records[-1]['finish_reason'], 'length')
        self.assertEqual(state.stop_reason, research.ledger.snapshot()['reason'])

    def test_planner_rejects_invented_minimum_but_honors_explicit_scope(self):
        proposed = plan('search')
        proposed['tasks'][0]['completion_criteria'] = 'Find at least 3 papers'
        for request, expected in [('Find one original representative', 'plan_scope_error'),
                                  ('Find at least 3 papers', 'awaiting_confirmation')]:
            with self.subTest(request=request):
                research, _, _ = self.engine([answer(json.dumps(proposed))],
                                              Mock(side_effect=AssertionError('No HTTP expected')))
                state = research.plan(ResearchState(request=request))
                self.assertEqual(state.status, expected)
                if expected == 'plan_scope_error':
                    self.assertEqual(state.events[-1]['stage'], 'scope_check')
                    self.assertEqual(state.events[-1]['summary'], 'plan_scope_error')
                if state.plan:
                    self.assertEqual(state.plan.goal, request)
        for criterion in ('检索并选中10篇论文', 'Find 10 papers', 'Find three selected papers'):
            proposed['tasks'][0]['completion_criteria'] = criterion
            research, _, _ = self.engine([answer(json.dumps(proposed))], Mock())
            self.assertEqual(research.plan(ResearchState(request='各定位一篇原始论文')).status, 'plan_scope_error')
        proposed['tasks'][0]['completion_criteria'] = '选中1篇论文'
        research, _, _ = self.engine([answer(json.dumps(proposed))], Mock())
        self.assertEqual(research.plan(ResearchState(request='定位一篇原始论文')).status, 'awaiting_confirmation')
