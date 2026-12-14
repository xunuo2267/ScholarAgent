"""Actual MCP stdio subprocesses with synthetic HTTP fixtures, never live APIs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import unittest
from unittest.mock import patch
import httpx

from scholaragent.academic_mcp import MCPAcademic, PublicCaptureAcademic, fixture_client, FixtureMismatch
from scholaragent.academic import Academic, Query, DOI, SelectPapers
from scholaragent.model import ToolCall
from scholaragent.research import Ledger, Limits
from scholaragent.tools import dispatch, ToolRejected


class AcademicMCPTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'logs'
        root.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(prefix='synthetic_mcp_', dir=root)
        self.addCleanup(self.temp.cleanup)
        self.fixture = Path(self.temp.name) / 'fixture.json'
        self.fixture.write_text(json.dumps({'responses': [
            {'provider': 'openalex', 'json': {'results': [
                {'id': 'https://openalex.org/W-SYNTHETIC', 'doi': 'https://doi.org/10.1234/synthetic',
                 'display_name': 'Synthetic research metadata', 'publication_year': 2020}]}},
            {'provider': 'crossref', 'doi': '10.1234/synthetic', 'json': {'message': {
                'DOI': '10.1234/synthetic', 'title': ['Synthetic research metadata']}}},
        ]}), encoding='utf-8')

    def test_stdio_discovery_dispatch_shared_state_cache_and_cleanup(self):
        ledger = Ledger(Limits(model_calls=3, tool_calls=2, cost=.10, seconds=60.0))
        ledger.charge('model')  # Parent planning already consumed a shared reservation.
        papers = []
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'synthetic-never-forward'}):
            with MCPAcademic(ledger, papers, fixture=self.fixture) as api:
                self.assertNotIn('DASHSCOPE_API_KEY', api._parameters.env)
                self.assertEqual({t['name'] for t in api.discovered_tools},
                                 {'search_papers', 'select_papers', 'lookup_doi'})
                registry = api.registry()
                result, attempted = dispatch(ToolCall(id='a', name='search_papers',
                    arguments={'query': 'synthetic', 'limit': 5}), registry, set(), 10)
                self.assertTrue(attempted)
                self.assertEqual(len(json.loads(result.content)['result']), 1)
                self.assertEqual(ledger.tools, 1)
                self.assertEqual(len(papers), 1)
                api.call('select_papers', {'paper_ids': ['10.1234/synthetic']})
                api.call('lookup_doi', {'doi': '10.1234/synthetic'})
                self.assertEqual(ledger.tools, 2)
                self.assertAlmostEqual(ledger.reserved, .03)
                self.assertTrue(papers[0]['selected'])
                self.assertEqual(api.verification['10.1234/synthetic']['status'], 'verified')
                self.assertEqual(len(papers[0]['sources']), 2)
                # Zero remaining HTTP budget still permits acknowledged cache and selection.
                api.call('search_papers', {'query': 'synthetic', 'limit': 5})
                api.call('lookup_doi', {'doi': '10.1234/synthetic'})
                api.call('select_papers', {'paper_ids': ['10.1234/synthetic']})
                self.assertEqual(ledger.tools, 2)
                self.assertEqual(sum(e.get('http_attempts', 0) for e in api.transport_events), 2)
                self.assertEqual(sum(e.get('cache_hit', False) for e in api.events), 2)
                self.assertEqual(ledger.models, 1)
            self.assertFalse(api._thread.is_alive())
            with self.assertRaisesRegex(RuntimeError, 'mcp_closed'):
                api.call('search_papers', {'query': 'synthetic'})

    def test_refusals_and_shared_cost_stop_make_no_additional_http(self):
        ledger = Ledger(Limits(tool_calls=5, cost=.01, seconds=60.0))
        with MCPAcademic(ledger, [], fixture=self.fixture) as api:
            with self.assertRaises(ToolRejected):
                api.call('lookup_doi', {'doi': '10.1234/unselected'})
            self.assertEqual(ledger.tools, 0)
            self.assertEqual(ledger.reserved, 0)
            api.call('search_papers', {'query': 'synthetic'})
            api.call('select_papers', {'paper_ids': ['10.1234/synthetic']})
            with self.assertRaisesRegex(RuntimeError, 'cost_budget'):
                api.call('lookup_doi', {'doi': '10.1234/synthetic'})
            self.assertEqual(ledger.reason, 'cost_budget')
            self.assertEqual(ledger.tools, 1)
            attempts = len(api.transport_events)
            with self.assertRaisesRegex(RuntimeError, 'cost_budget'):
                api.call('search_papers', {'query': 'new'})
            self.assertEqual(len(api.transport_events), attempts)

    def test_no_network_default_and_transport_failure_reservation(self):
        ledger = Ledger(Limits(seconds=60.0))
        with MCPAcademic(ledger, []) as api:
            with self.assertRaisesRegex(RuntimeError, 'network_not_authorized'):
                api.call('search_papers', {'query': 'synthetic'})
            self.assertEqual(ledger.tools, 0)
            self.assertEqual(ledger.reserved, 0)
            self.assertEqual(api.transport_events[-1]['mode'], 'network_disabled')
        fixture = json.loads(self.fixture.read_text('utf-8'))
        fixture['responses'][0]['delay_seconds'] = 1.0
        self.fixture.write_text(json.dumps(fixture), encoding='utf-8')
        ledger = Ledger(Limits(seconds=60.0))
        with MCPAcademic(ledger, [], fixture=self.fixture) as api:
            ledger.limits.seconds = .1
            ledger.started = ledger.clock()
            with self.assertRaisesRegex(RuntimeError, 'mcp_transport_error'):
                api.call('search_papers', {'query': 'synthetic'})
            self.assertEqual(ledger.reason, 'mcp_transport_error')
            self.assertEqual(ledger.tools, 1)
            self.assertAlmostEqual(ledger.reserved, .01)
            self.assertFalse(api._thread.is_alive())

    def test_close_cancels_an_inflight_subprocess_call_without_retry(self):
        fixture = json.loads(self.fixture.read_text('utf-8'))
        fixture['responses'][0]['delay_seconds'] = 2.0
        self.fixture.write_text(json.dumps(fixture), encoding='utf-8')
        ledger = Ledger(Limits(seconds=60.0))
        api = MCPAcademic(ledger, [], fixture=self.fixture)
        self.addCleanup(api.close)
        failures = []

        def call():
            try:
                api.call('search_papers', {'query': 'synthetic'})
            except RuntimeError as exc:
                failures.append(str(exc))

        caller = Thread(target=call)
        caller.start()
        for _ in range(100):
            if api._inflight is not None:
                break
            sleep(.01)
        api.close()
        caller.join(timeout=5)
        self.assertFalse(api._thread.is_alive())
        self.assertFalse(caller.is_alive())
        self.assertEqual(failures, ['mcp_transport_error'])
        self.assertEqual(ledger.tools, 1)
        self.assertEqual(ledger.reason, 'mcp_transport_error')

    def test_public_projection_is_frozen_anonymous_and_strictly_replayable(self):
        # These responses are synthetic; this test does not collect real public data.
        sent = []
        responses = [
            {'results': [{'id': 'https://openalex.org/W-SYNTHETIC', 'doi': 'https://doi.org/10.1234/synthetic',
                'display_name': 'Synthetic OA title', 'publication_year': 2020,
                'authorships': [{'author': {'display_name': 'Synthetic Author', 'orcid': 'omit-this'},
                                'institutions': ['omit-affiliation']}], 'abstract_inverted_index': {'omit': [0]}}]},
            {'message': {'DOI': '10.1234/synthetic', 'title': ['Synthetic Crossref title'],
                         'author': [{'given': 'Synthetic', 'family': 'Author', 'affiliation': ['omit-affiliation']}],
                         'published': {'date-parts': [[2020]], 'timestamp': 123}, 'link': ['omit-this']}}]
        def handle(request):
            sent.append(request)
            return httpx.Response(200, json=responses[len(sent)-1])
        ledger, papers = Ledger(Limits(seconds=60.0)), []
        with patch.dict('os.environ', {'OPENALEX_API_KEY': 'synthetic-private-key', 'CROSSREF_MAILTO': 'private@example.test'}):
            with httpx.Client(transport=httpx.MockTransport(handle)) as client:
                api = PublicCaptureAcademic(ledger, papers, client)
                api.search(Query(query='synthetic exact', limit=5))
                first = json.dumps(api.responses[0], sort_keys=True)
                api.select(SelectPapers(paper_ids=['10.1234/synthetic']))
                api.lookup(DOI(doi='10.1234/synthetic'))
                api.search(Query(query='synthetic exact', limit=5))
                api.lookup(DOI(doi='10.1234/synthetic'))
        self.assertEqual(len(api.responses), 2)
        self.assertEqual(first, json.dumps(api.responses[0], sort_keys=True))
        self.assertTrue(all('authorization' not in request.headers and 'mailto' not in request.url.params for request in sent))
        self.assertNotIn('omit-', json.dumps(api.responses))
        self.assertNotIn('private', json.dumps(api.responses))
        self.assertEqual(papers[0]['title'], 'Synthetic OA title')
        self.assertEqual(api.responses[1]['json']['message']['title'], ['Synthetic Crossref title'])
        self.fixture.write_text(json.dumps({'responses': api.responses}), encoding='utf-8')
        with fixture_client(self.fixture) as replay:
            for params in ({'search': 'wrong query', 'per_page': 5}, {'search': 'synthetic exact', 'per_page': 1}):
                with self.assertRaises(FixtureMismatch):
                    replay.get('https://api.openalex.org/works', params=params)
            with self.assertRaises(FixtureMismatch):
                replay.post('https://api.openalex.org/works', params={'search': 'synthetic exact', 'per_page': 5})
            correct = replay.get('https://api.openalex.org/works', params={'search': 'synthetic exact', 'per_page': 5})
            self.assertEqual(correct.json(), api.responses[0]['json'])  # Mismatches did not consume it.
        replay_ledger, replay_papers = Ledger(Limits(seconds=60.0)), []
        with MCPAcademic(replay_ledger, replay_papers, fixture=self.fixture) as replay:
            replay.call('search_papers', {'query': 'synthetic exact', 'limit': 5})
            replay.call('select_papers', {'paper_ids': ['10.1234/synthetic']})
            replay.call('lookup_doi', {'doi': '10.1234/synthetic'})
            self.assertEqual(replay_papers, papers)
            self.assertEqual(replay.responses, [])
        self.assertEqual(replay_ledger.tools, 2)

    def test_capture_refuses_unavailable_projection_without_fabricating_not_found(self):
        with self.assertRaisesRegex(ValueError, 'public_capture_requires_network_mode'):
            MCPAcademic(Ledger(), [], capture_public=True)
        def failed(request):
            raise httpx.ReadTimeout('synthetic private exception')
        with httpx.Client(transport=httpx.MockTransport(failed)) as client:
            api = PublicCaptureAcademic(Ledger(), [], client)
            with self.assertRaisesRegex(RuntimeError, 'academic_request_failed'):
                api.search(Query(query='synthetic'))
        self.assertFalse(api.responses[0]['replayable'])
        self.assertEqual(api.responses[0]['exception_type'], 'ReadTimeout')
        self.assertNotIn('private exception', json.dumps(api.responses))
        self.fixture.write_text(json.dumps({'responses': api.responses}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'fixture_contains_unreplayable_capture'):
            fixture_client(self.fixture)
        for provider in ('openalex', 'crossref'):
            with self.subTest(provider=provider):
                papers = [{'doi': '10.1234/synthetic', 'selected': True}]
                with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404))) as client:
                    api = PublicCaptureAcademic(Ledger(), papers, client)
                    if provider == 'crossref':
                        self.assertIsNone(api.lookup(DOI(doi='10.1234/synthetic')))
                        self.assertEqual(api.verification['10.1234/synthetic']['status'], 'not_found')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'academic_request_failed'):
                            api.search(Query(query='synthetic'))
                        self.assertEqual(api.events[-1]['status'], 'request_error')
                self.assertEqual(api.responses[0]['status'], 404)
                self.assertTrue(api.responses[0]['replayable'])

    def test_exact_doi_url_singleton_capture_and_stdio_replay(self):
        # Synthetic identifier and metadata, not evidence of a live singleton lookup.
        sent = []
        records = [
            {'id': 'https://openalex.org/W-SYNTHETIC', 'doi': 'https://doi.org/10.1234/SYNTHETIC',
             'display_name': 'Synthetic singleton', 'publication_year': 2020,
             'authorships': [{'author': {'display_name': 'Synthetic Author', 'id': 'omit-author-id'}}],
             'abstract_inverted_index': {'omit-abstract': [0]}},
            {'message': {'DOI': '10.1234/synthetic', 'title': ['Synthetic singleton']}}]

        def handle(request):
            sent.append(request)
            return httpx.Response(200, json=records[len(sent)-1])

        papers = []
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            api = PublicCaptureAcademic(Ledger(), papers, client)
            result = api.search(Query(query='https://doi.org/10.1234/SYNTHETIC', limit=3))
            self.assertEqual(result[0]['doi'], '10.1234/synthetic')
            self.assertEqual(api.events[-1]['retrieval_mode'], 'doi_singleton')
            self.assertEqual(api.events[-1]['normalized_doi'], '10.1234/synthetic')
            api.search(Query(query='https://doi.org/10.1234/synthetic', limit=3))
            self.assertTrue(api.events[-1]['cache_hit'])
            api.select(SelectPapers(paper_ids=['10.1234/synthetic']))
            api.lookup(DOI(doi='10.1234/synthetic'))
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0].url.path, '/works/https://doi.org/10.1234/synthetic')
        self.assertEqual(dict(sent[0].url.params), {})
        self.assertNotIn('results', api.responses[0]['json'])
        self.assertNotIn('omit-', json.dumps(api.responses))
        self.fixture.write_text(json.dumps({'responses': api.responses}), encoding='utf-8')
        ledger, replay_papers = Ledger(Limits(tool_calls=2, seconds=60.0)), []
        with MCPAcademic(ledger, replay_papers, fixture=self.fixture) as replay:
            replay.call('search_papers', {'query': 'https://doi.org/10.1234/synthetic', 'limit': 3})
            replay.call('select_papers', {'paper_ids': ['10.1234/synthetic']})
            replay.call('lookup_doi', {'doi': '10.1234/synthetic'})
            self.assertEqual(replay_papers, papers)
            self.assertEqual(replay.events[0]['retrieval_mode'], 'doi_singleton')
        self.assertEqual(ledger.tools, 2)

    def test_singleton_missing_or_mismatched_doi_never_merges_and_keywords_stay_search(self):
        for returned_doi in (None, 'https://doi.org/10.1234/other-synthetic'):
            with self.subTest(returned_doi=returned_doi):
                raw = {'id': 'https://openalex.org/W-SYNTHETIC', 'doi': returned_doi,
                       'display_name': 'Synthetic unconfirmed version'}
                with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=raw))) as client:
                    api = PublicCaptureAcademic(Ledger(), [], client)
                    if returned_doi is None:
                        self.assertEqual(api.search(Query(query='https://doi.org/10.1234/synthetic')), [])
                        self.assertEqual(api.events[-1]['status'], 'insufficient_metadata')
                        self.assertEqual(api.events[-1]['gap_reason'], 'response_doi_missing')
                    else:
                        with self.assertRaisesRegex(ValueError, 'doi_mismatch'):
                            api.search(Query(query='https://doi.org/10.1234/synthetic'))
                        self.assertEqual(api.events[-1]['status'], 'doi_mismatch')
                    self.assertEqual(api.papers, [])
                    self.assertEqual(api.search_cache, {})  # Neither becomes a false cached not-found.
                    self.assertEqual(api.responses[0]['json']['doi'], returned_doi)
                    self.assertEqual(api.ledger.tools, 1)
        sent = []
        def keyword(request):
            sent.append(request)
            return httpx.Response(200, json={'results': []})
        with httpx.Client(transport=httpx.MockTransport(keyword)) as client:
            api = Academic(Ledger(), [], client=client, env={})
            for query in ('synthetic keywords', 'https://doi.org/10.1234/synthetic#fragment',
                          'Find https://doi.org/10.1234/synthetic'):
                api.search(Query(query=query, limit=3))
                self.assertEqual(api.events[-1]['retrieval_mode'], 'keyword')
                self.assertEqual(sent[-1].url.path, '/works')
                self.assertEqual(dict(sent[-1].url.params), {'search': query, 'per_page': '3'})

    def test_singleton_404_is_gap_but_429_stays_failure_with_safe_retry_after_replay(self):
        for status, header, expected_retry in ((404, None, None), (429, '300', 300),
                                                (429, 'private-invalid-header', None)):
            with self.subTest(status=status, header=header):
                headers = {'Retry-After': header} if header else {}
                with httpx.Client(transport=httpx.MockTransport(
                        lambda request: httpx.Response(status, headers=headers))) as client:
                    api = PublicCaptureAcademic(Ledger(), [], client)
                    query = Query(query='https://doi.org/10.1234/synthetic', limit=3)
                    if status == 404:
                        self.assertEqual(api.search(query), [])
                        self.assertEqual(api.events[-1]['gap_reason'], 'openalex_singleton_not_found')
                        self.assertEqual(api.search(query), [])
                        self.assertTrue(api.events[-1]['cache_hit'])
                        self.assertEqual(api.events[-1]['status'], 'not_found')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'academic_request_failed'):
                            api.search(query)
                        self.assertEqual(api.events[-1]['status'], 'transient_error')
                        self.assertEqual(api.events[-1]['diagnostic']['http_status'], 429)
                        self.assertEqual(api.events[-1]['diagnostic']['retry_after_seconds'], expected_retry)
                        self.assertEqual(api.search_cache, {})
                    self.assertEqual(api.ledger.tools, 1)  # No automatic retry.
                self.assertTrue(api.responses[0]['replayable'])
                self.assertNotIn('private-invalid-header', json.dumps(api.responses))
                self.fixture.write_text(json.dumps({'responses': api.responses}), encoding='utf-8')
                with fixture_client(self.fixture) as client:
                    replay = Academic(Ledger(), [], client=client, env={})
                    if status == 404:
                        self.assertEqual(replay.search(query), [])
                        self.assertEqual(replay.events[-1]['status'], 'not_found')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'academic_request_failed'):
                            replay.search(query)
                        self.assertEqual(replay.events[-1]['diagnostic']['http_status'], status)
                        self.assertEqual(replay.events[-1]['diagnostic']['retry_after_seconds'], expected_retry)


if __name__ == '__main__':
    unittest.main()
