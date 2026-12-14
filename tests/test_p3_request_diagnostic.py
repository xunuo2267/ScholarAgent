"""Request diagnostics are offline, bounded, and do not expose exception payloads."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx

from examples.p3_openalex_diagnostic import diagnose, main
from scholaragent.academic import Academic, Query
from scholaragent.research import Ledger


class RequestDiagnosticTests(unittest.TestCase):
    def setUp(self):
        blocker = patch('socket.socket.connect', side_effect=AssertionError('network forbidden'))
        blocker.start()
        self.addCleanup(blocker.stop)

    def test_error_diagnostics_keep_type_status_and_duration_without_secrets(self):
        cases = [('timeout', None, 'ReadTimeout'), ('proxy', None, 'ProxyError'),
                 ('status', 429, 'HTTPStatusError'), ('json', 200, 'JSONDecodeError'),
                 ('schema', 200, 'ValueError'), ('not_endpoint', 404, 'HTTPStatusError')]
        for case, status, exception_type in cases:
            requests = []
            def handler(request):
                requests.append(request)
                if case == 'timeout':
                    raise httpx.ReadTimeout('secret-token private-query')
                if case == 'proxy':
                    raise httpx.ProxyError('private proxy settings secret-token')
                if case == 'status':
                    return httpx.Response(429, text='secret-token')
                if case == 'json':
                    return httpx.Response(200, text='secret-token')
                if case == 'schema':
                    return httpx.Response(200, text='null')
                return httpx.Response(404, text='secret-token')
            with self.subTest(case=case), httpx.Client(transport=httpx.MockTransport(handler)) as client:
                api = Academic(Ledger(), [], client, {})
                with self.assertRaisesRegex(RuntimeError, '^academic_request_failed$'):
                    api.search(Query(query='private-query'))
                diagnostic = api.events[-1]['diagnostic']
                self.assertEqual(diagnostic['http_status'], status)
                self.assertEqual(diagnostic['exception_type'], exception_type)
                self.assertGreaterEqual(diagnostic['elapsed_ms'], 0)
                self.assertTrue(diagnostic['error_summary'])
                self.assertNotIn('secret-token', json.dumps(api.events))
                self.assertNotIn('private-query', json.dumps(api.events))
                self.assertNotEqual(api.events[-1]['status'], 'not_found')
                self.assertEqual(api.search_cache, {})
                self.assertEqual(len(requests), 1)

    def test_successful_empty_response_is_the_only_search_not_found(self):
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={'results': []}))) as client:
            api = Academic(Ledger(), [], client, {})
            self.assertEqual(api.search(Query(query='synthetic')), [])
            self.assertEqual(api.events[-1]['status'], 'not_found')
            self.assertEqual(api.events[-1]['diagnostic']['http_status'], 200)
            self.assertIsNone(api.events[-1]['diagnostic']['exception_type'])

    def test_manual_diagnostic_uses_one_identical_client_request_and_no_model(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(503, text='secret-token')
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with patch('examples.p3_openalex_diagnostic.diagnose', side_effect=lambda q: diagnose(q, client)), redirect_stdout(io.StringIO()) as out:
                code = main(['--query', 'ReAct prompting', '--limit', '5', '--execute'])
        result = json.loads(out.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(len(requests), 1)
        self.assertEqual(dict(requests[0].url.params), {'search': 'ReAct prompting', 'per_page': '5'})
        self.assertEqual(requests[0].headers['user-agent'], 'ScholarAgent/0.1')
        self.assertNotIn('authorization', requests[0].headers)
        self.assertTrue(all(value == 15 for value in requests[0].extensions['timeout'].values()))
        self.assertEqual(result['resources']['model_attempts'], 0)
        self.assertEqual(result['resources']['http_attempts'], 1)
        self.assertEqual(result['request_parameters'], {'query': 'ReAct prompting', 'limit': 5})
        self.assertEqual(result['diagnostic_kind'], 'new_request_not_historical_reproduction')
        self.assertNotIn('secret-token', out.getvalue())

    def test_no_execute_is_zero_requests(self):
        with patch('examples.p3_openalex_diagnostic.diagnose') as call, redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--query', 'ReAct prompting', '--limit', '5']), 2)
        call.assert_not_called()

    def test_client_initialization_failure_is_redacted_with_zero_http(self):
        with patch('examples.p3_openalex_diagnostic.Academic',
                   side_effect=httpx.InvalidURL('synthetic-private-port secret-token')):
            result = diagnose(Query(query='ReAct prompting', limit=5))
        self.assertEqual(result['outcome'], 'request_failed')
        self.assertEqual(result['resources']['http_attempts'], 0)
        self.assertEqual(result['resources']['model_attempts'], 0)
        detail = result['events'][0]['diagnostic']
        self.assertEqual(detail['phase'], 'client_initialization')
        self.assertEqual(detail['exception_type'], 'InvalidURL')
        self.assertIsNone(detail['http_status'])
        self.assertNotIn('synthetic-private-port', json.dumps(result))
        self.assertNotIn('secret-token', json.dumps(result))


if __name__ == '__main__':
    unittest.main()
