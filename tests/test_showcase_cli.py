"""Offline operator-safety and demonstration checks. Synthetic paper inputs only."""
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from examples.showcase_public import REPLAY, compare_excerpts
from scholaragent.academic_mcp import fixture_client
from scholaragent.research import Ledger
from scholaragent.showcase import ROOT, matches_version, save_run
from scholaragent.showcase_cli import main, metadata_request


class ShowcaseCliTests(unittest.TestCase):
    def test_archived_projection_integrity_and_strictly_offline_transport(self):
        sample = json.loads(REPLAY.read_text('utf-8'))
        self.assertEqual(len(sample['responses']), 4)
        with fixture_client(REPLAY) as client:
            for record in sample['responses']:
                request = record['request']
                response = client.get('https://api.' + record['provider'] + '.org' + request['path'],
                                      params=request['params'])
                self.assertEqual(response.status_code, record['status'])
                if record['status'] == 404:
                    # Crossref 404 has no saved body. HTTPX must replay a bodyless
                    # response, and Academic.lookup handles the status before JSON.
                    self.assertIsNone(record['json'])
                    self.assertEqual(response.content, b'')
                else:
                    self.assertEqual(response.json(), record['json'])
        sample['responses'][0]['json'] = {'id': 'synthetic_tampering'}
        (ROOT / 'logs').mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / 'logs') as directory:
            path = Path(directory) / 'corrupt.json'
            path.write_text(json.dumps(sample), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'fixture_projection_hash_mismatch'):
                fixture_client(path)

    def test_no_implicit_execution_key_read_or_file_sharing(self):
        with patch('scholaragent.showcase_cli.QwenConfig.from_env') as config, \
                patch('scholaragent.showcase_cli.MCPAcademic') as mcp, \
                patch('scholaragent.showcase_cli.demo_manifest') as files, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ['--model-dir', 'synthetic-model']
            self.assertEqual(main(args), 2)
            for extra in (['--execute'], ['--execute', '--allow-cloud-pdf'],
                          ['--execute', '--prior-spend-cny', '1']):
                with self.assertRaises(SystemExit):
                    main(args + extra)
            config.assert_not_called()
            mcp.assert_not_called()
            files.assert_not_called()

    def test_selected_version_must_match_and_uses_separate_demo_metadata(self):
        target = dict(title='Synthetic title', doi='10.1234/synthetic', version='synthetic')
        self.assertFalse(matches_version(dict(target, doi='10.1234/different'), target))
        self.assertFalse(matches_version(dict(target, title='Other'), target))
        self.assertTrue(matches_version(dict(target, title='SYNTHETIC TITLE'), target))
        request = metadata_request('Compare', {'papers': [target]}, True)
        self.assertIn('https://doi.org/10.1234/synthetic', request)

    def test_unmatched_abstract_yields_a_gap_instead_of_canned_comparison(self):
        index = Mock()
        doc = {'document_id': 'synthetic', 'title': 'Synthetic title'}
        matrix = [{'documents': [dict(doc, excerpts=[dict(doc, chunk_id='a', text='No method description.')])]}]
        report = compare_excerpts(index, [doc], matrix)
        self.assertFalse(report['findings'])
        self.assertTrue(report['gaps'])
        index.validate_quote.assert_not_called()

    def test_replay_and_operator_outcomes_require_actual_checks(self):
        rows = [dict(paper_id=doi, doi=doi, selected=True, title='Synthetic', sources=[], verification={'status': status})
                for doi, status in [('10.1234/synthetic-a', 'verified'), ('10.1234/synthetic-b', 'not_found')]]
        ledger = Ledger()
        ledger.reason = 'answered'
        ledger.tools = 4
        academic = Mock(events=[], transport_events=[])
        result = {'mode': 'offline_public_replay', 'status': 'answered',
                  'report': {'findings': [{'text': 'Synthetic', 'citations': []}]}}
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=logs) as location, redirect_stdout(io.StringIO()):
            folder = Path(location)
            self.assertEqual(save_run(folder, result, ledger, academic, rows, rows, []), 2)
            self.assertFalse(result['pipeline_completed'])
            self.assertEqual(result['external_http_attempts'], 0)
            self.assertEqual(json.loads((folder / 'run.json').read_text('utf-8'))['resources']['reason'], 'answered')
            self.assertEqual(result['research_outcome'], 'partial')


if __name__ == '__main__':
    unittest.main()
