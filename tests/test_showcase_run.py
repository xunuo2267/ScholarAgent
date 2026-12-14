"""Read-only audit of the 2026-12-13 demonstration. No retrieval or generation."""
import hashlib
import json
import sqlite3
import unittest
from contextlib import closing

from pypdf import PdfReader

from scholaragent.showcase import ROOT, demo_manifest


class ShowcaseRunTests(unittest.TestCase):
    def setUp(self):
        self.proof = json.loads((ROOT / 'workflow/evidence/showcase_qwen_budget_20261213.json').read_text('utf-8'))
        self.report = self.proof['offline_review']['checked_report']

    def test_archived_budget_stop_and_offline_brief_are_separate(self):
        run = self.proof
        self.assertEqual(run['original_status'], 'token_budget')
        self.assertEqual(run['research_outcome'], 'partial')
        self.assertTrue(run['original_report_empty'])
        self.assertFalse(run['pipeline_completed'])
        self.assertEqual(run['models'][-2]['cumulative'], 37659)
        self.assertEqual(run['models'][-1]['cumulative'], 44436)
        self.assertEqual(sum(p['total_tokens'] for p in run['by_phase'].values()), 44436)
        self.assertEqual(run['evidence_tools'][-1]['attempt'], 17)
        self.assertEqual(run['evidence_tools'][-1]['error'], 'quote_not_found_in_cited_chunk')
        self.assertFalse(run['evidence_tools'][-1]['report_accepted'])
        brief = (ROOT / 'docs/SHOWCASE_QWEN_BRIEF.md').read_text('utf-8')
        for finding in self.report['findings']:
            self.assertIn(finding['text'], brief)
            for ref in finding['citations']:
                self.assertIn('> ' + ref['quote'].replace('\n', '\n> '), brief)
                self.assertIn(f"{ref['source_url']}#page={ref['page']}", brief)
                handle = run['handles'][ref['chunk_id']]
                self.assertIn(f"{handle} · 页内字符 `[{ref['start']}, {ref['end']})`", brief)

    def test_same_run_index_and_pdf_page_slices(self):
        folder = ROOT / 'data/runs/a8db919811894b3d8a12164f3d42083e'
        if not folder.exists():
            self.skipTest('Private run not installed. Cannot verify the original index or PDF slices.')
        for name in ('run.json', 'index.sqlite', 'report.md'):
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                             self.proof['source_sha256'][name])
        run = json.loads((folder / 'run.json').read_text('utf-8'))
        self.assertEqual(run['report'], {})
        self.assertEqual(run['citation_handles'], self.proof['handles'])
        self.assertEqual(run['resources'], self.proof['original_resources'])
        hits = [hit for row in run['skill_results']['technical-comparison']['matrix']
                for doc in row['documents'] for hit in doc['excerpts']]
        self.assertEqual(len(hits), 12)
        returned = {hit['chunk_id'] for hit in hits}
        self.assertEqual(returned, set(run['citation_handles']))
        self.assertEqual(len(returned), 7)
        readers = {p['sha256']: PdfReader(ROOT / p['path']) for p in demo_manifest()['papers']}
        covered = set()
        uri = (folder / 'index.sqlite').as_uri() + '?mode=ro&immutable=1'
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            for hit in hits:
                row = db.execute('SELECT * FROM chunks WHERE chunk_id=?', (hit['chunk_id'],)).fetchone()
                for field in ('document_id', 'page', 'text', 'start', 'end'):
                    self.assertEqual(row[field], hit[field])
                page = readers[row['document_id']].pages[row['page'] - 1].extract_text()
                self.assertEqual(page[row['start']:row['end']], row['text'])
            for finding in self.report['findings']:
                for ref in finding['citations']:
                    self.assertIn(ref['chunk_id'], returned)
                    hit = next(h for h in hits if h['chunk_id'] == ref['chunk_id'])
                    for field in ('document_id', 'page', 'doi', 'source_url'):
                        self.assertEqual(ref[field], hit[field])
                    self.assertTrue(hit['start'] <= ref['start'] < ref['end'] <= hit['end'])
                    page = readers[ref['document_id']].pages[ref['page'] - 1].extract_text()
                    self.assertEqual(page[ref['start']:ref['end']], ref['quote'])
                    covered.add(ref['document_id'])
        self.assertEqual(covered, set(readers))
