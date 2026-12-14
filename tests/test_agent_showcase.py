"""Entire offline agent composition: real MCP/PDF/index, synthetic model and HTTP data.

Windows requires subprocess/stdio IPC permission. The MCP child is explicitly in
fixture mode with HTTPX MockTransport, which never falls back to live requests.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scholaragent.academic_mcp import MCPAcademic
from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.rag import PDFIndex
from scholaragent.research import Ledger, Limits, Research, ResearchState
from scholaragent.research_cli import acceptance_record
from scholaragent.showcase import bind_selected_pdfs, evidence_stage, render_brief
from test_rag import SyntheticEmbedder, make_pdf


def answer(text=None, calls=()):
    return ModelResponse(message=Message(role='assistant', content=text,
        tool_calls=[ToolCall(id=identifier, name=name, arguments=arguments)
                    for identifier, name, arguments in calls]),
        usage=Usage(prompt_tokens=6, completion_tokens=4, total_tokens=10), latency_ms=0,
        finish_reason='tool_calls' if calls else 'stop')


class AgentShowcaseTests(unittest.TestCase):
    def test_planner_mcp_selection_verification_pdf_skills_report_share_one_run(self):
        base = Path(__file__).resolve().parents[1] / 'logs'
        base.mkdir(exist_ok=True)
        folder = TemporaryDirectory(prefix='synthetic_agent_chain_', dir=base)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        pdf_dir = root / 'data' / 'demo'
        pdf_dir.mkdir(parents=True)
        manifest, works = {'papers': []}, []
        for suffix, text in [
            ('Alpha', 'This synthetic method uses photon observations to motivate stepwise decisions.'),
            ('Beta', 'This synthetic method uses protein measurements to plan intermediate reasoning steps.'),
        ]:
            path = pdf_dir / (suffix.lower() + '.pdf')
            title = 'Synthetic Method ' + suffix
            make_pdf(path, [title + '. ' + text])
            manifest['papers'].append({'title': title, 'path': path.relative_to(root).as_posix(),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'source_url': 'https://example.org/synthetic-' + suffix.lower() + '.pdf'})
            works.append({'id': 'https://openalex.org/W-SYNTHETIC-' + suffix,
                'doi': 'https://doi.org/10.1234/synthetic-' + suffix.lower(),
                'display_name': title, 'publication_year': 2020,
                'authorships': [{'author': {'display_name': 'Synthetic Author'}}]})
        fixture = root / 'http_fixture.json'
        fixture.write_text(json.dumps({'responses': [
            {'provider': 'openalex', 'json': {'results': works}},
            {'provider': 'crossref', 'doi': '10.1234/synthetic-alpha', 'json': {'message': {
                'DOI': '10.1234/synthetic-alpha', 'title': ['Synthetic Method Alpha'],
                'author': [{'given': 'Synthetic', 'family': 'Author'}]}}},
            {'provider': 'crossref', 'doi': '10.1234/synthetic-beta', 'status': 404},
        ]}), encoding='utf-8')
        plan = {'goal': 'Review synthetic metadata before comparing PDF methods', 'tasks': [
            {'kind': 'search', 'objective': 'Find and select synthetic candidates',
             'completion_criteria': 'Relevant synthetic candidates are selected'},
            {'kind': 'verify', 'objective': 'Check selected DOI metadata',
             'completion_criteria': 'Record verified metadata or an explicit missing result'},
            {'kind': 'summarize', 'objective': 'Summarize selected metadata and gaps',
             'completion_criteria': 'Preserve sources and incomplete verification without full-text claims'},
        ]}
        scripted_calls = []

        def scripted_model(messages, tools=None):
            number = len(scripted_calls) + 1
            scripted_calls.append(number)
            if number == 1:
                self.assertIn('concrete plan instance', messages[0].content)
                return answer(json.dumps(plan))
            if number == 2:
                return answer(calls=[('search', 'search_papers', {'query': 'Synthetic methods', 'limit': 2})])
            if number == 3:
                found = json.loads(messages[-1].content)['result']
                self.assertEqual(len(found), 2)
                return answer(calls=[('select', 'select_papers', {'paper_ids': [p['paper_id'] for p in found]})])
            if number == 4:
                return answer('Selected the synthetic candidates; metadata only.')
            if number == 5:
                return answer(calls=[('verify-a', 'lookup_doi', {'doi': '10.1234/synthetic-alpha'}),
                                     ('verify-b', 'lookup_doi', {'doi': '10.1234/synthetic-beta'})])
            if number == 6:
                observations = [json.loads(message.content) for message in messages if message.role == 'tool']
                self.assertEqual(observations[0]['result']['doi'], '10.1234/synthetic-alpha')
                self.assertIsNone(observations[1]['result'])
                return answer('Synthetic Alpha metadata verified; Synthetic Beta DOI was not found.')
            if number == 7:
                context = json.loads(messages[-1].content)
                self.assertEqual(context['verification']['10.1234/synthetic-beta']['status'], 'not_found')
                return answer('Synthetic selected metadata only. Beta verification remains unresolved.')
            if number == 8:
                return answer(calls=[('load-review', 'load_skill', {'skill_id': 'literature-review'}),
                                     ('load-compare', 'load_skill', {'skill_id': 'technical-comparison'})])
            if number == 9:
                return answer(calls=[('run-review', 'run_skill', {'skill_id': 'literature-review'}),
                                     ('run-compare', 'run_skill', {'skill_id': 'technical-comparison',
                                                                 'question': 'Synthetic compare methods'})])
            if number == 10:
                observations = [json.loads(message.content).get('result', {})
                                for message in messages if message.role == 'tool']
                comparison = next(value for value in observations if value.get('status') == 'evidence_ready')
                # Scripted model consumes actual returned excerpts; IDs are never invented.
                citations = [{'chunk_id': doc['excerpts'][0]['chunk_id'],
                              'quote_id': next(iter(doc['excerpts'][0]['quotes']))}
                             for doc in comparison['matrix'][0]['documents']]
                shown = [hit['chunk_id'] for row in comparison['matrix'] for doc in row['documents']
                         for hit in doc['excerpts'] if 'quotes' in hit]
                self.assertEqual(len(shown), len(set(shown)))
                return answer(calls=[('submit', 'submit_report', {'findings': [{
                    'text': 'Synthetic example comparing the two supplied method passages.', 'citations': citations}],
                    'gaps': ['Synthetic Beta DOI was not found; source semantics are not independently verified.']})])
            raise AssertionError('Unexpected additional model invocation')

        adapter = Mock()
        adapter.generate.side_effect = scripted_model
        ledger = Ledger(Limits(model_calls=15, tool_calls=15, tokens=4000, cost=1.0, seconds=120.0))
        papers = []
        index = PDFIndex(root / 'index.sqlite', SyntheticEmbedder())
        self.addCleanup(index.close)
        # Blocks accidental parent HTTP; child uses its explicit fixture-only transport.
        with patch('httpx.HTTPTransport.handle_request', side_effect=AssertionError('No live HTTP allowed')):
            with MCPAcademic(ledger, papers, fixture=fixture) as academic:
                self.assertNotIn('DASHSCOPE_API_KEY', academic._parameters.env)
                self.assertEqual({tool['name'] for tool in academic.discovered_tools},
                                 {'search_papers', 'select_papers', 'lookup_doi'})
                engine = Research(adapter, academic.registry(), ledger, papers, academic=academic,
                                  diagnostic_dir=root / 'planner_failures')
                state = engine.plan(ResearchState(request='Review synthetic papers then compare their methods'))
                self.assertEqual(state.status, 'awaiting_confirmation')
                engine.execute(state, approved=True)
                self.assertEqual(state.status, 'completed')
                self.assertEqual(len([paper for paper in papers if paper['selected']]), 2)
                self.assertEqual(academic.verification['10.1234/synthetic-alpha']['status'], 'verified')
                self.assertEqual(academic.verification['10.1234/synthetic-beta']['status'], 'not_found')
                metadata = acceptance_record(state, ledger)
                self.assertEqual((ledger.models, ledger.actions, ledger.tools, ledger.tokens), (7, 4, 3, 70))
                self.assertEqual([event['tool'] for event in academic.transport_events if event['event'] == 'mcp_call'],
                                 ['search_papers', 'select_papers', 'lookup_doi', 'lookup_doi'])
                self.assertTrue(all(event['mode'] == 'fixture' for event in academic.transport_events if event['event'] == 'mcp_call'))
                self.assertEqual(sum(event.get('http_attempts', 0) for event in academic.transport_events), 3)
                self.assertEqual(metadata['tasks'][1]['academic_trace'][-1]['status'], 'not_found')
                started = ledger.started
                ledger.reason = ''  # Same documented phase transition as the CLI; no new ledger.
                documents, gaps = bind_selected_pdfs(papers, manifest, index, root)
                self.assertFalse(gaps)
                self.assertEqual(len(documents), 2)
                result = evidence_stage(adapter, ledger, papers, index, documents, 'Compare synthetic papers')
                self.assertEqual(result['status'], 'report_accepted')
                self.assertTrue(result['tool_trace'][-2]['report_accepted'])
                self.assertEqual(ledger.started, started)
                self.assertEqual((ledger.models, ledger.actions, ledger.tools, ledger.tokens), (10, 9, 3, 100))
                self.assertAlmostEqual(ledger.reserved, 0.13)
                self.assertEqual(adapter.generate.call_count, 10)
                self.assertEqual(set(result['skill_results']), {'literature-review', 'technical-comparison'})
                beta_review = next(row for row in result['skill_results']['literature-review']['papers']
                                   if row['doi'] == '10.1234/synthetic-beta')
                self.assertIn('doi_not_verified', beta_review['metadata_gaps'])
                self.assertEqual(beta_review['verification'], 'not_found')
                citations = result['report']['findings'][0]['citations']
                self.assertEqual({ref['document_id'] for ref in citations}, {doc['document_id'] for doc in documents})
                for ref in citations:
                    page_text = index.db.execute('SELECT text FROM pages WHERE document_id=? AND page=?',
                                                 (ref['document_id'], ref['page'])).fetchone()[0]
                    self.assertEqual(page_text[ref['start']:ref['end']], ref['quote'])
                    self.assertEqual(ref['page'], 1)
                    self.assertIn('example.org/synthetic-', ref['source_url'])
                self.assertIn('Physical page 1', render_brief(result))
                self.assertIn('not found', render_brief(result))
        self.assertFalse(academic._thread.is_alive())


if __name__ == '__main__':
    unittest.main()
