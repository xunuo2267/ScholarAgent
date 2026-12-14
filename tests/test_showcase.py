"""Showcase composition tests: synthetic PDF text, local index and scripted Mock model."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scholaragent.model import Message, ModelResponse, ToolCall, Usage
from scholaragent.rag import PDFIndex
from scholaragent.academic import Academic
from scholaragent.research import Ledger, Limits, Plan, Research, ResearchState
from scholaragent.research_cli import acceptance_record
from scholaragent.showcase import bind_selected_pdfs, evidence_stage, quote_choices, render_brief, save_run
from test_rag import SyntheticEmbedder, make_pdf


def reply(*calls):
    return ModelResponse(message=Message(role='assistant', content=None if calls else 'Synthetic completion.',
        tool_calls=[ToolCall(id=identifier, name=name, arguments=args) for identifier, name, args in calls]),
        usage=Usage(prompt_tokens=6, completion_tokens=4, total_tokens=10), latency_ms=0,
        finish_reason='tool_calls' if calls else 'stop')


class ShowcaseTests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('offline showcase test'))
        network.start()
        self.addCleanup(network.stop)
        base = Path(__file__).resolve().parents[1] / 'logs'
        base.mkdir(exist_ok=True)
        folder = TemporaryDirectory(prefix='synthetic_showcase_', dir=base)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pdf_dir = self.root / 'data' / 'demo'
        self.pdf_dir.mkdir(parents=True)
        self.index = PDFIndex(self.root / 'index.sqlite', SyntheticEmbedder())
        self.addCleanup(self.index.close)
        self.papers, self.manifest = [], {'papers': []}
        for suffix, content in [
            ('Alpha', 'This synthetic method uses photon observations to motivate stepwise decisions.'),
            ('Beta', 'This synthetic method uses protein measurements to plan intermediate reasoning steps.'),
        ]:
            path = self.pdf_dir / (suffix.lower() + '.pdf')
            title = 'Synthetic Method ' + suffix
            make_pdf(path, [title + '. ' + content])
            self.papers.append({'paper_id': 'synthetic-' + suffix, 'title': title, 'selected': True,
                                'authors': ['Synthetic Author'], 'doi': '10.1234/synthetic-' + suffix.lower(),
                                'sources': [{'provider': 'synthetic', 'record_id': suffix}],
                                'verification': {'status': 'verified'}})
            self.manifest['papers'].append({'title': title, 'path': path.relative_to(self.root).as_posix(),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'source_url': 'https://example.org/synthetic-' + suffix.lower() + '.pdf'})

    def documents(self):
        documents, gaps = bind_selected_pdfs(self.papers, self.manifest, self.index, self.root)
        self.assertEqual(gaps, [])
        return documents

    def ready_skills(self):
        return [reply(('load-l', 'load_skill', {'skill_id': 'literature-review'}),
                      ('load-c', 'load_skill', {'skill_id': 'technical-comparison'})),
                reply(('run-l', 'run_skill', {'skill_id': 'literature-review'}),
                      ('run-c', 'run_skill', {'skill_id': 'technical-comparison', 'question': 'Synthetic compare methods'}))]

    def report(self, documents):
        citations = []
        for document in documents:
            hit = self.index.retrieve('Synthetic', top_k=1, document_ids=[document['document_id']])[0]
            citations.append({'chunk_id': hit['chunk_id'], 'quote': hit['text']})
        return {'findings': [{'text': 'Synthetic example of a cited comparison; no real research claim.',
                              'citations': citations}], 'gaps': ['Synthetic fixture only.']}

    def test_selected_pdf_binding_uses_real_hash_page_text_and_selection(self):
        documents = self.documents()
        self.assertEqual(len(documents), 2)
        for document, paper in zip(documents, self.papers):
            self.assertEqual(document['paper_id'], paper['paper_id'])
            self.assertEqual(document['identity_check'], 'selected_title_and_first_page_title_and_file_hash')
            self.assertEqual(document['pages'], 1)
            self.assertEqual(document['metadata_binding'], 'user_supplied_not_verified')
        self.papers[1]['selected'] = False
        documents, gaps = bind_selected_pdfs(self.papers, self.manifest, self.index, self.root)
        self.assertEqual(len(documents), 1)
        self.assertEqual(len(gaps), 1)

    def test_explicit_and_implicit_metadata_handoffs_do_not_request_a_model_summary(self):
        # Synthetic search and DOI responses. The next model turn is for the PDF skills.
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                papers, adapter = [], Mock()
                ledger = Ledger(Limits(model_calls=8, tool_calls=16, cost=1.0))
                academic = Academic(ledger, papers, client=Mock(), env={})
                a, b = [p['doi'] for p in self.papers]
                academic.request = Mock(side_effect=[
                    {'results': [{'id': 'synthetic-' + str(n), 'doi': p['doi'], 'display_name': p['title']}
                                 for n, p in enumerate(self.papers)]},
                    {'message': {'DOI': a}}, None])
                kinds = ['search', 'verify'] + (['summarize'] if explicit else [])
                plan = Plan(goal='Synthetic comparison', tasks=[
                    dict(kind=kind, objective=kind, completion_criteria='Record gaps') for kind in kinds])
                state = ResearchState(request=plan.goal, status='awaiting_confirmation', plan=plan)
                adapter.generate.side_effect = [
                    reply(('search', 'search_papers', {'query': 'Synthetic'}), ('select', 'select_papers', {'paper_ids': [a, b]})),
                    reply(), reply(('a', 'lookup_doi', {'doi': a}), ('b', 'lookup_doi', {'doi': b})), reply(),
                    *self.ready_skills(), reply()]
                engine = Research(adapter, academic.registry(), ledger, papers, academic=academic)
                engine.execute(state, approved=True, structured_summary=True)
                self.assertEqual(state.status, 'completed')
                summary = json.loads(state.result)
                self.assertEqual([p['verification']['status'] for p in summary], ['verified', 'not_found'])
                self.assertTrue(all(p['access_level'] == 'metadata' for p in summary))
                self.assertEqual((adapter.generate.call_count, ledger.models, ledger.actions, ledger.tokens), (4, 4, 4, 40))
                if explicit:
                    last = acceptance_record(state, ledger)['tasks'][-1]
                    self.assertEqual((last['status'], last['stop_reason']), ('rendered', 'structured_metadata'))
                    self.assertFalse(last['model_answer_received'])
                    self.assertEqual(last['model_records'], [])
                ledger.reason = ''
                docs, gaps = bind_selected_pdfs(papers, self.manifest, self.index, self.root)
                result = evidence_stage(adapter, ledger, papers, self.index, docs, plan.goal)
                self.assertEqual(academic.request.call_count, 3)
                self.assertEqual(len(result['skill_results']), 2)
                self.assertEqual(result['status'], 'insufficient_evidence')  # No submit_report.
                result['mode'] = 'live_requested'
                transport = Mock(events=academic.events, transport_events=[])
                with patch('builtins.print'):
                    self.assertEqual(save_run(self.root, result, ledger, transport, papers, docs, gaps), 2)
                self.assertFalse(result['pipeline_completed'])
                self.assertEqual(result['research_outcome'], 'partial')

    def test_length_before_handoff_still_stops_without_a_pdf_success_claim(self):
        adapter = Mock()
        truncated = reply()
        truncated.finish_reason = 'length'
        adapter.generate.return_value = truncated
        ledger = Ledger()
        plan = Plan(goal='Synthetic', tasks=[dict(kind=k, objective=k, completion_criteria=k)
                                             for k in ('verify', 'summarize')])
        state = ResearchState(request=plan.goal, status='awaiting_confirmation', plan=plan)
        academic = Academic(ledger, self.papers, client=Mock(), env={})
        engine = Research(adapter, academic.registry(), ledger, self.papers, academic=academic)
        engine.execute(state, approved=True, structured_summary=True)
        self.assertEqual((state.status, ledger.reason, state.outcome), ('model_length', 'model_length', 'partial'))
        self.assertEqual(state.plan.tasks[-1].status, 'pending')
        self.assertEqual(adapter.generate.call_count, 1)
        text = render_brief({'status': state.status, 'mode': 'live_requested', 'papers': self.papers})
        self.assertNotIn('Retained structured skill evidence', text)
        self.assertIn('只展示元数据', text)

    def test_final_length_keeps_prior_checked_citations_but_never_completes(self):
        docs = self.documents()
        adapter = Mock()
        adapter.generate.side_effect = self.ready_skills() + [
            reply(('submit', 'submit_report', self.report(docs)))]
        ledger = Ledger(Limits(cost=1.0))
        result = evidence_stage(adapter, ledger, self.papers, self.index, docs, 'Compare synthetic papers')
        # The live loop now ends at acceptance. Exercise a legacy run that stopped
        # on its final acknowledgement without losing previously checked evidence.
        self.assertEqual(result['status'], 'report_accepted')
        ledger.reason = result['status'] = 'model_length'
        result['mode'] = 'live_requested'
        transport = Mock(transport_events=[], events=[
            dict(name='lookup_doi', normalized_doi=p['doi'], status='success', cache_hit=False) for p in self.papers])
        with patch('builtins.print'):
            self.assertEqual(save_run(self.root, result, ledger, transport, self.papers, docs, []), 2)
        self.assertEqual(len(result['report']['findings'][0]['citations']), 2)
        self.assertEqual(result['status'], 'model_length')
        self.assertEqual(result['resources']['reason'], 'model_length')
        self.assertFalse(result['pipeline_completed'])
        self.assertEqual(result['research_outcome'], 'partial')

    def test_hash_path_and_actual_pdf_title_mismatches_are_rejected(self):
        item = dict(self.manifest['papers'][0])
        for mutation, expected in [({'sha256': '0' * 64}, 'demo_pdf_hash_mismatch'),
                                   ({'path': '../outside.pdf'}, 'unapproved_demo_pdf_path')]:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                bind_selected_pdfs(self.papers, {'papers': [item | mutation]}, self.index, self.root)
        path = self.pdf_dir / 'wrong-title.pdf'
        make_pdf(path, ['A different synthetic title, not the selected work.'])
        wrong = item | {'path': path.relative_to(self.root).as_posix(),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        with self.assertRaisesRegex(ValueError, 'demo_pdf_title_mismatch'):
            bind_selected_pdfs(self.papers, {'papers': [wrong]}, self.index, self.root)

    def test_two_skills_pdf_retrieval_and_exact_citations_share_prior_budget(self):
        documents = self.documents()
        report = self.report(documents)
        adapter = Mock()
        adapter.generate.side_effect = self.ready_skills() + [reply(('submit', 'submit_report', report)), reply()]
        ledger = Ledger(Limits(model_calls=10, tool_calls=15, tokens=4000, cost=2.0))
        ledger.models, ledger.actions, ledger.tools, ledger.tokens, ledger.reserved = 2, 3, 1, 20, 0.03
        result = evidence_stage(adapter, ledger, self.papers, self.index, documents, 'Compare synthetic papers')
        self.assertEqual(result['status'], 'report_accepted')
        self.assertEqual(result['report']['citation_validation'], 'exact_quote_and_source_location_only')
        self.assertEqual(result['report']['semantic_support'], 'not_independently_verified')
        covered = {citation['document_id'] for finding in result['report']['findings'] for citation in finding['citations']}
        self.assertEqual(covered, {doc['document_id'] for doc in documents})
        self.assertEqual(ledger.models, 5)
        self.assertEqual(ledger.actions, 8)
        self.assertEqual(ledger.tools, 1)
        self.assertEqual(ledger.tokens, 50)
        self.assertAlmostEqual(ledger.reserved, 0.06)
        self.assertEqual(adapter.generate.call_count, 3)
        events = [event['event'] for event in result['skill_events']]
        self.assertIn('skill_load', events)
        self.assertEqual(events.count('skill_execute'), 2)
        self.assertEqual(events.count('skill_tool_invocation'), 6)
        rendered = render_brief(result)
        self.assertIn('Physical page 1', rendered)
        self.assertIn('semantic support is not independently verified', rendered)
        self.assertNotIn(str(self.root), rendered)

    def test_wrong_quote_handle_or_edited_literal_never_bypasses_exact_check(self):
        docs = self.documents()
        text = 'Synthetic inter-\nleaved reasoning. ' * 12
        choices = quote_choices('E1', text)
        self.assertGreater(len(choices), 1)
        self.assertTrue(all(20 <= len(q) <= 500 and q in text for q in choices.values()))
        self.assertIn('-\n', choices['E1.1'])
        for bad in ({'quote_id': 'E2.1'}, {'quote_id': 'E1.99'}, {'quote': 'Invented synthetic text.'},
                    {'quote_id': 'E1.1', 'quote': 'Invented synthetic text.'}, {}):
            with self.subTest(bad=bad):
                report = self.report(docs)
                report['findings'][0]['citations'][0] = {'chunk_id': 'E1', **bad}
                adapter = Mock()
                adapter.generate.side_effect = self.ready_skills() + [
                    reply(('submit', 'submit_report', report)), reply()]
                result = evidence_stage(adapter, Ledger(Limits(cost=1.0)), self.papers, self.index, docs, 'Compare')
                self.assertFalse(result['report'])
                self.assertEqual(result['status'], 'insufficient_evidence')
                self.assertTrue(result['tool_trace'][-4]['error'] in ('quote_not_found_in_cited_chunk', 'invalid_arguments'))

    def test_observed_usage_stops_before_unaffordable_retry(self):
        # Synthetic calls with the four recorded usage pairs. Rejected text is
        # deliberately invented here; the real failed tool arguments were not saved.
        docs = self.documents()
        bad = self.report(docs)
        bad['findings'][0]['citations'][0]['quote'] = 'Synthetic quote missing from the cited source.'
        replies = self.ready_skills() + [
            reply(('direct', 'retrieve_pdf', {'query': 'Synthetic', 'document_ids': [d['document_id'] for d in docs]})),
            reply(('submit', 'submit_report', bad))]
        for turn, (prompt, completion) in zip(replies, [(1972, 45), (2581, 83), (5360, 162), (5882, 435)]):
            turn.usage = Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)
        ledger = Ledger(Limits(model_calls=24, tool_calls=32, tokens=40000, cost=1.2,
                               model_reserve=.02, tool_reserve=.02))
        ledger.models, ledger.actions, ledger.tools, ledger.tokens, ledger.reserved = 13, 8, 4, 21139, .34
        adapter = Mock()
        adapter.config.max_output_tokens = 1024
        adapter.generate.side_effect = replies
        result = evidence_stage(adapter, ledger, self.papers, self.index, docs, 'Compare synthetic papers')
        self.assertEqual(adapter.generate.call_count, 4)
        self.assertEqual((ledger.models, ledger.actions, ledger.tokens), (17, 14, 37659))
        self.assertAlmostEqual(ledger.reserved, .42)
        self.assertEqual(result['tool_trace'][-3]['error'], 'quote_not_found_in_cited_chunk')
        self.assertEqual(result['tool_trace'][-2]['event'], 'token_preflight_stop')
        self.assertEqual(result['tool_trace'][-2]['remaining'], 2341)
        self.assertEqual(result['tool_trace'][-1]['reason'], 'token_budget')
        self.assertEqual(result['status'], ledger.reason)
        self.assertFalse(result['report'])

    def test_last_permitted_action_must_be_accepted_to_finish(self):
        docs = self.documents()
        for valid in (True, False):
            with self.subTest(valid=valid):
                report = self.report(docs)
                if not valid:
                    report['findings'][0]['citations'].pop()
                ledger = Ledger(Limits(tool_calls=5))
                adapter = Mock()
                adapter.generate.side_effect = self.ready_skills() + [reply(('last', 'submit_report', report))]
                result = evidence_stage(adapter, ledger, self.papers, self.index, docs, 'Compare synthetic papers')
                self.assertEqual((ledger.actions, adapter.generate.call_count), (5, 3))
                self.assertEqual(result['status'], 'report_accepted' if valid else 'tool_budget')
                self.assertEqual(bool(result['report']), valid)
                self.assertEqual(result['tool_trace'][-2]['report_accepted'], valid)

    def test_provider_usage_over_estimate_still_stops_before_dispatch(self):
        ledger = Ledger(Limits(tokens=20000))
        adapter = Mock()
        adapter.config.max_output_tokens = 1024
        turn = self.ready_skills()[0]
        turn.usage = Usage(prompt_tokens=19999, completion_tokens=45, total_tokens=20044)
        adapter.generate.side_effect = [turn]
        result = evidence_stage(adapter, ledger, self.papers, self.index, self.documents(), 'Compare')
        self.assertEqual((ledger.models, ledger.actions, ledger.tokens), (1, 0, 20044))
        self.assertEqual(result['status'], 'token_budget')
        self.assertEqual(result['tool_trace'][-1]['reason'], 'token_budget')
        self.assertFalse(result['report'])

    def test_invented_id_nonmatching_quote_missing_document_and_unrun_skills_cannot_submit(self):
        documents = self.documents()
        good = self.report(documents)
        cases = []
        for mutation in ('id', 'quote', 'coverage', 'skills', 'empty_skill'):
            report = json.loads(json.dumps(good))
            if mutation == 'id':
                report['findings'][0]['citations'][0]['chunk_id'] = 'invented-synthetic-id'
            elif mutation == 'quote':
                report['findings'][0]['citations'][0]['quote'] = 'This invented synthetic quotation is absent from the PDF.'
            elif mutation == 'coverage':
                report['findings'][0]['citations'] = report['findings'][0]['citations'][:1]
            cases.append((mutation, report))
        for mutation, report in cases:
            with self.subTest(mutation=mutation):
                adapter = Mock()
                setup = [] if mutation == 'skills' else self.ready_skills()
                if mutation == 'empty_skill':
                    setup[1] = reply(('run-l', 'run_skill', {'skill_id': 'literature-review'}),
                                     ('run-c', 'run_skill', {'skill_id': 'technical-comparison', 'question': ''}))
                    setup.append(reply(('direct-retrieval', 'retrieve_pdf', {'query': 'Synthetic',
                        'document_ids': [doc['document_id'] for doc in documents], 'top_k': 3})))
                adapter.generate.side_effect = setup + [reply(('submit', 'submit_report', report)), reply()]
                result = evidence_stage(adapter, Ledger(Limits(model_calls=10, tool_calls=20, cost=1.0)),
                                        self.papers, self.index, documents, 'Compare synthetic papers')
                self.assertEqual(result['status'], 'insufficient_evidence')
                self.assertFalse(result['report'])
                expected = {'id': 'citation_not_retrieved', 'quote': 'quote_not_found_in_cited_chunk',
                            'coverage': 'selected_documents_not_cited', 'skills': 'required_skills_not_executed',
                            'empty_skill': 'required_skill_evidence_missing'}
                self.assertEqual(json.loads(adapter.generate.call_args.args[0][-1].content)['error'], expected[mutation])
                self.assertTrue(any(e.get('error') == expected[mutation] for e in result['tool_trace']))
                self.assertNotIn('content', json.dumps(result['tool_trace']))

    def test_tool_budget_stop_retains_structured_skill_evidence_without_summary_call(self):
        documents = self.documents()
        ledger = Ledger(Limits(model_calls=10, tool_calls=5, cost=1.0))
        ledger.actions, ledger.models, ledger.tokens = 1, 2, 20
        adapter = Mock()
        adapter.generate.side_effect = self.ready_skills()
        result = evidence_stage(adapter, ledger, self.papers, self.index, documents, 'Compare synthetic papers')
        self.assertEqual(result['status'], 'tool_budget')
        self.assertEqual(ledger.reason, 'tool_budget')
        self.assertEqual(ledger.actions, 5)
        self.assertEqual(adapter.generate.call_count, 2)
        self.assertEqual(ledger.models, 4)
        self.assertFalse(result['report'])
        self.assertEqual(set(result['skill_results']), {'literature-review', 'technical-comparison'})
        self.assertEqual(result['skill_results']['technical-comparison']['status'], 'evidence_ready')
        rendered = render_brief(result)
        self.assertIn('Retained structured skill evidence', rendered)
        self.assertIn('Synthetic Method Alpha', rendered)

    def test_interruption_preserves_completed_skill_work_and_charged_attempts(self):
        adapter = Mock()
        adapter.generate.side_effect = self.ready_skills() + [KeyboardInterrupt()]
        ledger = Ledger(Limits(cost=1.0))
        result = evidence_stage(adapter, ledger, self.papers, self.index, self.documents(), 'Compare synthetic papers')
        self.assertEqual(result['status'], 'cancelled')
        self.assertEqual((ledger.models, ledger.actions), (3, 4))
        self.assertEqual(set(result['skill_results']), {'literature-review', 'technical-comparison'})
        self.assertFalse(result['report'])
        self.assertTrue(result['tool_trace'][0]['action_count_is_lower_bound'])


if __name__ == '__main__':
    unittest.main()
