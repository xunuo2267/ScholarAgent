import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import httpx
from pydantic import SecretStr, ValidationError
from scholaragent.model import Message, ModelError, ModelResponse, Usage, ToolCall
from scholaragent.academic import Academic, convert, merge, normalize_doi, Query, DOI, SelectPapers
from scholaragent.research import Research, ResearchState, Ledger, Limits, BudgetedModel, Plan, PlanDraft
from scholaragent.research_cli import acceptance_record, confirm, main
from scholaragent.tools import ToolRegistry, ToolSpec

PLAN = {'goal':'Synthetic search', 'tasks':[{'objective':'find metadata', 'completion_criteria':'list sources'}]}
def response(text):
    return ModelResponse(message=Message(role='assistant', content=text), usage=Usage(prompt_tokens=2, completion_tokens=2, total_tokens=4), latency_ms=0)

class P3Tests(unittest.TestCase):
    def setUp(self):
        patcher = patch('socket.socket.connect', side_effect=AssertionError('offline'))
        patcher.start()
        self.addCleanup(patcher.stop)
        local_logs = Path(__file__).resolve().parents[1] / 'logs'
        local_logs.mkdir(exist_ok=True)
        directory = TemporaryDirectory(prefix='synthetic_planner_test_', dir=local_logs)
        self.addCleanup(directory.cleanup)
        self.diagnostic_dir = Path(directory.name)
        records = patch('scholaragent.research.PLANNER_FAILURE_DIR', self.diagnostic_dir)
        records.start()
        self.addCleanup(records.stop)

    def engine(self, replies, limits=None):
        adapter = Mock()
        adapter.generate.side_effect = replies
        ledger = Ledger(limits)
        return Research(adapter, ToolRegistry(), ledger, []), adapter

    def test_plan_execute_shared_budget(self):
        engine, adapter = self.engine([response(json.dumps(PLAN)), response('metadata only'), response('summary')])
        state = engine.plan(ResearchState(request='test'))
        self.assertEqual(state.status, 'awaiting_confirmation')
        engine.execute(state, True)
        self.assertEqual(state.status, 'insufficient_evidence')
        self.assertIn('证据不足', state.result)
        self.assertEqual(engine.ledger.models, 2)
        self.assertEqual(engine.ledger.tokens, 8)
        preloaded = [{'title': 'Old metadata', 'sources': [{'provider': 'openalex', 'record_id': 'W0'}]}]
        adapter = Mock()
        adapter.generate.side_effect = [response(json.dumps(PLAN)), response('answer'), response('summary')]
        engine = Research(adapter, ToolRegistry(), Ledger(), preloaded)
        state = engine.plan(ResearchState(request='test'))
        self.assertEqual(engine.execute(state, True).status, 'insufficient_evidence')
        engine, adapter = self.engine([response(json.dumps(PLAN)), response('done')], Limits(model_calls=1))
        state = engine.plan(ResearchState(request='test'))
        engine.execute(state, True)
        self.assertEqual(state.status, 'model_budget')
        self.assertEqual(adapter.generate.call_count, 1)

    def test_confirmation_adjust_reject(self):
        engine, adapter = self.engine([response(json.dumps(PLAN)), response(json.dumps(PLAN))])
        state = engine.plan(ResearchState(request='test'))
        self.assertTrue(confirm(engine, state, read=Mock(side_effect=['narrow scope','yes']), show=lambda x: None))
        self.assertEqual(engine.ledger.models, 2)
        self.assertFalse(confirm(engine, state, read=lambda x:'no', show=lambda x:None))
        engine.execute(state, True)
        self.assertEqual(adapter.generate.call_count, 2)

    def test_invalid_plan(self):
        # Explicit synthetic fixtures: none are the unavailable live Planner response.
        forged = {'goal': 'Synthetic', 'tasks': [{'objective': 'x', 'completion_criteria': 'x',
                                        'tool_trace': [{'name': 'search_papers'}]}]}
        cases = [
            ('Synthetic malformed JSON', 'json_parse', 'invalid_json', [], 'json_invalid'),
            ('{}', 'schema_validation', 'schema_validation_failed', ['goal'], 'missing'),
            (json.dumps(PlanDraft.model_json_schema()),
             'schema_validation', 'schema_validation_failed', ['goal'], 'missing'),
            (json.dumps({'goal': 'Synthetic', 'tasks': []}),
             'schema_validation', 'schema_validation_failed', ['tasks'], 'too_short'),
            (json.dumps({'goal': 'Synthetic', 'tasks': [{'objective': 'x', 'completion_criteria': []}]}),
             'schema_validation', 'schema_validation_failed', ['tasks', 0, 'completion_criteria'], 'string_type'),
            (json.dumps(forged), 'prefilled_check', 'prefilled_plan', None, None),
        ]
        paths = set()
        for text, stage, summary, location, error_type in cases:
            with self.subTest(stage=stage, error_type=error_type):
                reply = response(text).model_copy(update={'finish_reason': 'stop'})
                engine, adapter = self.engine([reply])
                state = engine.plan(ResearchState(request='Synthetic private request not for logging'))
                self.assertEqual(state.status, 'invalid_plan')
                self.assertEqual(state.stop_reason, engine.ledger.reason)
                self.assertEqual(adapter.generate.call_count, 1)
                event = state.events[-1]
                self.assertEqual((event['event'], event['stage'], event['summary']),
                                 ('planner_failure', stage, summary))
                self.assertEqual(event['exception_type'], 'ValueError' if location is None else 'ValidationError')
                self.assertIsNone(event['record_error'])
                self.assertNotIn(event['record_path'], paths)
                paths.add(event['record_path'])
                saved = json.loads((self.diagnostic_dir / Path(event['record_path']).name).read_text('utf-8'))
                self.assertEqual(saved['body'], text)
                self.assertTrue(saved['replay_exact'])
                self.assertFalse(saved['body_redacted'])
                self.assertEqual(saved['response_metadata']['finish_reason'], 'stop')
                self.assertEqual(saved['response_metadata']['usage'], reply.usage.model_dump())
                self.assertNotIn('Synthetic private request', json.dumps(saved))
                public = acceptance_record(state, engine.ledger)
                self.assertEqual(public['planner_diagnostics'], [event])
                self.assertNotIn('body', json.dumps(public))
                self.assertNotIn('Synthetic', json.dumps(public))
                if location is not None:
                    self.assertEqual(event['errors'][0]['loc'], location)
                    self.assertEqual(event['errors'][0]['type'], error_type)
                    self.assertTrue(event['errors'][0]['msg'])
                    # Replay the saved body offline, not an independently reconstructed fixture.
                    with self.assertRaises(ValidationError) as replay:
                        Plan.model_validate_json(saved['body'])
                    replay_errors = json.loads(json.dumps(replay.exception.errors(
                        include_input=False, include_context=False, include_url=False)))
                    self.assertEqual(saved['validation_errors'], replay_errors)
                    self.assertEqual(event['error_count'], len(replay_errors))
                    self.assertEqual(event['errors'], replay_errors[:3])
                    self.assertTrue(all(set(item) == {'loc', 'type', 'msg'} for item in replay_errors))
                else:
                    replay_engine, _ = self.engine([response(saved['body'])])
                    replay_state = replay_engine.plan(ResearchState(request='Synthetic replay'))
                    self.assertEqual(replay_state.events[-1]['summary'], 'prefilled_plan')

        for missing_message in (True, False):
            with self.subTest(missing_message=missing_message):
                reply = response('Synthetic unexpected protocol response')
                if missing_message:
                    reply.message = None
                else:
                    reply.message.tool_calls = [ToolCall(id='synthetic', name='lookup', arguments={})]
                engine, _ = self.engine([reply])
                state = engine.plan(ResearchState(request='Synthetic'))
                event = state.events[-1]
                self.assertEqual(state.status, 'invalid_plan')
                self.assertEqual((event['stage'], event['summary'], event['exception_type']),
                                 ('response_check', 'invalid_plan_response', 'ValueError'))
                self.assertEqual(event['response_issues'],
                                 ['missing_message' if missing_message else 'unexpected_tool_calls'])

        secret = 'synthetic-configured-private-key'
        engine, adapter = self.engine([response(json.dumps({'goal': 'Synthetic', 'tasks': [], secret: secret}))])
        adapter.config = SimpleNamespace(api_key=SecretStr(secret))
        state = engine.plan(ResearchState(request='Synthetic'))
        saved = json.loads((self.diagnostic_dir / Path(state.events[-1]['record_path']).name).read_text('utf-8'))
        self.assertNotIn(secret, json.dumps(saved))
        self.assertNotIn(secret, json.dumps(acceptance_record(state, engine.ledger)))
        self.assertTrue(saved['body_redacted'])
        self.assertFalse(saved['replay_exact'])
        secret_cases = [
            (json.dumps({'api_key': 'synthetic value with spaces', 'tasks': []}), 'synthetic value with spaces'),
            ('-----BEGIN ' + 'PRIVATE KEY-----\nsynthetic truncated PEM material', 'synthetic truncated PEM material'),
            ('{"password":"synthetic unfinished credential', 'synthetic unfinished credential'),
        ]
        for text, secret_text in secret_cases:
            with self.subTest(secret_text=secret_text):
                engine, _ = self.engine([response(text)])
                state = engine.plan(ResearchState(request='Synthetic'))
                saved = json.loads((self.diagnostic_dir / Path(state.events[-1]['record_path']).name).read_text('utf-8'))
                self.assertNotIn(secret_text, json.dumps(saved))
                self.assertNotIn(secret_text, json.dumps(acceptance_record(state, engine.ledger)))
                self.assertTrue(saved['body_redacted'])
                self.assertFalse(saved['replay_exact'])

        sdk_detail = 'Synthetic SDK detail with a private credential'
        engine, _ = self.engine([RuntimeError(sdk_detail)])
        state = engine.plan(ResearchState(request='Synthetic'))
        event = state.events[-1]
        saved = json.loads((self.diagnostic_dir / Path(event['record_path']).name).read_text('utf-8'))
        self.assertEqual((event['stage'], event['exception_type']), ('generation', 'RuntimeError'))
        self.assertNotIn(sdk_detail, json.dumps(saved))
        self.assertIsNone(saved['body'])

        engine, _ = self.engine([response('Synthetic invalid JSON')])
        with patch('pathlib.Path.open', side_effect=PermissionError('Synthetic private path')):
            state = engine.plan(ResearchState(request='Synthetic'))
        self.assertEqual(state.status, 'invalid_plan')
        self.assertEqual(state.stop_reason, engine.ledger.reason)
        self.assertIsNone(state.events[-1]['record_path'])
        self.assertEqual(state.events[-1]['record_error'],
                         {'exception_type': 'PermissionError', 'summary': 'planner_record_write_failed'})
        self.assertNotIn('Synthetic private path', json.dumps(acceptance_record(state, engine.ledger)))

    def test_planner_prompt_example_is_a_plan_instance(self):
        # Synthetic model echoes the embedded format example; this is not a live generation test.
        engine, adapter = self.engine([])

        def echo_example(messages, tools=None):
            prompt = messages[0].content
            example, _ = json.JSONDecoder().raw_decode(prompt.split('\nFormat example (format only):\n', 1)[1])
            self.assertEqual(set(example), {'goal', 'tasks'})
            text = json.dumps(example)
            PlanDraft.model_validate_json(text)
            Plan.model_validate_json(text)
            self.assertIn('for validation only, NOT an answer', prompt)
            self.assertNotIn(json.dumps(PlanDraft.model_json_schema()), prompt)
            self.assertNotIn('"$defs":', prompt)
            self.assertIn('Do not copy its goal, task content or task count', prompt)
            return response(text)

        adapter.generate.side_effect = echo_example
        state = engine.plan(ResearchState(request='Synthetic topic and user-defined scope'))
        self.assertEqual(state.status, 'awaiting_confirmation')
        self.assertEqual(state.plan.goal, 'Synthetic topic and user-defined scope')
        self.assertEqual(adapter.generate.call_count, 1)
        self.assertEqual(engine.ledger.models, 1)

    def test_budget_stops(self):
        for limits, reason in [(Limits(model_calls=0), 'model_budget'), (Limits(cost=0), 'cost_budget'), (Limits(tokens=0), 'token_budget')]:
            engine, adapter = self.engine([], limits)
            state = engine.plan(ResearchState(request='test'))
            self.assertEqual(state.status, reason)
            self.assertEqual(state.events[-1]['summary'], reason)
            adapter.generate.assert_not_called()
        for reply, limits, reason in [
            (response('Synthetic invalid JSON after token stop'), Limits(tokens=4), 'token_budget'),
            (ModelResponse(error=ModelError(category='api', exception_type='SyntheticProviderError'), latency_ms=0),
             Limits(), 'usage_unavailable'),
        ]:
            engine, adapter = self.engine([reply], limits)
            state = engine.plan(ResearchState(request='Synthetic'))
            self.assertEqual(state.status, reason)
            self.assertEqual(state.events[-1]['stage'], 'generation')
            self.assertEqual(state.events[-1]['summary'], reason)
            self.assertEqual(adapter.generate.call_count, 1)
            saved = json.loads((self.diagnostic_dir / Path(state.events[-1]['record_path']).name).read_text('utf-8'))
            self.assertEqual(saved['body'], reply.message.content if reply.message else None)
            self.assertEqual(saved['response_metadata']['adapter_error'],
                             reply.error.model_dump() if reply.error else None)
        engine, adapter = self.engine([response(json.dumps(PLAN))], Limits(model_calls=1))
        state = engine.plan(ResearchState(request='Synthetic'))
        engine.plan(state, 'Synthetic adjustment')
        self.assertEqual(state.status, 'model_budget')
        self.assertEqual(adapter.generate.call_count, 1)
        saved = json.loads((self.diagnostic_dir / Path(state.events[-1]['record_path']).name).read_text('utf-8'))
        self.assertIsNone(saved['body'])  # Never reuse the previous successful response.
        clock = Mock(side_effect=[0, 2])
        ledger = Ledger(Limits(seconds=1.0), clock)
        with self.assertRaisesRegex(RuntimeError, 'time_budget'):
            ledger.charge('model')
        adapter = Mock(return_value=None)
        adapter.generate.return_value = ModelResponse(message=Message(role='assistant', content='x'), latency_ms=0)
        ledger = Ledger()
        with self.assertRaisesRegex(RuntimeError, 'usage_unavailable'):
            BudgetedModel(adapter, ledger).generate([])

    def test_metadata_and_dedupe(self):
        oa = convert({'id':'https://openalex.org/W1','doi':'https://doi.org/10.1234/ABC','display_name':'Title'}, 'openalex')
        cr = convert({'DOI':'10.1234/abc','title':['Title']}, 'crossref')
        papers=[]
        merge(papers,oa); merge(papers,cr)
        self.assertEqual(len(papers),1)
        self.assertEqual(len(papers[0]['sources']),2)
        self.assertEqual(papers[0]['access_level'],'metadata')
        self.assertEqual(normalize_doi(' DOI:10.1234/ABC '),'10.1234/abc')
        with self.assertRaises(ValueError): normalize_doi('https://localhost/')

    def test_http_and_attempt_limits(self):
        seen=[]
        def handle(req):
            seen.append(req)
            if req.url.host == 'api.openalex.org':
                return httpx.Response(200,json={'results':[{'id':'https://openalex.org/W1','display_name':'Synthetic', 'doi':'10.1234/test'}]})
            return httpx.Response(404)
        ledger=Ledger(Limits(tool_calls=2))
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            api=Academic(ledger, [], client, {'OPENALEX_API_KEY':'synthetic','CROSSREF_MAILTO':'example@example.org'})
            self.assertEqual(len(api.search(Query(query='test'))),1)
            api.select(SelectPapers(paper_ids=['10.1234/test']))
            self.assertIsNone(api.lookup(DOI(doi='10.1234/test')))
            self.assertEqual(len(api.search(Query(query='test'))), 1)
            with self.assertRaises(RuntimeError): api.search(Query(query='new query'))
        self.assertEqual(len(seen),2)
        self.assertEqual(seen[0].headers['Authorization'],'Bearer synthetic')
        self.assertIn('mailto',seen[1].url.params)

    def test_http_failure_no_retry(self):
        for code in [302,429,500]:
            ledger=Ledger()
            with httpx.Client(transport=httpx.MockTransport(lambda r:httpx.Response(code))) as client:
                with self.assertRaisesRegex(RuntimeError,'academic_request_failed'):
                    Academic(ledger, [], client, {}).search(Query(query='x'))
            self.assertEqual(ledger.tools,1)

    def test_multiple_subtasks_use_one_ledger(self):
        plan = dict(PLAN, tasks=PLAN['tasks']*2)
        engine, adapter = self.engine([response(json.dumps(plan)), response('one'), response('two'), response('summary')])
        state = engine.plan(ResearchState(request='test'))
        engine.execute(state, True)
        self.assertEqual([t.status for t in state.plan.tasks], ['answered','answered'])
        self.assertEqual(engine.ledger.models, 3)
        self.assertEqual(engine.ledger.tokens, 12)

    def test_tool_trace_usage_and_real_metadata_completion(self):
        papers = []
        registry = ToolRegistry()
        def search(args):
            paper = {'title': 'Synthetic', 'doi': '10.1234/test', 'paper_id': '10.1234/test', 'selected': False,
                     'sources': [{'provider': 'openalex', 'record_id': 'W1'}]}
            papers.append(paper)
            return [paper]
        registry.register(ToolSpec('search_papers', 'search', Query, search))
        def select(args):
            papers[0]['selected'] = True
            return papers
        registry.register(ToolSpec('select_papers', 'select', SelectPapers, select))
        call = ModelResponse(message=Message(role='assistant', tool_calls=[
            ToolCall(id='1', name='search_papers', arguments={'query': 'synthetic'}),
            ToolCall(id='2', name='select_papers', arguments={'paper_ids': ['10.1234/test']})]),
            usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5), latency_ms=0)
        adapter = Mock()
        adapter.generate.side_effect = [response(json.dumps(PLAN)), call,
                                        response('found'), response('preliminary summary')]
        engine = Research(adapter, registry, Ledger(), papers)
        state = engine.plan(ResearchState(request='synthetic'))
        engine.execute(state, True)
        self.assertEqual(state.status, 'completed')
        task = state.plan.tasks[0]
        self.assertEqual([t['name'] for t in task.tool_trace], ['search_papers', 'select_papers'])
        self.assertEqual(task.tool_trace[0]['provider'], 'openalex')
        self.assertEqual(task.tool_trace[0]['result_count'], 1)
        self.assertEqual(len(task.tool_trace[0]['request_fingerprint']), 64)
        self.assertEqual([u['total_tokens'] for u in task.usage_history], [5, 4])
        self.assertEqual(task.stop_reason, 'answered')
        self.assertEqual(task.paper_count, 1)
        self.assertNotIn('Synthetic', json.dumps(task.tool_trace))
        record = json.dumps(acceptance_record(state, engine.ledger))
        self.assertNotIn('Synthetic', record)
        self.assertNotIn('preliminary summary', record)
        self.assertIn('openalex', record)

    def test_crossref_doi_mismatch_does_not_merge(self):
        papers = [convert({'id': 'https://openalex.org/W1',
                           'doi': '10.1234/right', 'display_name': 'Original'}, 'openalex')]
        with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200,
                json={'message': {'DOI': '10.1234/wrong', 'title': ['Wrong']}}))) as client:
            api = Academic(Ledger(), papers, client, {})
            api.select(SelectPapers(paper_ids=['10.1234/right']))
            with self.assertRaisesRegex(ValueError, 'doi_mismatch'):
                api.lookup(DOI(doi='https://doi.org/10.1234/right'))
        self.assertEqual(len(papers), 1)
        self.assertEqual(len(papers[0]['sources']), 1)

    def test_http_timeout_is_counted(self):
        def timeout(request):
            raise httpx.ReadTimeout('synthetic secret')
        ledger = Ledger()
        with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
            with self.assertRaisesRegex(RuntimeError, '^academic_request_failed$'):
                Academic(ledger, [], client, {}).search(Query(query='test'))
        self.assertEqual(ledger.tools, 1)

    def test_cli_dry_run(self):
        self.assertEqual(main(['test','--cost','0.1','--model-reserve','0.01','--tool-reserve','0.01']),2)
