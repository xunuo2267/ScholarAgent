"""One OpenAlex request with the production client path. No model, no retries."""
import argparse
import json
import os
from time import perf_counter

from scholaragent.academic import Academic, Query, record_request_error, request_fingerprint
from scholaragent.model import ToolCall
from scholaragent.research import Ledger, Limits
from scholaragent.tools import dispatch


def diagnose(query, client=None):
    ledger = Ledger(Limits(model_calls=0, tool_calls=1, tokens=1,
                           seconds=30.0, cost=0.02, tool_reserve=0.02))
    # Same client defaults, anonymous auth, request conversion and timeout as research_cli.
    academic = None
    started = perf_counter()
    events = []
    payload = {'error': 'diagnostic_failed'}
    try:
        academic = Academic(ledger, [], client=client, env={})
        observation, attempted = dispatch(
            ToolCall(id='openalex-diagnostic', name='search_papers', arguments=query.model_dump()),
            academic.registry(), set(), 1, {'search_papers'})
        ledger.actions = int(attempted)
        payload = json.loads(observation.content)
        events = academic.events
    except Exception as exc:
        diagnostic = {'http_status': None, 'elapsed_ms': round((perf_counter()-started)*1000, 3)}
        record_request_error(diagnostic, exc, 'client_initialization' if academic is None else 'diagnostic')
        events = [{'name': 'search_papers', 'provider': 'openalex', 'status': 'request_error',
                   'request_fingerprint': request_fingerprint('openalex', 'search_papers',
                       {'query': ' '.join(query.query.split()), 'limit': query.limit}),
                   'diagnostic': diagnostic}]
    finally:
        if client is None and academic is not None:
            academic.client.close()
    return {
            'mode': 'single_openalex_diagnostic',
            'diagnostic_kind': 'new_request_not_historical_reproduction',
            'request_parameters': query.model_dump(),
            'outcome': 'request_failed' if 'error' in payload else 'request_succeeded',
            'tool_error': payload.get('error'),
            'events': events,
            'resources': ledger.snapshot(),
            'client_config': {'authentication': 'anonymous', 'follow_redirects': False,
                              'trust_env': True, 'automatic_retries': 0},
            'environment_present': {name: bool(os.environ.get(name)) for name in
                ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'SSL_CERT_FILE', 'SSL_CERT_DIR')},
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--query', help='Query for this NEW diagnostic (printed in diagnostic output)')
    parser.add_argument('--limit', type=int, help='Result limit for this NEW diagnostic, from 1 to 10')
    args = parser.parse_args(argv)
    if not args.execute:
        print('NOT_RUN: no requests. Supply new diagnostic query/limit and --execute.')
        return 2
    query_text = args.query if args.query is not None else input('本次新诊断的 query（将输出到日志）：')
    limit_text = args.limit if args.limit is not None else input('本次新诊断的 limit（1–10）：')
    try:
        query = Query(query=query_text, limit=int(limit_text))
        if not query.query.strip():
            raise ValueError('empty query')
    except (TypeError, ValueError):
        parser.error('Provide a nonempty query and a limit from 1 to 10; no request sent.')
    result = diagnose(query)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['outcome'] == 'request_succeeded' else 2


if __name__ == '__main__':
    raise SystemExit(main())
