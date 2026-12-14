"""Academic MCP stdio transport; real SDK, one bounded Run, no implicit network."""
import argparse
import asyncio
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
from time import sleep
from urllib.parse import unquote

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import Field, ValidationError

from scholaragent.academic import Academic, DOI, Query, SelectPapers
from scholaragent.model import StrictModel
from scholaragent.research import Ledger, Limits
from scholaragent.tools import ToolRegistry, ToolSpec, ToolRejected


ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = {'search_papers': Query, 'select_papers': SelectPapers, 'lookup_doi': DOI}
GRANT_KEY = 'scholaragent_budget'


class BudgetGrant(StrictModel):
    """Controller-only metadata, never part of a model-visible tool schema."""
    http_attempts: int = Field(ge=0, le=1)
    cost: float = Field(ge=0, le=200, allow_inf_nan=False)
    seconds: float = Field(gt=0, le=3600, allow_inf_nan=False)
    tool_reserve: float = Field(ge=0, le=200, allow_inf_nan=False)


class FixtureMismatch(ValueError):
    """Offline capture cannot satisfy this request; never a remote not-found."""


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def _public_projection(data, provider, limit=10):
    """Only fields consumed by Academic.convert; no invented missing values."""
    def fields(record, names):
        if not isinstance(record, dict):
            raise ValueError('unprojectable_response')
        return {name: record[name] for name in names if name in record}

    if provider == 'openalex':
        if data is None:  # Singleton 404; the body was intentionally not read.
            return None
        if not isinstance(data, dict):
            raise ValueError('unprojectable_response')
        singleton = 'results' not in data and isinstance(data.get('id'), str)
        records = [data] if singleton else data.get('results')
        if not isinstance(records, list):
            raise ValueError('unprojectable_response')
        works = []
        for source in records[:limit]:
            work = fields(source, ('id', 'doi', 'display_name', 'publication_year'))
            if 'authorships' in source:
                work['authorships'] = [({'author': fields(author['author'], ('display_name',))}
                                       if 'author' in author else {}) for author in source['authorships']]
            works.append(work)
        return works[0] if singleton else {'results': works}
    if data is None:  # Crossref 404: body was intentionally not read by Academic.
        return None
    source = data['message']
    work = fields(source, ('DOI', 'title'))
    if 'author' in source:
        work['author'] = [fields(author, ('given', 'family')) for author in source['author']]
    if 'published' in source:
        work['published'] = fields(source['published'], ('date-parts',))
    return {'message': work}


class PublicCaptureAcademic(Academic):
    """Opt-in observer of anonymous requests; never changes provider return data."""
    def __init__(self, ledger, papers, client):
        super().__init__(ledger, papers, client=client, env={})
        self.responses = []

    def request(self, provider, path, params, diagnostic=None):
        diagnostic = diagnostic if diagnostic is not None else {}
        before = self.ledger.tools
        record = {'provider': provider, 'capture_kind': 'public_response_projection',
                  'captured_at': datetime.now(timezone.utc).isoformat(),
                  'request': {'method': 'GET', 'path': unquote(path),
                              'params': {key: str(value) for key, value in params.items()}},
                  'replayable': False}
        try:
            data = super().request(provider, path, params, diagnostic)
        except Exception:
            if self.ledger.tools > before:
                status = diagnostic.get('http_status')
                record.update(status=status, json=None, exception_type=diagnostic.get('exception_type'),
                              retry_after_seconds=diagnostic.get('retry_after_seconds'),
                              replayable=isinstance(status, int) and status >= 300)
                self.responses.append(record)
            raise
        try:
            projection = _public_projection(data, provider, int(params.get('per_page', 10)))
            record.update(status=diagnostic.get('http_status'), json=projection, replayable=True,
                          response_json_sha256=_json_hash(data) if data is not None else None,
                          projection_sha256=_json_hash(projection))
            # Serializing now prevents later merge/selection/cache mutation of evidence.
            self.responses.append(json.loads(json.dumps(record, ensure_ascii=False)))
        except Exception:
            record.update(status=diagnostic.get('http_status'), json=None,
                          capture_error='response_projection_unavailable')
            self.responses.append(record)
        return data


def fixture_client(path):
    """Explicit response queue; captured projections must match exact request data."""
    records = json.loads(Path(path).read_text('utf-8'))['responses']
    if any(record.get('replayable') is False for record in records):
        raise ValueError('fixture_contains_unreplayable_capture')
    if any('projection_sha256' in record and _json_hash(record.get('json')) != record['projection_sha256']
           for record in records):
        raise ValueError('fixture_projection_hash_mismatch')
    position = 0

    def handle(request):
        nonlocal position
        if position >= len(records):
            raise FixtureMismatch('fixture_exhausted')
        record = records[position]
        if request.url.host != 'api.' + record['provider'] + '.org':
            raise FixtureMismatch('fixture_provider_mismatch')
        if 'doi' in record and unquote(request.url.path[len('/works/'):]) != record['doi']:
            raise FixtureMismatch('fixture_doi_mismatch')
        expected = record.get('request')
        if record.get('capture_kind') == 'public_response_projection' and not isinstance(expected, dict):
            raise FixtureMismatch('fixture_missing_request')
        if expected is not None:
            actual = {'method': request.method, 'path': request.url.path, 'params': dict(request.url.params)}
            if actual != expected or len(request.url.params.multi_items()) != len(expected['params']):
                raise FixtureMismatch('fixture_request_mismatch')
        position += 1
        if record.get('delay_seconds'):
            sleep(min(2.0, max(0.0, float(record['delay_seconds']))))
        seconds = record.get('retry_after_seconds')
        headers = {'Retry-After': str(seconds)} if type(seconds) is int and 0 <= seconds <= 9_999_999_999 else {}
        return httpx.Response(record.get('status', 200), json=record.get('json'), headers=headers)

    return httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=False)


async def serve(*, allow_network=False, fixture=None, capture_public=False):
    """Serve only local Academic tools; every call needs a private budget grant."""
    if allow_network and fixture:
        raise ValueError('choose_network_or_fixture')
    if capture_public and not allow_network:
        raise ValueError('public_capture_requires_network_mode')
    if fixture:
        client = fixture_client(fixture)
    elif allow_network:
        client = httpx.Client(follow_redirects=False, timeout=15)
    else:
        def denied(request):
            raise httpx.ConnectError('network_not_authorized')
        client = httpx.Client(transport=httpx.MockTransport(denied))
    academic = (PublicCaptureAcademic(Ledger(), [], client) if capture_public else
                Academic(Ledger(), [], client=client, env={}))
    registry = academic.registry()
    server = Server('scholaragent-academic')

    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=spec['function']['name'], description=spec['function']['description'],
                           inputSchema=spec['function']['parameters']) for spec in registry.schemas()]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        before = len(academic.events)
        capture_start = len(academic.responses) if capture_public else 0
        attempts = 0
        error, result, reason = None, None, ''
        try:
            if name not in PARAMETERS:
                raise ValueError('unknown_tool')
            meta = server.request_context.meta
            data = meta.model_dump() if meta else {}
            grant = BudgetGrant.model_validate(data.get(GRANT_KEY), strict=True)
            args = PARAMETERS[name].model_validate(arguments, strict=True, extra='forbid')
            if not allow_network and not fixture and name != 'select_papers':
                error = 'network_not_authorized'
            else:
                # Cache and selected state survive; only this call's grant is replaced.
                ledger = Ledger(Limits(model_calls=0, tool_calls=grant.http_attempts,
                                      seconds=grant.seconds, cost=grant.cost,
                                      tool_reserve=grant.tool_reserve))
                academic.ledger = ledger
                try:
                    result = registry.get(name).handler(args)
                finally:
                    attempts, reason = ledger.tools, ledger.reason
        except ValidationError:
            error = 'invalid_arguments_or_budget'
        except ToolRejected as exc:
            error = exc.code
        except Exception:
            error = reason or 'academic_tool_failed'
        payload = {'ok': error is None, 'result': result, 'error': error, 'stop_reason': reason,
                   'http_attempts': attempts, 'papers': academic.papers,
                   'verification': academic.verification, 'events': academic.events[before:],
                   'responses': academic.responses[capture_start:] if capture_public else [],
                   'mode': 'fixture' if fixture else 'live' if allow_network else 'network_disabled'}
        return types.CallToolResult(isError=error is not None, structuredContent=payload,
                                    content=[types.TextContent(type='text', text=json.dumps(payload, ensure_ascii=False))])

    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        client.close()


class MCPAcademic:
    """Synchronous Registry bridge backed by a long-lived real MCP stdio session.

    The parent Ledger reserves a maximum of one HTTP attempt before each RPC.
    Only an acknowledged zero-attempt result refunds that reservation. Unknown
    transport outcomes stop the Run, retaining the reservation without retry.
    """
    def __init__(self, ledger, papers, *, fixture=None, allow_network=False, capture_public=False,
                 startup_timeout=15.0):
        if allow_network and fixture:
            raise ValueError('choose_network_or_fixture')
        if capture_public and not allow_network:
            raise ValueError('public_capture_requires_network_mode')
        self.ledger, self.papers = ledger, papers
        self.verification, self.events, self.transport_events = {}, [], []
        self.responses = []
        self._queue, self._ready = Queue(), Future()
        self._closed = False
        self._loop = self._task = self._inflight = None
        self._startup_timeout = startup_timeout
        args = ['-m', 'scholaragent.academic_mcp', '--server']
        if fixture:
            args.extend(['--fixture', str(Path(fixture).resolve())])
        if allow_network:
            args.append('--allow-network')
        if capture_public:
            args.append('--capture-public')
        # MCP's platform defaults plus these explicit operational settings;
        # never forward Qwen/OpenAlex/Crossref API keys.
        env = {'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1'}
        if allow_network:
            for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'SSL_CERT_FILE', 'SSL_CERT_DIR'):
                if key in os.environ:
                    env[key] = os.environ[key]
        self._parameters = StdioServerParameters(command=sys.executable, args=args, env=env, cwd=ROOT)
        self._thread = Thread(target=self._thread_main, name='scholaragent-mcp', daemon=True)
        self._thread.start()
        try:
            self.discovered_tools = self._ready.result(timeout=startup_timeout)
        except Exception:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=startup_timeout + 2)
            raise RuntimeError('mcp_initialization_failed') from None

    async def _session(self):
        self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
        # Raw SDK stderr may contain operational paths; expose only typed summaries.
        with open(os.devnull, 'w', encoding='utf-8') as errors:
            async with stdio_client(self._parameters, errlog=errors) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=self._startup_timeout)) as session:
                    await session.initialize()
                    discovered = await session.list_tools()
                    tools = {tool.name: tool for tool in discovered.tools}
                    if set(tools) != set(PARAMETERS):
                        raise ValueError('mcp_discovery_mismatch')
                    for name, parameters in PARAMETERS.items():
                        if tools[name].inputSchema != parameters.model_json_schema():
                            raise ValueError('mcp_schema_mismatch')
                    self._ready.set_result([tool.model_dump() for tool in discovered.tools])
                    self.transport_events.append({'event': 'mcp_tools_discovered', 'tools': sorted(tools)})
                    while True:
                        item = await asyncio.to_thread(self._queue.get)
                        if item is None:
                            break
                        name, arguments, grant, future = item
                        try:
                            result = await session.call_tool(name, arguments, meta={GRANT_KEY: grant},
                                read_timeout_seconds=timedelta(seconds=grant['seconds']))
                            if not isinstance(result.structuredContent, dict):
                                raise ValueError('mcp_missing_structured_result')
                            future.set_result(result.structuredContent)
                        except Exception as exc:
                            future.set_exception(RuntimeError(type(exc).__name__))
                            break

    def _thread_main(self):
        try:
            asyncio.run(self._session())
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._ready.done():
                self._ready.set_exception(RuntimeError(type(exc).__name__))
        finally:
            if self._inflight is not None and not self._inflight.done():
                self._inflight.set_exception(RuntimeError('mcp_session_closed'))

    def call(self, name, arguments):
        if self._closed or not self._thread.is_alive():
            raise RuntimeError('mcp_closed')
        if name not in PARAMETERS:
            raise ValueError('unknown_tool')
        args = PARAMETERS[name].model_validate(arguments, strict=True, extra='forbid')
        self.ledger.check()
        limits = self.ledger.limits
        remaining_count = max(0, limits.tool_calls - self.ledger.tools)
        remaining_cost = max(0.0, limits.cost - self.ledger.reserved)
        seconds = min(3600.0, limits.seconds - (self.ledger.clock() - self.ledger.started))
        reserved = name != 'select_papers' and remaining_count > 0 and remaining_cost + 1e-12 >= limits.tool_reserve
        grant = BudgetGrant(http_attempts=min(1, remaining_count) if name != 'select_papers' else 0,
                            cost=min(200.0, remaining_cost), seconds=max(.001, seconds),
                            tool_reserve=limits.tool_reserve).model_dump()
        if reserved:
            self.ledger.charge('tool')
        future = Future()
        self._inflight = future
        self._queue.put((name, args.model_dump(), grant, future))
        try:
            result = future.result(timeout=seconds + 2)
            attempts = result['http_attempts']
            if type(attempts) is not int or attempts not in (0, 1) or (attempts and not reserved):
                raise ValueError('mcp_accounting_mismatch')
        except Exception as exc:
            self.ledger.reason = self.ledger.reason or 'mcp_transport_error'
            self.transport_events.append({'event': 'mcp_call_failed', 'tool': name,
                                          'exception_type': type(exc).__name__, 'reservation_retained': reserved})
            self.close()
            raise RuntimeError('mcp_transport_error') from None
        if reserved and attempts == 0:
            self.ledger.tools -= 1
            self.ledger.reserved = max(0.0, self.ledger.reserved - limits.tool_reserve)
        self.papers[:] = result['papers']
        self.verification.clear()
        self.verification.update(result['verification'])
        self.events.extend(result['events'])
        self.responses.extend(result.get('responses', []))
        self.transport_events.append({'event': 'mcp_call', 'tool': name, 'http_attempts': attempts,
                                      'ok': result['ok'], 'mode': result['mode']})
        if result['stop_reason']:
            self.ledger.reason = result['stop_reason']
        self.ledger.check()
        if not result['ok']:
            if result['error'] == 'unselected_doi':
                raise ToolRejected('unselected_doi')
            raise RuntimeError(result['error'])
        return result['result']

    def registry(self):
        registry = ToolRegistry()
        for tool in self.discovered_tools:
            name = tool['name']
            registry.register(ToolSpec(name, tool['description'], PARAMETERS[name],
                                       lambda args, name=name: self.call(name, args.model_dump())))
        return registry

    def close(self):
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            if self._inflight is not None and not self._inflight.done() and self._loop is not None:
                self._loop.call_soon_threadsafe(self._task.cancel)
            self._thread.join(timeout=self._startup_timeout + 5)
            if self._thread.is_alive():
                self.transport_events.append({'event': 'mcp_close_incomplete'})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='ScholarAgent read-only Academic MCP stdio server')
    parser.add_argument('--server', action='store_true', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--allow-network', action='store_true')
    mode.add_argument('--fixture', type=Path, help='Explicit offline synthetic HTTP response queue')
    parser.add_argument('--capture-public', action='store_true', help='Project anonymous public response fields for offline replay')
    args = parser.parse_args(argv)
    if args.capture_public and not args.allow_network:
        parser.error('--capture-public requires --allow-network')
    asyncio.run(serve(allow_network=args.allow_network, fixture=args.fixture, capture_public=args.capture_public))


if __name__ == '__main__':
    main()
