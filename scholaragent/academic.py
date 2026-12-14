"""Read-only fixed-host metadata providers. No request at construction."""
import json
import hashlib
import os
import re
from time import perf_counter
from urllib.parse import quote
import httpx
from pydantic import Field
from scholaragent.model import StrictModel
from scholaragent.tools import ToolRegistry, ToolSpec, ToolRejected


def normalize_doi(value):
    value = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', value.strip(), flags=re.I).lower()
    if not re.fullmatch(r'10\.\d{4,9}/\S+', value):
        raise ValueError('invalid_doi')
    return value

class Query(StrictModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=10)

class DOI(StrictModel):
    doi: str = Field(min_length=1, max_length=500)


class SelectPapers(StrictModel):
    paper_ids: list[str] = Field(min_length=1, max_length=10)


def request_fingerprint(provider, operation, arguments):
    """Stable identifier without exposing the search text or credentials."""
    value = json.dumps([provider, operation, arguments], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def record_request_error(diagnostic, exc, phase):
    """Use exception types and fixed summaries; never serialize exception messages."""
    if diagnostic.get('exception_type'):
        return
    types, current = [], exc
    for _ in range(5):
        if current is None:
            break
        types.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    status = diagnostic.get('http_status')
    retryable = isinstance(exc, httpx.TransportError)
    if isinstance(exc, httpx.HTTPStatusError):
        summary = f'HTTP status {status}; request rejected'
        retryable = status in (408, 429) or (status is not None and status >= 500)
    elif isinstance(exc, httpx.TimeoutException):
        summary = 'HTTP operation timed out'
    elif isinstance(exc, httpx.ProxyError):
        summary = 'Proxy connection failed'
    elif isinstance(exc, httpx.ConnectError):
        summary = 'Connection or TLS setup failed'
    elif phase == 'json_decode':
        summary = 'Response is not valid JSON'
    elif phase == 'metadata_conversion':
        summary = 'Response metadata does not match the expected schema'
    elif phase == 'budget':
        summary = 'Operation stopped by the shared budget'
    elif phase == 'client_initialization':
        summary = 'HTTP client initialization failed; check local proxy/certificate configuration'
    elif phase == 'read':
        summary = 'Response reading failed or exceeded the size limit'
    else:
        summary = 'HTTP request failed'
    diagnostic.update(exception_type=type(exc).__name__, cause_types=types,
                      error_summary=summary, phase=phase, retryable=retryable)


def convert(record, provider):
    raw_doi = record.get('doi') if provider == 'openalex' else record.get('DOI')
    doi = normalize_doi(raw_doi) if raw_doi else None
    if provider == 'openalex':
        title = record.get('display_name') or ''
        authors = [a.get('author', {}).get('display_name', '') for a in record.get('authorships', [])]
        year, identifier = record.get('publication_year'), record['id']
    else:
        title = (record.get('title') or [''])[0]
        authors = [' '.join(filter(None, (a.get('given'), a.get('family')))) for a in record.get('author', [])]
        parts = record.get('published', {}).get('date-parts', [[]])
        year, identifier = (parts[0][0] if parts and parts[0] else None), record['DOI']
    return dict(title=title, authors=authors, year=year, doi=doi, access_level='metadata',
                paper_id=doi or provider + ':' + identifier, selected=False,
                verification={'status': 'unchecked'},
                sources=[dict(provider=provider, record_id=identifier, original_doi=raw_doi)],
                url='https://doi.org/'+quote(doi, safe='/') if doi else identifier)


def merge(papers, paper):
    for existing in papers:
        same = (paper['doi'] and existing['doi'] == paper['doi']) or any(s in existing['sources'] for s in paper['sources'])
        if same:
            for source in paper['sources']:
                if source not in existing['sources']:
                    existing['sources'].append(source)
            for key in ('title', 'authors', 'year', 'url'):
                if not existing.get(key) and paper.get(key):
                    existing[key] = paper[key]
            return existing
    papers.append(paper)
    return paper

class Academic:
    def __init__(self, ledger, papers, client=None, env=None):
        self.ledger, self.papers = ledger, papers
        self.client = client or httpx.Client(follow_redirects=False, timeout=15)
        self.env = os.environ if env is None else env
        # This provider instance belongs to one Run; no persistent/shared cache.
        self.search_cache = {}
        self.doi_cache = {}
        self.verification = {}
        self.events = []
        self.transient_errors = []

    def _event(self, name, provider, arguments, doi=None):
        event = dict(name=name, provider=provider,
                     request_fingerprint=request_fingerprint(provider, name, arguments),
                     normalized_doi=doi, cache_hit=False, result_count=0,
                     status='started', error=None)
        self.events.append(event)
        return event

    def _verification(self, doi, status, error=None):
        value = {'status': status}
        if error:
            value['error'] = error
        self.verification[doi] = value
        for paper in self.papers:
            if paper.get('doi') == doi:
                paper['verification'] = dict(value)

    def _failure(self, event, error, doi=None):
        reason = self.ledger.reason
        status = 'transient_error' if event.get('diagnostic', {}).get('retryable', False) else 'request_error'
        event.update(status='stopped' if reason else status, error=reason or error)
        if not reason:
            if status == 'transient_error':
                self.transient_errors.append(dict(event))
            if doi:
                self._verification(doi, status, error)

    def _check(self, event):
        try:
            self.ledger.check()
        except Exception:
            event.update(status='stopped', error=self.ledger.reason or 'budget_stopped')
            raise

    def request(self, provider, path, params, diagnostic=None):
        self.ledger.charge('tool')
        diagnostic = diagnostic if diagnostic is not None else {}
        headers = {'User-Agent': 'ScholarAgent/0.1'}
        if provider == 'openalex' and self.env.get('OPENALEX_API_KEY'):
            headers['Authorization'] = 'Bearer ' + self.env['OPENALEX_API_KEY']
        if provider == 'crossref':
            if self.env.get('CROSSREF_MAILTO'):
                params['mailto'] = self.env['CROSSREF_MAILTO']
            if self.env.get('CROSSREF_API_KEY'):
                headers['crossref-api-key'] = 'Bearer ' + self.env['CROSSREF_API_KEY']
        remaining = self.ledger.limits.seconds - (self.ledger.clock()-self.ledger.started)
        timeout = min(15, max(.001, remaining))
        singleton = provider == 'openalex' and path.startswith('/works/https://doi.org/')
        diagnostic.update(method='GET', host='api.'+provider+'.org',
                          endpoint=('/works/{doi_url}' if singleton else '/works') if provider == 'openalex' else '/works/{doi}',
                          per_page=params.get('per_page'), query_length=len(params.get('search', '')),
                          timeout_seconds=timeout, http_status=None, elapsed_ms=None,
                          exception_type=None, error_summary=None, response_bytes=0, retry_after_seconds=None)
        started = perf_counter()
        phase = 'connect'
        try:
            with self.client.stream('GET', 'https://api.'+provider+'.org'+path, params=params,
                                    headers=headers, timeout=timeout) as response:
                diagnostic['http_status'] = response.status_code
                retry_after = response.headers.get('Retry-After', '').strip()
                # Record only a bounded delta-seconds value, never arbitrary headers.
                if re.fullmatch(r'[0-9]{1,10}', retry_after):
                    diagnostic['retry_after_seconds'] = int(retry_after)
                phase = 'http_status'
                if response.status_code == 404 and (provider == 'crossref' or singleton):
                    return None
                response.raise_for_status()
                phase = 'read'
                data = bytearray()
                for chunk in response.iter_bytes():
                    self.ledger.check()
                    data.extend(chunk)
                    diagnostic['response_bytes'] = len(data)
                    if len(data) > 2_000_000:
                        raise ValueError('response_too_large')
                phase = 'json_decode'
                return json.loads(data)
        except Exception as exc:
            record_request_error(diagnostic, exc, phase)
            raise RuntimeError('academic_request_failed') from None
        finally:
            diagnostic['elapsed_ms'] = round((perf_counter()-started)*1000, 3)

    def search(self, args):
        query = ' '.join(args.query.split())
        # An exact DOI URL is an explicit identifier request, not a keyword query.
        doi_url = re.fullmatch(r'https://doi\.org/(10\.\d{4,9}/[^\s?#]+)', query, re.I)
        doi = normalize_doi(doi_url.group(1)) if doi_url else None
        if doi:
            query = 'https://doi.org/' + doi
        event = self._event('search_papers', 'openalex', {'query': query, 'limit': args.limit}, doi)
        event['retrieval_mode'] = 'doi_singleton' if doi else 'keyword'
        key = event['request_fingerprint']
        if not query:
            event.update(status='rejected', error='empty_query')
            raise ValueError('empty_query')
        self._check(event)
        if key in self.search_cache:
            result = self.search_cache[key]
            event.update(cache_hit=True, status='success' if result else 'not_found', result_count=len(result))
            if doi and not result:
                event['gap_reason'] = 'openalex_singleton_not_found'
            return result
        try:
            event['diagnostic'] = {}
            if doi:
                data = self.request('openalex', '/works/https://doi.org/'+quote(doi, safe='/'), {}, event['diagnostic'])
                if data is None:
                    records = []
                    event['gap_reason'] = 'openalex_singleton_not_found'
                elif isinstance(data, dict) and isinstance(data.get('id'), str):
                    records = [data]
                else:
                    raise ValueError('invalid_response')
            else:
                data = self.request('openalex', '/works', {'search': query, 'per_page': args.limit}, event['diagnostic'])
                if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                    raise ValueError('invalid_response')
                records = data['results'][:args.limit]
            # Validate the complete page before mutating the shared candidate list.
            converted = [convert(r, 'openalex') for r in records]
        except Exception as exc:
            record_request_error(event['diagnostic'], exc, 'budget' if self.ledger.reason else 'metadata_conversion')
            self._failure(event, 'academic_request_failed')
            raise RuntimeError('academic_request_failed') from None
        if doi and converted:
            if converted[0]['doi'] is None:
                # An arXiv/other version is not proof of the requested DOI identity.
                event.update(status='insufficient_metadata', gap_reason='response_doi_missing')
                return []
            if converted[0]['doi'] != doi:
                event.update(status='doi_mismatch', error='doi_mismatch')
                raise ValueError('doi_mismatch')
        result = [merge(self.papers, paper) for paper in converted]
        self.search_cache[key] = result
        event.update(status='success' if result else 'not_found', result_count=len(result))
        return result

    def select(self, args):
        ids = list(dict.fromkeys(args.paper_ids))
        event = self._event('select_papers', 'local', {'paper_ids': ids})
        self._check(event)
        by_id = {paper['paper_id']: paper for paper in self.papers}
        if any(paper_id not in by_id for paper_id in ids):
            event.update(status='rejected', error='unknown_candidate')
            raise ValueError('unknown_candidate')
        selected = [by_id[paper_id] for paper_id in ids]
        for paper in selected:
            paper['selected'] = True
        event.update(status='success', result_count=len(selected))
        return selected

    def lookup(self, args):
        try:
            doi = normalize_doi(args.doi)
        except ValueError:
            event = self._event('lookup_doi', 'crossref', {'invalid_doi': args.doi})
            event.update(status='rejected', error='invalid_doi')
            raise
        event = self._event('lookup_doi', 'crossref', {'doi': doi}, doi)
        self._check(event)
        if not any(paper.get('doi') == doi and paper.get('selected') for paper in self.papers):
            event.update(status='rejected', error='unselected_doi')
            raise ToolRejected('unselected_doi')
        if doi in self.doi_cache:
            result = self.doi_cache[doi]
            event.update(cache_hit=True, status='success' if result is not None else 'not_found',
                         result_count=int(result is not None))
            return result
        try:
            event['diagnostic'] = {}
            data = self.request('crossref', '/works/'+quote(doi, safe=''), {}, event['diagnostic'])
            paper = None if data is None else convert(data['message'], 'crossref')
        except Exception as exc:
            record_request_error(event['diagnostic'], exc, 'budget' if self.ledger.reason else 'metadata_conversion')
            self._failure(event, 'academic_request_failed', doi)
            raise RuntimeError('academic_request_failed') from None
        if paper is not None and paper['doi'] != doi:
            event.update(status='doi_mismatch', error='doi_mismatch')
            self._verification(doi, 'doi_mismatch', 'doi_mismatch')
            raise ValueError('doi_mismatch')
        result = None if paper is None else merge(self.papers, paper)
        self.doi_cache[doi] = result
        self._verification(doi, 'verified' if result is not None else 'not_found')
        event.update(status='success' if result is not None else 'not_found',
                     result_count=int(result is not None))
        return result

    def registry(self):
        registry = ToolRegistry()
        registry.register(ToolSpec('search_papers', 'Search OpenAlex metadata by keywords or retrieve one work by an exact https://doi.org/<DOI> URL; not full text evidence.', Query, self.search))
        registry.register(ToolSpec('select_papers', 'Select existing candidates by paper_id for later verification and summary. Select only entries relevant to the user scope.', SelectPapers, self.select))
        registry.register(ToolSpec('lookup_doi', 'Verify a selected candidate DOI with Crossref. Reuses prior success or explicit not-found in this Run.', DOI, self.lookup))
        return registry
