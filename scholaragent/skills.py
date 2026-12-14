"""Small executable, lazy-loaded skills; no extra model loop or hidden HTTP calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from scholaragent.model import StrictModel
from scholaragent.tools import ToolRegistry, ToolSpec


SkillID = Literal['literature-review', 'technical-comparison']
SPEC_ROOT = Path(__file__).resolve().parent / 'skill_specs'
CATALOG = {
    'literature-review': 'Audit selected literature metadata, sources and verification gaps.',
    'technical-comparison': 'Retrieve a method-comparison evidence matrix from authorized PDFs.',
}


class LoadSkill(StrictModel):
    skill_id: SkillID


class RunSkill(LoadSkill):
    question: str = Field(default='', max_length=500)
    top_k: int = Field(default=1, ge=1, le=2)


class SkillSpec(LoadSkill):
    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=400)
    dimensions: list[str] = Field(default_factory=list, max_length=3)


def _fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


class SkillManager:
    """Runs bounded helpers selected by the caller; never treats retrieval as verified claims.

    The caller's ReAct/Dispatcher accounts for outer tool actions. Internal retrieval
    is local computation and checks the same Ledger before/after every operation.
    document_ids is an explicit read scope supplied by the application, not the model.
    """

    def __init__(self, ledger, papers: list[dict], rag=None, document_ids: list[str] | None = None):
        self.ledger, self.papers, self.rag = ledger, papers, rag
        ids = list(dict.fromkeys(document_ids or []))
        if len(ids) > 4 or any(not isinstance(item, str) or not item or len(item) > 128 for item in ids):
            raise ValueError('invalid_document_scope')
        self.document_ids = tuple(ids)
        self.events: list[dict] = []
        self.loaded: dict[str, dict] = {}
        self.results: dict[str, dict] = {}

    def discover(self) -> list[dict]:
        return [{'skill_id': key, 'description': value, 'loaded': key in self.loaded}
                for key, value in CATALOG.items()]

    def trigger(self, request: str, task_kind: str | None = None) -> list[str]:
        """Suggest skills without reading their instruction files or executing them."""
        text = request.casefold()
        matches = []
        triggers = {
            'literature-review': ('literature', 'paper', '文献', '论文', '综述'),
            'technical-comparison': ('compare', 'comparison', '对比', '比较', '区别'),
        }
        for skill_id, words in triggers.items():
            explicit = skill_id in text
            contextual = ((skill_id == 'literature-review' and task_kind in ('search', 'verify')) or
                          (skill_id == 'technical-comparison' and task_kind == 'compare'))
            if explicit or contextual or any(word in text for word in words):
                matches.append(skill_id)
                self.events.append({'event': 'skill_trigger', 'skill_id': skill_id,
                                    'reason': 'explicit' if explicit else 'task_context' if contextual else 'request_keyword',
                                    'request_fingerprint': _fingerprint(request)})
        return matches

    def load(self, skill_id: str) -> dict:
        args = LoadSkill(skill_id=skill_id)
        self.ledger.check()
        self.events.append({'event': 'skill_trigger', 'skill_id': args.skill_id, 'reason': 'explicit_load'})
        cached = args.skill_id in self.loaded
        if not cached:
            folder = SPEC_ROOT / args.skill_id
            spec = SkillSpec.model_validate_json((folder / 'manifest.json').read_text('utf-8'))
            if spec.skill_id != args.skill_id:
                raise ValueError('skill_manifest_mismatch')
            instructions = (folder / 'SKILL.md').read_text('utf-8')
            if not instructions.strip() or len(instructions) > 6000:
                raise ValueError('invalid_skill_instructions')
            self.loaded[args.skill_id] = {**spec.model_dump(), 'instructions': instructions,
                                         'spec_fingerprint': _fingerprint([spec.model_dump(), instructions])}
        value = self.loaded[args.skill_id]
        self.events.append({'event': 'skill_load', 'skill_id': args.skill_id,
                            'version': value['version'], 'spec_fingerprint': value['spec_fingerprint'], 'cached': cached})
        return dict(value)

    def execute(self, skill_id: str, question: str = '', top_k: int = 1) -> dict:
        args = RunSkill(skill_id=skill_id, question=question, top_k=top_k)
        self.ledger.check()
        if args.skill_id not in self.loaded:
            self.events.append({'event': 'skill_result', 'skill_id': args.skill_id, 'status': 'not_loaded'})
            return {'status': 'skill_not_loaded', 'skill_id': args.skill_id, 'next_action': 'load_skill'}
        self.events.append({'event': 'skill_execute', 'skill_id': args.skill_id,
                            'arguments_fingerprint': _fingerprint(args.model_dump())})
        try:
            result = (self._literature_review() if args.skill_id == 'literature-review'
                      else self._technical_comparison(args))
            self.ledger.check()
        except Exception as exc:
            self.events.append({'event': 'skill_result', 'skill_id': args.skill_id,
                                'status': 'stopped' if self.ledger.reason else 'error',
                                'stop_reason': self.ledger.reason or 'skill_execution_failed',
                                'exception_type': type(exc).__name__})
            raise
        result['skill_id'] = args.skill_id
        result['skill_version'] = self.loaded[args.skill_id]['version']
        self.results[args.skill_id] = result
        self.events.append({'event': 'skill_result', 'skill_id': args.skill_id, 'status': result['status'],
                            'result_count': len(result.get('papers', result.get('matrix', [])))})
        return result

    def _literature_review(self) -> dict:
        selected = [paper for paper in self.papers if paper.get('selected')]
        rows = []
        for paper in selected[:10]:
            self.ledger.check()
            gaps = [key for key in ('title', 'authors', 'doi', 'sources') if not paper.get(key)]
            verification = paper.get('verification', {}).get('status', 'unchecked')
            if verification != 'verified':
                gaps.append('doi_not_verified')
            rows.append({key: paper.get(key) for key in ('paper_id', 'title', 'authors', 'year', 'doi', 'url', 'sources')} |
                        {'verification': verification, 'metadata_gaps': gaps, 'access_level': 'metadata'})
        return {'status': 'metadata_ready' if rows else 'insufficient_evidence',
                'papers': rows, 'selected_count': len(selected), 'omitted_count': max(0, len(selected)-len(rows)),
                'limitation': 'Metadata review only; no full-text findings or semantic verification.'}

    def _technical_comparison(self, args: RunSkill) -> dict:
        if not self.rag or not self.document_ids or not args.question.strip():
            return {'status': 'insufficient_evidence', 'matrix': [],
                    'reason': 'requires_question_and_authorized_indexed_documents'}
        dimensions = self.loaded[args.skill_id]['dimensions']
        if not dimensions or any(not value.strip() or len(value) > 160 for value in dimensions):
            raise ValueError('invalid_skill_dimensions')
        matrix = []
        for dimension in dimensions:
            row = {'dimension': dimension, 'documents': []}
            for document_id in self.document_ids:
                self.ledger.check()
                query = args.question + '\n' + dimension
                event = {'event': 'skill_tool_invocation', 'skill_id': args.skill_id, 'tool': 'rag.retrieve',
                         'arguments_fingerprint': _fingerprint([query, args.top_k, document_id]),
                         'document_id': document_id, 'result_count': 0, 'status': 'started'}
                self.events.append(event)
                try:
                    hits = self.rag.retrieve(query, top_k=args.top_k, document_ids=[document_id])
                    self.ledger.check()
                    excerpts = []
                    for hit in hits[:args.top_k]:
                        if (hit.get('document_id') != document_id or not hit.get('chunk_id') or not hit.get('text')
                                or type(hit.get('page')) is not int or hit['page'] < 1
                                or type(hit.get('start')) is not int or type(hit.get('end')) is not int
                                or hit['start'] < 0 or hit['end'] - hit['start'] != len(hit['text'])):
                            raise ValueError('invalid_retrieval_provenance')
                        excerpts.append({key: hit.get(key) for key in
                                         ('chunk_id', 'document_id', 'page', 'start', 'end', 'text', 'source_url', 'doi',
                                          'file_sha256', 'access_level', 'metadata_binding', 'locator_basis')})
                except Exception as exc:
                    event.update(status='error', exception_type=type(exc).__name__)
                    raise
                event.update(result_count=len(excerpts), status='success')
                row['documents'].append({'document_id': document_id, 'excerpts': excerpts,
                                         'evidence_status': 'retrieved_excerpt' if excerpts else 'not_found'})
            matrix.append(row)
        complete = all(doc['excerpts'] for row in matrix for doc in row['documents'])
        return {'status': 'evidence_ready' if complete else 'partial', 'matrix': matrix,
                'limitation': 'Retrieved excerpts for method comparison; relevance and semantic support need review. '
                              'Do not infer superiority from incomparable experiments.'}

    def registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(ToolSpec('load_skill', 'Load approved skill instructions before execution. '
                                  'Available: literature-review, technical-comparison.', LoadSkill,
                                  lambda args: self.load(args.skill_id)))
        registry.register(ToolSpec('run_skill', 'Execute a loaded skill. literature-review audits selected metadata; '
                                  'technical-comparison retrieves source-located PDF excerpts for method dimensions. '
                                  'Use a short keyword question, not the full task; embedding token limits apply.', RunSkill,
                                  lambda args: self.execute(args.skill_id, args.question, args.top_k)))
        return registry
