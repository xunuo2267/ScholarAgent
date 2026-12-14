"""Fixed, model-free public metadata + real PDF demonstration. Default is offline replay."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import uuid4

from scholaragent.academic_mcp import MCPAcademic
from scholaragent.model import ToolCall
from scholaragent.rag import LocalEmbedder, PDFIndex
from scholaragent.research import Ledger, Limits
from scholaragent.showcase import (ROOT, bind_selected_pdfs, demo_manifest, matches_version,
                                   save_run)
from scholaragent.skills import SkillManager
from scholaragent.tools import dispatch


REPLAY = ROOT / 'workflow/evidence/showcase_public_metadata.json'
QUESTION = 'Compare reasoning traces and actions with devising a plan and carrying out subtasks.'


def invoke(ledger, registry, name, **args):
    ledger.check()
    call = ToolCall(id=uuid4().hex, name=name, arguments=args)
    response, attempted = dispatch(call, registry, set(), ledger.limits.tool_calls - ledger.actions)
    ledger.actions += int(attempted)
    payload = json.loads(response.content)
    if 'error' in payload:
        ledger.reason = ledger.reason or payload['error']
        raise RuntimeError(ledger.reason)
    return payload['result']


def select_versions(ledger, registry, manifest, by_doi):
    selected = []
    for item in manifest['papers']:
        query = 'https://doi.org/' + item['doi'] if by_doi else item['title']
        candidates = invoke(ledger, registry, 'search_papers', query=query, limit=3)
        matches = [paper for paper in candidates if matches_version(paper, item)]
        if len(matches) == 1:
            selected.append(matches[0]['paper_id'])
    if selected:
        papers = invoke(ledger, registry, 'select_papers', paper_ids=selected)
        for paper in papers:
            invoke(ledger, registry, 'lookup_doi', doi=paper['doi'])


# Narrow phrase patterns label the demo's comparison axes. No page, excerpt,
# document ID or paper-to-label assignment is prefilled. Abstain on missing text.
AXES = [
    (r'reasoning traces and [^.,]{0,80}?actions [^.,]{0,40}?interleaved manner', '交错生成推理轨迹和动作'),
    (r'devising a plan [^.,]{0,80}?smaller subtasks, and then [^.]{0,80}?according to the plan', '先制定计划并拆分子任务，再按计划执行'),
]


def compare_excerpts(index, documents, matrix):
    findings, gaps = [], []
    for document in documents:
        key = document['document_id']
        hits = [hit for row in matrix for entry in row['documents'] if entry['document_id'] == key
                for hit in entry['excerpts'] if hit['document_id'] == key]
        for pattern, label in AXES:
            for hit in hits:
                # Preserve the exact line breaks and hyphens for validate_quote.
                match = re.search(pattern.replace(' ', r'\s+'), hit['text'], re.I)
                if match:
                    citation = index.validate_quote(hit['chunk_id'], match.group())
                    if citation['document_id'] != key:
                        raise ValueError('citation_document_mismatch')
                    findings.append({'text': document['title'].split(':')[0] + ' · ' + label,
                                     'citations': [citation]})
                    break
        if not any(f['citations'][0]['document_id'] == key for f in findings):
            gaps.append('本次检索片段未命中方法描述，无法归纳 ' + document['title'])
    return {'findings': findings, 'gaps': gaps, 'citation_validation': 'exact_quote_and_source_location_only',
            'semantic_support': 'not_independently_verified', 'method': 'extractive_pattern_labels'}


def run_public(folder, embedder, manifest, refresh=False, by_doi=False):
    ledger = Ledger(Limits(model_calls=0, tool_calls=9, seconds=180, cost=0, tool_reserve=0))
    papers, documents, gaps = [], [], []
    result = {'mode': 'anonymous_public' if refresh else 'offline_public_replay',
              'report': {}, 'question': QUESTION, 'by_doi': by_doi,
              'started_utc': datetime.now(timezone.utc).isoformat()}
    academic = manager = index = None
    try:
        with MCPAcademic(ledger, papers, allow_network=refresh, capture_public=refresh,
                         fixture=None if refresh else REPLAY) as academic:
            select_versions(ledger, academic.registry(), manifest, by_doi)
        index = PDFIndex(folder / 'index.sqlite', embedder)
        documents, gaps = bind_selected_pdfs(papers, manifest, index, ROOT)
        if len(documents) != len(manifest['papers']):
            ledger.reason = 'insufficient_pdf_selection'
        else:
            manager = SkillManager(ledger, papers, rag=index, document_ids=[d['document_id'] for d in documents])
            registry = manager.registry()
            for skill_id in manager.trigger('Compare original papers'):
                invoke(ledger, registry, 'load_skill', skill_id=skill_id)
                invoke(ledger, registry, 'run_skill', skill_id=skill_id, question=QUESTION, top_k=2)
            matrix = manager.results['technical-comparison']['matrix']
            result['report'] = compare_excerpts(index, documents, matrix)
            ledger.check()
            ledger.reason = 'insufficient_evidence' if result['report']['gaps'] else 'extractive_report'
    except (KeyboardInterrupt, EOFError):
        ledger.reason = 'cancelled'
    except Exception as exc:
        ledger.reason = ledger.reason or 'showcase_error'
        result['exception_type'] = type(exc).__name__
    finally:
        if index:
            index.close()
    if manager:
        result.update(skill_events=manager.events, skill_results=manager.results)
    if refresh and academic:
        snapshot = {'kind': 'anonymous_public_metadata_projection', 'started_utc': result['started_utc'], 'by_doi': by_doi,
                    'responses': academic.responses}
        (folder / 'metadata.json').write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), 'utf-8')
    result['status'] = ledger.reason
    return save_run(folder, result, ledger, academic, papers, documents, gaps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Local MiniLM ONNX directory')
    parser.add_argument('--refresh-public', action='store_true', help='Anonymous GET, max 2 searches + 2 DOI lookups')
    parser.add_argument('--by-doi', action='store_true', help='Retrieve exact OpenAlex versions by DOI URL')
    args = parser.parse_args(argv)
    manifest = demo_manifest()
    embedder = LocalEmbedder(args.model_dir)
    if not args.refresh_public and not REPLAY.is_file():
        parser.error('Recorded public metadata snapshot missing. No network fallback.')
    folder = ROOT / 'data/runs' / uuid4().hex
    folder.mkdir(parents=True)
    by_doi = args.by_doi if args.refresh_public else json.loads(REPLAY.read_text('utf-8'))['by_doi']
    return run_public(folder, embedder, manifest, args.refresh_public, by_doi)


if __name__ == '__main__':
    raise SystemExit(main())
