"""Local extractive PDF question answering; no model API, download or generated claims."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from scholaragent.rag import LocalEmbedder, PDFIndex, file_hash


ROOT = Path(__file__).resolve().parents[1]


def prepare_documents(manifest, index, root=ROOT, selected_slugs=None):
    """The manifest is a local allowlist, not proof of academic metadata verification."""
    root = Path(root).resolve()
    papers = manifest.get('papers', [])
    if not isinstance(papers, list) or not papers:
        raise ValueError('empty_pdf_manifest')
    by_slug = {paper['slug']: paper for paper in papers}
    if len(by_slug) != len(papers):
        raise ValueError('duplicate_manifest_slug')
    selected = list(dict.fromkeys(selected_slugs)) if selected_slugs is not None else list(by_slug)
    if any(slug not in by_slug for slug in selected):
        raise ValueError('unknown_selected_paper')
    prepared = []
    # Validate the complete selected file set before indexing any of its documents.
    for slug in selected:
        paper = by_slug[slug]
        path = (root / paper['path']).resolve()
        if (paper.get('status') not in ('downloaded', 'existing_local_file') or
                not path.is_relative_to(root / 'data' / 'demo') or not path.is_file()):
            raise ValueError('unapproved_manifest_pdf')
        if file_hash(path) != paper['sha256']:
            raise ValueError('manifest_pdf_hash_mismatch')
        prepared.append((paper, path))
    return [{**index.index_pdf(path, source_url=paper['source_url'], doi=paper.get('doi')),
             'title': paper['title'], 'slug': paper['slug'], 'selection_basis': 'local_manifest_allowlist'}
            for paper, path in prepared]


def sentence_spans(text):
    """Sentence-like spans within retrieved text; keep exact characters, including line breaks."""
    spans, start = [], 0
    for boundary in re.finditer(r'(?<=[.!?。！？])(?:\s+|$)', text):
        end = boundary.start()
        if text[start:end].strip():
            while start < end and text[start].isspace():
                start += 1
            spans.append((start, end))
        start = boundary.end()
    if text[start:].strip():
        while start < len(text) and text[start].isspace():
            start += 1
        spans.append((start, len(text.rstrip())))
    return spans


def extractive_answer(index, documents, question, top_k=5, answer_count=3, min_score=0.35):
    if not isinstance(question, str) or not question.strip() or not 1 <= answer_count <= 5 or not -1 <= min_score <= 1:
        raise ValueError('invalid_question_or_answer_limits')
    allowed = {document['document_id'] for document in documents}
    result = {'mode': 'local_extractive_qa', 'status': 'insufficient_evidence', 'answers': [],
              'selected_document_ids': sorted(allowed), 'retrieved_chunks': 0, 'sentence_candidates': 0,
              'selection_basis': 'local_manifest_allowlist_file_hash_verified',
              'metadata_verification': 'not_performed',
              'http_requests': 0, 'model_api_calls': 0, 'min_similarity': min_score,
              'similarity_threshold_is_not_calibrated': True,
              'limitations': '抽取式回答仅引用原文，不生成新结论；相似度不是事实可信度，未评估语义支持。'}
    if not allowed:
        return result
    hits = index.retrieve(question, top_k=top_k, document_ids=sorted(allowed))
    result['retrieved_chunks'] = len(hits)
    candidates = []
    for hit in hits:
        if hit['document_id'] not in allowed:
            raise ValueError('retrieval_outside_selected_documents')
        spans = sentence_spans(hit['text'])
        for number, (start, end) in enumerate(spans):
            sentence = hit['text'][start:end]
            if len(sentence.strip()) < 12 or index.embedder.token_count(sentence) > index.embedder.max_tokens:
                continue
            context_start = spans[max(0, number - 1)][0]
            context_end = spans[min(len(spans) - 1, number + 1)][1]
            candidates.append({'hit': hit, 'quote': sentence,
                               'context': hit['text'][context_start:context_end]})
    result['sentence_candidates'] = len(candidates)
    if not candidates:
        return result
    vectors = np.asarray(index.embedder.encode([question] + [c['quote'] for c in candidates]), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('invalid_sentence_embedding')
    vectors = vectors / norms
    scores = vectors[1:] @ vectors[0]
    titles = {document['document_id']: document['title'] for document in documents}
    for candidate_number in np.argsort(-scores, kind='stable'):
        candidate = candidates[int(candidate_number)]
        score = float(scores[candidate_number])
        if score < min_score:
            break
        citation = index.validate_quote(candidate['hit']['chunk_id'], candidate['quote'])
        context = index.validate_quote(candidate['hit']['chunk_id'], candidate['context'])
        if any(answer['document_id'] == citation['document_id'] and answer['page'] == citation['page']
               and max(answer['start'], citation['start']) < min(answer['end'], citation['end'])
               for answer in result['answers']):
            continue
        result['answers'].append({**citation, 'title': titles[citation['document_id']],
                                  'similarity': score, 'context': context['quote'],
                                  'context_start': context['start'], 'context_end': context['end']})
        if len(result['answers']) >= answer_count:
            break
    if result['answers']:
        result['status'] = 'answered_extractive'
    return result


def render_answer(result):
    lines = ['本地 PDF 抽取式问答（0 次模型 API）', result['limitations']]
    if not result['answers']:
        lines.append('证据不足：没有可返回的选中文献原文片段。')
    for number, answer in enumerate(result['answers'], 1):
        lines.extend([f"[{number}] {answer['title']}，物理页 {answer['page']}，字符 {answer['start']}–{answer['end']}",
                      '原文回答：' + answer['quote'], '邻近上下文：' + answer['context'],
                      f"来源：{answer['source_url']} | 文件 SHA-256：{answer['file_sha256']}",
                      f"片段：{answer['chunk_id']} | 句子相似度：{answer['similarity']:.3f}"])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--paper', action='append', help='Select manifest slug; repeat for several. Default all manifest papers.')
    parser.add_argument('--index', type=Path, default=Path('data/demo/local_qa.sqlite'))
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--answers', type=int, default=3)
    parser.add_argument('--min-score', type=float, default=0.35)
    parser.add_argument('--json', action='store_true', help='Emit local machine-readable answers including excerpts')
    args = parser.parse_args(argv)
    started = perf_counter()
    index = PDFIndex(args.index, LocalEmbedder(args.model_dir))
    try:
        manifest = json.loads(args.manifest.read_text('utf-8'))
        documents = prepare_documents(manifest, index, selected_slugs=args.paper)
        result = extractive_answer(index, documents, args.question, args.top_k, args.answers, args.min_score)
        result['elapsed_seconds'] = round(perf_counter() - started, 3)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render_answer(result))
        return 0 if result['answers'] else 2
    finally:
        index.close()


if __name__ == '__main__':
    raise SystemExit(main())
