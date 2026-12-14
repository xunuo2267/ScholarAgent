"""Local text-PDF retrieval with immutable page locators and a fingerprinted vector index.

This module does not download models, fetch documents, or send text to any API.
Similarity and exact quote matching do not establish that a scientific claim is true.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Protocol
from urllib.parse import urlsplit

import numpy as np
from pypdf import PdfReader

from scholaragent.academic import normalize_doi


MODEL_SHA256 = '98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'
MODEL_REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class Embedder(Protocol):
    fingerprint: str
    dimension: int
    max_tokens: int
    special_tokens: int

    def token_offsets(self, text: str) -> list[tuple[int, int]]: ...
    def token_count(self, text: str) -> int: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbedder:
    """Pinned multilingual MiniLM ONNX, attention-mask mean pooling, CPU only."""

    def __init__(self, model_dir: str | Path, threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(model_dir).resolve(strict=True)
        model = root / 'onnx' / 'model_quint8_avx2.onnx'
        if file_hash(model) != MODEL_SHA256:
            raise ValueError('embedding_model_hash_mismatch')
        config = json.loads((root / 'config.json').read_text('utf-8'))
        sentence = json.loads((root / 'sentence_bert_config.json').read_text('utf-8'))
        self.dimension = int(config['hidden_size'])
        self.max_tokens = min(int(config['max_position_embeddings']), int(sentence['max_seq_length']))
        if self.dimension != 384 or not 8 <= self.max_tokens <= 512 or not 1 <= threads <= 16:
            raise ValueError('unsupported_embedding_configuration')
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.special_tokens = self.tokenizer.num_special_tokens_to_add(False)
        self.pad_id = self.tokenizer.token_to_id('<pad>')
        if self.pad_id is None:
            raise ValueError('embedding_pad_token_missing')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        spec = {'model_sha256': MODEL_SHA256, 'revision': MODEL_REVISION,
                'tokenizer_sha256': file_hash(root / 'tokenizer.json'),
                'config_sha256': file_hash(root / 'config.json'),
                'sentence_config_sha256': file_hash(root / 'sentence_bert_config.json'),
                'pooling': 'attention_mask_mean', 'normalize': 'l2', 'dimension': self.dimension,
                'max_tokens': self.max_tokens, 'truncation': False}
        self.fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tokenizer.encode(text, add_special_tokens=False).offsets

    def token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), 16):
            encoded = self.tokenizer.encode_batch(texts[start:start + 16])
            if any(len(item.ids) > self.max_tokens for item in encoded):
                raise ValueError('embedding_input_too_long_no_truncation')
            width = max(len(item.ids) for item in encoded)
            ids = np.full((len(encoded), width), self.pad_id, dtype=np.int64)
            masks, types = np.zeros_like(ids), np.zeros_like(ids)
            for row, item in enumerate(encoded):
                ids[row, :len(item.ids)] = item.ids
                masks[row, :len(item.ids)] = item.attention_mask
                types[row, :len(item.ids)] = item.type_ids
            inputs = {'input_ids': ids, 'attention_mask': masks, 'token_type_ids': types}
            names = {item.name for item in self.session.get_inputs()}
            hidden = self.session.run(None, {name: value for name, value in inputs.items() if name in names})[0]
            mask = masks[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            batches.append(_normalize(pooled, self.dimension))
        return np.vstack(batches)


def _normalize(vectors: np.ndarray, dimension: int) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dimension or not np.isfinite(vectors).all():
        raise ValueError('invalid_embedding_vectors')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('zero_embedding_vector')
    return vectors / norms


def split_page(text: str, embedder: Embedder) -> list[tuple[int, int, str]]:
    """Token windows retain exact character slices of the extracted physical page."""
    offsets = embedder.token_offsets(text)
    capacity = embedder.max_tokens - embedder.special_tokens
    if capacity < 2:
        raise ValueError('invalid_embedding_token_capacity')
    overlap = min(16, capacity // 4)
    chunks, begin = [], 0
    while begin < len(offsets):
        stop = min(begin + capacity, len(offsets))
        start_char = offsets[begin][0]
        end_char = offsets[stop - 1][1]
        # Retokenizing a substring can differ at boundaries. Shrink rather than truncate.
        while stop > begin and embedder.token_count(text[start_char:end_char]) > embedder.max_tokens:
            stop -= 1
            end_char = offsets[stop - 1][1] if stop > begin else start_char
        if stop == begin:
            raise ValueError('unencodable_pdf_token')
        content = text[start_char:end_char]
        if content.strip():
            chunks.append((start_char, end_char, content))
        if stop == len(offsets):
            break
        begin = max(begin + 1, stop - overlap)
    return chunks


class PDFIndex:
    """Small local SQLite + NumPy exact cosine index, one vector space per DB."""

    def __init__(self, db_path: str | Path, embedder: Embedder):
        self.embedder = embedder
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.fingerprint = hashlib.sha256(json.dumps({
            'embedder': embedder.fingerprint, 'dimension': embedder.dimension,
            'max_tokens': embedder.max_tokens, 'special_tokens': embedder.special_tokens,
            'chunker': 'physical_page_token_windows_v1', 'overlap_max_tokens': 16,
        }, sort_keys=True).encode()).hexdigest()
        try:
            self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            existing = self.db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
            if existing and existing['value'] != self.fingerprint:
                raise ValueError('index_fingerprint_mismatch_rebuild_required')
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('fingerprint', ?)", (self.fingerprint,))
                self.db.execute('''CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY, local_path TEXT NOT NULL, file_name TEXT NOT NULL,
                    source_url TEXT NOT NULL, doi TEXT, pages INTEGER NOT NULL, empty_pages TEXT NOT NULL)''')
                self.db.execute('''CREATE TABLE IF NOT EXISTS pages (
                    document_id TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY(document_id, page))''')
                self.db.execute('''CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page INTEGER NOT NULL,
                    start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL)''')
        except Exception:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def index_pdf(self, path: str | Path, source_url: str = '', doi: str | None = None) -> dict:
        path = Path(path).resolve(strict=True)
        if not path.is_file() or path.suffix.lower() != '.pdf' or path.stat().st_size > 50_000_000:
            raise ValueError('unsupported_pdf_file_or_size')
        if source_url:
            parsed = urlsplit(source_url)
            if parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.username or parsed.password:
                raise ValueError('invalid_source_url')
        doi = normalize_doi(doi) if doi else None
        document_id = file_hash(path)
        existing = self.db.execute('SELECT * FROM documents WHERE document_id=?', (document_id,)).fetchone()
        if existing:
            if existing['source_url'] != source_url or existing['doi'] != doi:
                raise ValueError('existing_document_metadata_conflict')
            return self._document_result(existing, reused=True)
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError('encrypted_pdf_not_supported')
        if not 1 <= len(reader.pages) <= 500:
            raise ValueError('pdf_page_limit')
        extracted, rows, empty_pages, chars = [], [], [], 0
        for page, pdf_page in enumerate(reader.pages, 1):
            text = pdf_page.extract_text() or ''
            chars += len(text)
            if chars > 2_000_000 or len(text) > 500_000:
                raise ValueError('pdf_extracted_text_limit')
            extracted.append((document_id, page, text))
            if not text.strip():
                empty_pages.append(page)
            for start, end, content in split_page(text, self.embedder):
                chunk_id = hashlib.sha256(f'{document_id}:{page}:{start}:{end}:{self.fingerprint}'.encode()).hexdigest()
                rows.append((chunk_id, document_id, page, start, end, content))
        if not rows:
            raise ValueError('pdf_has_no_extractable_text_ocr_not_implemented')
        current_count = self.db.execute('SELECT count(*) FROM chunks').fetchone()[0]
        if len(rows) + current_count > 20_000:
            raise ValueError('index_chunk_limit')
        vectors = _normalize(self.embedder.encode([row[-1] for row in rows]), self.embedder.dimension)
        if len(vectors) != len(rows):
            raise ValueError('embedding_row_count_mismatch')
        # Do not publish a mixed snapshot if the original changed during parsing.
        if file_hash(path) != document_id:
            raise ValueError('pdf_changed_during_indexing')
        with self.db:
            self.db.execute('INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)',
                            (document_id, str(path), path.name, source_url, doi, len(extracted), json.dumps(empty_pages)))
            self.db.executemany('INSERT INTO pages VALUES (?, ?, ?)', extracted)
            self.db.executemany('INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)',
                                [(*row, vector.astype('<f4').tobytes()) for row, vector in zip(rows, vectors)])
        return self._document_result(self.db.execute('SELECT * FROM documents WHERE document_id=?', (document_id,)).fetchone())

    def _document_result(self, row: sqlite3.Row, reused: bool = False) -> dict:
        return {'document_id': row['document_id'], 'file_sha256': row['document_id'],
                'file_name': row['file_name'], 'pages': row['pages'], 'empty_pages': json.loads(row['empty_pages']),
                'source_url': row['source_url'], 'doi': row['doi'], 'metadata_binding': 'user_supplied_not_verified',
                'chunks': self.db.execute('SELECT count(*) FROM chunks WHERE document_id=?', (row['document_id'],)).fetchone()[0],
                'index_fingerprint': self.fingerprint, 'reused': reused,
                'limitations': 'Text extraction only; physical page numbers; reading order/tables/OCR not verified.'}

    def _chunk_result(self, row: sqlite3.Row) -> dict:
        return {key: row[key] for key in ('chunk_id', 'document_id', 'page', 'start', 'end', 'text', 'source_url', 'doi')} | {
            'file_sha256': row['document_id'], 'access_level': 'full_text_excerpt',
            'metadata_binding': 'user_supplied_not_verified', 'locator_basis': 'physical_page_extracted_text_characters'}

    def retrieve(self, query: str, top_k: int = 5, document_ids: list[str] | None = None) -> list[dict]:
        if not isinstance(query, str) or not query.strip() or not 1 <= top_k <= 20:
            raise ValueError('invalid_retrieval_query_or_top_k')
        if document_ids is not None and not document_ids:
            return []
        sql = 'SELECT c.*, d.source_url, d.doi FROM chunks c JOIN documents d USING(document_id)'
        args = []
        if document_ids is not None:
            if len(document_ids) > 200:
                raise ValueError('document_filter_limit')
            sql += ' WHERE c.document_id IN (' + ','.join('?' for _ in document_ids) + ')'
            args = document_ids
        rows = self.db.execute(sql + ' ORDER BY c.chunk_id', args).fetchall()
        if not rows:
            return []
        query_vectors = _normalize(self.embedder.encode([query]), self.embedder.dimension)
        matrix = np.stack([np.frombuffer(row['vector'], dtype='<f4') for row in rows])
        matrix = _normalize(matrix, self.embedder.dimension)
        scores = matrix @ query_vectors[0]
        order = np.argsort(-scores, kind='stable')[:top_k]
        return [self._chunk_result(rows[int(i)]) | {'score': float(scores[i])} for i in order]

    def get_chunk(self, chunk_id: str) -> dict | None:
        row = self.db.execute('''SELECT c.*, d.source_url, d.doi FROM chunks c
                              JOIN documents d USING(document_id) WHERE chunk_id=?''', (chunk_id,)).fetchone()
        return self._chunk_result(row) if row else None

    def validate_quote(self, chunk_id: str, quote: str) -> dict:
        chunk = self.get_chunk(chunk_id)
        if not chunk or not isinstance(quote, str) or not quote.strip() or quote not in chunk['text']:
            raise ValueError('quote_not_found_in_cited_chunk')
        offset = chunk['text'].index(quote)
        return {key: chunk[key] for key in ('chunk_id', 'document_id', 'page', 'source_url', 'doi', 'file_sha256')} | {
            'start': chunk['start'] + offset, 'end': chunk['start'] + offset + len(quote),
            'quote': quote, 'quote_match': 'exact', 'semantic_support': 'not_assessed'}
