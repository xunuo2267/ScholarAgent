"""Real pypdf parsing with explicitly synthetic PDFs/embeddings; no network."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scholaragent.rag import PDFIndex, split_page


def make_pdf(path, texts):
    writer = PdfWriter()
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                             NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    for text in texts:
        page = writer.add_blank_page(600, 800)
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'):
            DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        stream.set_data(f'BT /F1 12 Tf 40 700 Td ({escaped}) Tj ET'.encode('ascii'))
        page[NameObject('/Contents')] = writer._add_object(stream)
    with path.open('wb') as output:
        writer.write(output)


class SyntheticEmbedder:
    fingerprint = 'synthetic-term-vector-v1'
    dimension = 3
    max_tokens = 16
    special_tokens = 2

    def token_offsets(self, text):
        return [(match.start(), match.end()) for match in re.finditer(r'\S+', text)]

    def token_count(self, text):
        return len(self.token_offsets(text)) + self.special_tokens

    def encode(self, texts):
        if any(self.token_count(text) > self.max_tokens for text in texts):
            raise ValueError('embedding_input_too_long_no_truncation')
        return np.array([[text.lower().count('photon'), text.lower().count('protein'), 0.01]
                         for text in texts], dtype=np.float32)


class RAGTests(unittest.TestCase):
    def setUp(self):
        blocker = patch('socket.socket.connect', side_effect=AssertionError('offline test'))
        blocker.start()
        self.addCleanup(blocker.stop)
        root = Path(__file__).resolve().parents[1] / 'logs'
        root.mkdir(exist_ok=True)
        temporary = TemporaryDirectory(prefix='synthetic_rag_', dir=root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.index = PDFIndex(self.root / 'index.sqlite', SyntheticEmbedder())
        self.addCleanup(self.index.close)

    def test_pdf_retrieval_persistence_filter_and_exact_locator(self):
        path = self.root / 'synthetic.pdf'
        make_pdf(path, ['Synthetic photon experiment.', 'Synthetic protein experiment.'])
        document = self.index.index_pdf(path, source_url='https://example.org/synthetic.pdf')
        self.assertEqual(document['pages'], 2)
        self.assertEqual(document['chunks'], 2)
        self.assertEqual(document['empty_pages'], [])
        self.assertFalse(document['reused'])
        reused = self.index.index_pdf(path, source_url='https://example.org/synthetic.pdf')
        self.assertTrue(reused['reused'])
        self.assertEqual(reused['document_id'], document['document_id'])
        result = self.index.retrieve('protein experiment', 1)[0]
        self.assertEqual(result['page'], 2)
        self.assertEqual(result['document_id'], document['document_id'])
        self.assertEqual(result['access_level'], 'full_text_excerpt')
        page_text = self.index.db.execute('SELECT text FROM pages WHERE document_id=? AND page=2',
                                          (result['document_id'],)).fetchone()[0]
        self.assertEqual(page_text[result['start']:result['end']], result['text'])
        location = self.index.validate_quote(result['chunk_id'], 'protein experiment')
        self.assertEqual(page_text[location['start']:location['end']], location['quote'])
        self.assertEqual(location['semantic_support'], 'not_assessed')
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual(self.index.retrieve('protein', document_ids=[]), [])
        self.assertEqual(self.index.retrieve('protein', document_ids=['missing']), [])
        self.assertEqual(self.index.retrieve('protein', document_ids=[document['document_id']])[0], result)
        with self.assertRaisesRegex(ValueError, 'quote_not_found'):
            self.index.validate_quote(result['chunk_id'], 'Invented quotation')
        with self.assertRaisesRegex(ValueError, 'quote_not_found'):
            self.index.validate_quote('invented-chunk-id', 'protein')
        other = PDFIndex(self.root / 'index.sqlite', SyntheticEmbedder())
        try:
            self.assertEqual(other.get_chunk(result['chunk_id'])['text'], result['text'])
        finally:
            other.close()

    def test_chunking_retains_tokens_and_never_silently_truncates(self):
        text = '  ' + ' '.join('SyntheticToken' + str(i) for i in range(95)) + '  '
        embedder = SyntheticEmbedder()
        chunks = split_page(text, embedder)
        self.assertGreater(len(chunks), 1)
        for start, end, chunk in chunks:
            self.assertEqual(chunk, text[start:end])
            self.assertLessEqual(embedder.token_count(chunk), embedder.max_tokens)
        covered = set()
        for _, _, chunk in chunks:
            covered.update(chunk.split())
        self.assertEqual(covered, set(text.split()))
        path = self.root / 'long.pdf'
        make_pdf(path, [text])
        self.assertEqual(self.index.index_pdf(path)['chunks'], len(chunks))
        with self.assertRaisesRegex(ValueError, 'too_long_no_truncation'):
            self.index.retrieve(text)

    def test_model_fingerprint_mismatch_rejected_without_replacing_index(self):
        embedder = SyntheticEmbedder()
        embedder.fingerprint = 'different-synthetic-vector-space'
        with self.assertRaisesRegex(ValueError, 'fingerprint_mismatch'):
            PDFIndex(self.root / 'index.sqlite', embedder)
        self.assertEqual(self.index.db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()[0],
                         self.index.fingerprint)

    def test_empty_pdf_and_metadata_conflicts_are_explicit(self):
        empty = self.root / 'empty.pdf'
        make_pdf(empty, [''])
        with self.assertRaisesRegex(ValueError, 'no_extractable_text'):
            self.index.index_pdf(empty)
        self.assertEqual(self.index.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
        path = self.root / 'synthetic.pdf'
        make_pdf(path, ['', 'Synthetic photon study'])
        result = self.index.index_pdf(path, doi='https://doi.org/10.1234/Synthetic')
        self.assertEqual(result['empty_pages'], [1])
        self.assertEqual(result['doi'], '10.1234/synthetic')
        self.assertEqual(result['metadata_binding'], 'user_supplied_not_verified')
        with self.assertRaisesRegex(ValueError, 'metadata_conflict'):
            self.index.index_pdf(path, doi='10.1234/different')
        with self.assertRaisesRegex(ValueError, 'invalid_source_url'):
            self.index.index_pdf(path, source_url='javascript:alert(1)')

    def test_bad_vectors_leave_no_partial_document(self):
        path = self.root / 'synthetic.pdf'
        make_pdf(path, ['Synthetic photon study'])
        with patch.object(self.index.embedder, 'encode', return_value=np.array([[np.nan, 1, 1]])):
            with self.assertRaisesRegex(ValueError, 'invalid_embedding_vectors'):
                self.index.index_pdf(path)
        self.assertEqual(self.index.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
        self.assertEqual(self.index.db.execute('SELECT count(*) FROM chunks').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
