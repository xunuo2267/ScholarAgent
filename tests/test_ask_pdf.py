"""Offline extractive-QA behavior on synthetic PDFs and synthetic embeddings."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.ask_pdf import extractive_answer, prepare_documents, render_answer, sentence_spans
from scholaragent.rag import PDFIndex
from test_rag import make_pdf, SyntheticEmbedder


class AskPDFTests(unittest.TestCase):
    def setUp(self):
        blocker = patch('socket.socket.connect', side_effect=AssertionError('offline test'))
        blocker.start()
        self.addCleanup(blocker.stop)
        logs = Path(__file__).resolve().parents[1] / 'logs'
        logs.mkdir(exist_ok=True)
        temporary = TemporaryDirectory(prefix='synthetic_qa_', dir=logs)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'data' / 'demo').mkdir(parents=True)
        self.index = PDFIndex(self.root / 'index.sqlite', SyntheticEmbedder())
        self.addCleanup(self.index.close)

    def paper(self, slug, text):
        path = self.root / 'data' / 'demo' / (slug + '.pdf')
        make_pdf(path, [text])
        return {'slug': slug, 'title': 'Synthetic ' + slug, 'path': path.relative_to(self.root).as_posix(),
                'source_url': 'https://example.org/' + slug, 'status': 'downloaded',
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_extractive_answer_uses_selected_hashes_and_exact_context(self):
        selected = self.paper('selected', 'A protein method is described. Protein evidence remains preliminary.')
        unselected = self.paper('unselected', 'A photon photon photon experiment is described.')
        manifest = {'papers': [selected, unselected]}
        prepare_documents(manifest, self.index, self.root)
        documents = prepare_documents(manifest, self.index, self.root, ['selected'])
        result = extractive_answer(self.index, documents, 'protein method', top_k=3, answer_count=1)
        self.assertEqual(result['status'], 'answered_extractive')
        self.assertEqual(result['selected_document_ids'], [selected['sha256']])
        self.assertEqual(result['model_api_calls'], 0)
        self.assertEqual(result['http_requests'], 0)
        self.assertEqual(result['metadata_verification'], 'not_performed')
        answer = result['answers'][0]
        self.assertEqual(answer['file_sha256'], selected['sha256'])
        self.assertEqual(answer['semantic_support'], 'not_assessed')
        page = self.index.db.execute('SELECT text FROM pages WHERE document_id=? AND page=?',
                                    (answer['document_id'], answer['page'])).fetchone()[0]
        self.assertEqual(page[answer['start']:answer['end']], answer['quote'])
        self.assertEqual(page[answer['context_start']:answer['context_end']], answer['context'])
        rendered = render_answer(result)
        self.assertIn('抽取式', rendered)
        self.assertIn('未评估语义支持', rendered)
        self.assertNotIn(str(self.root), rendered)

    def test_empty_and_low_similarity_abstain_without_fabricated_answer(self):
        result = extractive_answer(self.index, [], 'Synthetic question')
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['answers'], [])
        self.assertIn('证据不足', render_answer(result))
        paper = self.paper('photon', 'A photon photon experiment is described.')
        documents = prepare_documents({'papers': [paper]}, self.index, self.root)
        result = extractive_answer(self.index, documents, 'protein protein', min_score=0.95)
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['answers'], [])
        with self.assertRaisesRegex(ValueError, 'outside_selected'):
            with patch.object(self.index, 'retrieve', return_value=[{'document_id': 'not-selected'}]):
                extractive_answer(self.index, documents, 'Synthetic question')

    def test_manifest_rejects_changed_files_unknown_selection_and_path_escape(self):
        paper = self.paper('safe', 'Synthetic photon experiment.')
        with self.assertRaisesRegex(ValueError, 'unknown_selected'):
            prepare_documents({'papers': [paper]}, self.index, self.root, ['not-in-manifest'])
        with self.assertRaisesRegex(ValueError, 'hash_mismatch'):
            prepare_documents({'papers': [dict(paper, sha256='0' * 64)]}, self.index, self.root)
        with self.assertRaisesRegex(ValueError, 'unapproved_manifest'):
            prepare_documents({'papers': [dict(paper, path='../outside.pdf')]}, self.index, self.root)
        self.assertEqual(self.index.db.execute('SELECT count(*) FROM documents').fetchone()[0], 0)
        self.assertEqual(prepare_documents({'papers': [paper]}, self.index, self.root, []), [])
        text = 'First synthetic sentence.\nSecond synthetic sentence! Last fragment'
        self.assertEqual([text[start:end] for start, end in sentence_spans(text)],
                         ['First synthetic sentence.', 'Second synthetic sentence!', 'Last fragment'])


if __name__ == '__main__':
    unittest.main()
