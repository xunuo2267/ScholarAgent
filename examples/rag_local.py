"""Offline PDF retrieval inspection; uses a pre-existing local model, no API calls."""
import argparse
import json

from scholaragent.rag import LocalEmbedder, PDFIndex


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--index', default='data/local_rag.sqlite')
    parser.add_argument('--pdf', action='append', default=[])
    parser.add_argument('--question', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args(argv)
    index = PDFIndex(args.index, LocalEmbedder(args.model_dir))
    try:
        documents = [index.index_pdf(path) for path in args.pdf]
        results = index.retrieve(args.question, args.top_k)
        print(json.dumps({'mode': 'real_local_pdf_and_embedding_retrieval', 'model_api_calls': 0,
                          'documents': documents, 'passages': results,
                          'note': 'Retrieved excerpts only; no generated answer or semantic verification.'},
                         ensure_ascii=False, indent=2))
    finally:
        index.close()


if __name__ == '__main__':
    main()
