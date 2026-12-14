"""Download only the two user-authorized public demonstration papers; no model APIs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import httpx


PAPERS = [
    {'slug': 'react', 'title': 'ReAct: Synergizing Reasoning and Acting in Language Models',
     'source_url': 'https://arxiv.org/pdf/2210.03629', 'landing_url': 'https://arxiv.org/abs/2210.03629'},
    {'slug': 'plan_and_solve',
     'title': 'Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models',
     'source_url': 'https://aclanthology.org/2023.acl-long.147.pdf',
     'landing_url': 'https://aclanthology.org/2023.acl-long.147/'},
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('NOT_RUN: --execute downloads two public PDFs, without model calls or credentials.')
        return 2
    root = Path(__file__).resolve().parents[1]
    target = root / 'data' / 'demo'
    target.mkdir(parents=True, exist_ok=True)
    records = []
    with httpx.Client(follow_redirects=False, timeout=30) as client:
        for paper in PAPERS:
            path = target / (paper['slug'] + '.pdf')
            record = dict(paper, path=path.relative_to(root).as_posix(), http_attempts=0)
            started = time.monotonic()
            try:
                if path.exists():
                    record['status'] = 'existing_local_file'
                    data = path.read_bytes()
                else:
                    record['http_attempts'] = 1
                    with client.stream('GET', paper['source_url'], headers={'User-Agent': 'ScholarAgent-showcase/0.1'}) as response:
                        record['http_status'] = response.status_code
                        response.raise_for_status()
                        data = bytearray()
                        for block in response.iter_bytes():
                            data.extend(block)
                            if len(data) > 20_000_000:
                                raise ValueError('pdf_size_limit')
                    if not bytes(data).startswith(b'%PDF-'):
                        raise ValueError('not_pdf')
                    with path.open('xb') as stream:
                        stream.write(data)
                    record['status'] = 'downloaded'
                record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            except Exception as exc:
                record.update(status='failed', exception_type=type(exc).__name__)
            record['seconds'] = round(time.monotonic()-started, 3)
            records.append(record)
    manifest = {'kind': 'public_pdf_download', 'recorded_utc': datetime.now(timezone.utc).isoformat(),
                'model_calls': 0, 'papers': records}
    name = target / ('downloads_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.json')
    with name.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'manifest': name.relative_to(root).as_posix(), **manifest}, ensure_ascii=False, indent=2))
    return 2 if any(record['status'] == 'failed' for record in records) else 0


if __name__ == '__main__':
    raise SystemExit(main())
