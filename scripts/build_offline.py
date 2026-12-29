"""Make an offline poem finder with explicit sample playback, without any model calls."""
import argparse
import json
from pathlib import Path
import re

from tangrag.core import CODE, ROOT, COMMIT, load_docs
from tangrag.text import norm
from scripts.evaluate_passages import CORPUS_SHA
from tangrag.passages import file_sha


def reader_bundle():
    if file_sha(ROOT / 'data/documents.jsonl') != CORPUS_SHA:
        raise ValueError('The sample identifiers require the pinned 12,000 works')
    entries = []
    for doc in load_docs():
        name = re.fullmatch(r'poet\.tang\.(\d+)\.json', doc['source_file'])
        if not name:
            raise ValueError('Unexpected original filename')
        entries.append([doc['id'], doc['author'], doc['title'], doc['paragraphs'],
                        norm(doc['author']), norm(doc['title']), [norm(text) for text in doc['paragraphs']],
                        int(name[1]), doc['source_line']])
    source = json.loads((CODE / 'evaluation/final-service.json').read_text(encoding='utf8'))
    demos = []
    for item in source['examples']:
        if item['kind'] not in ['passages', 'compare', 'two_sources']:
            continue
        out = item['answer']
        sources = out.get('references') or out.get('corrections')
        demos.append(dict(question=item['question'], answer=out['answer'], category=item['kind'],
                          citations=[[work['id'], work.get('evidence_indices', [])] for work in sources],
                          input_tokens=(out.get('usage') or {}).get('prompt_tokens'),
                          review_tokens=out.get('selection_trace', {}).get('review_usage', {}).get('prompt_tokens'),
                          reading_tokens=out.get('reading_usage', {}).get('prompt_tokens')))
    return dict(entries=entries, commit=COMMIT, demos=demos,
                license=(ROOT / 'data/SOURCE-LICENSE').read_text(encoding='utf8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new file')
    template = (CODE / 'static/offline.html').read_text(encoding='utf8')
    data = json.dumps(reader_bundle(), ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    if template.count('%%DATA%%') != 1:
        raise ValueError('Missing data slot')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace('%%DATA%%', data), encoding='utf8', newline='\n')
    print('Offline HTML ready', args.output.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
