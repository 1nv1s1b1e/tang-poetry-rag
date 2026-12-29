"""Send the untouched ten questions through the same HTTP route used by the browser."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.accept_long import count_correct
from scripts.check_service import audit_response, client, compact
from scripts.compare_retrieval import save
from scripts.evaluate_long_pairs import pairs, FRESH_SHA
from tangrag.core import load_docs


def inspect(case, answer, docs):
    audit_response(answer, docs)
    ids = [work['id'] for work in case['works']]
    refs = answer['references']
    if answer.get('question') != case['question'] or ids != [work['id'] for work in refs]:
        raise ValueError('Requested works were not resolved by the web endpoint')
    if not answer.get('measured_input_over_32768') or answer['usage']['prompt_tokens'] <= 32768:
        raise ValueError('No long input confirmed')
    trace = answer['selection_trace']
    if not trace['review_usage'].get('prompt_tokens'):
        raise ValueError('Missing focused selection')
    numbers = [(ref.get('evidence_indices') or [None])[0] for ref in refs]
    for number, ref in zip(numbers, refs, strict=True):
        if f"[{ref['id']}]" not in answer['answer']:
            raise ValueError('Missing work ID')
        if number and ref['paragraphs'][number - 1] not in answer['answer']:
            raise ValueError('Text missing from answer')
    valid = answer['generation_validation_passed']
    return dict(initial=count_correct(trace['initial'], case['works']),
                review=count_correct(trace['reviewed'], case['works']),
                displayed=count_correct(numbers, case['works']),
                indices=numbers, complete=valid and count_correct(numbers, case['works']) == 2)


def summary(rows):
    lengths = [r['answer']['usage']['prompt_tokens'] for r in rows]
    return dict(n=len(rows), low=min(lengths), high=max(lengths),
                initial=sum(r['score']['initial'] == 2 for r in rows),
                reviewed=sum(r['score']['review'] == 2 for r in rows),
                complete=sum(r['score']['complete'] for r in rows),
                statuses=dict(Counter(r['answer']['status'] for r in rows)))


def verify(report, docs):
    if report['sha256'] != FRESH_SHA or report['summary'] != summary(report['rows']):
        raise ValueError('Question set or reported summary changed')
    for case, row in zip(pairs(docs, 'fresh'), report['rows'], strict=True):
        if 'session_id' in row['answer'] or row['score'] != inspect(case, row['answer'], docs):
            raise ValueError('Invalid web comparison archive')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    interim = args.output.with_suffix('.pending')
    if args.output.exists() or interim.exists():
        parser.error('Choose a new output filename')
    fetch = client(args.base_url)
    docs = {doc['id']: doc for doc in load_docs()}
    rows = []
    for case in pairs(docs, 'fresh'):
        response = compact(fetch('/api/chat', dict(question=case['question'], strategy='passage', long_context=True)))
        score = inspect(case, response, docs)
        rows.append(dict(answer=response, score=score))
        print(len(rows), response['usage']['prompt_tokens'], score, flush=True)
        save(interim, dict(rows=rows))
    report = dict(rows=rows, summary=summary(rows), sha256=FRESH_SHA)
    verify(report, docs)
    save(args.output, report)
    interim.unlink(missing_ok=True)
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
