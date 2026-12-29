"""Audit paired retrieval archives against the pinned texts without contacting any model."""
from collections import Counter
import json
import re

from scripts.evaluate_passages import CORPUS_SHA, STRATEGIES, dataset, summarize
from tangrag.core import CODE, ROOT, Retriever
from tangrag.passages import file_sha


def verify(path, engine, suite):
    archive = json.loads(path.read_text(encoding='utf8'))
    cases = dataset(engine, suite)
    if archive['corpus_sha256'] != CORPUS_SHA or archive['suite'] != suite:
        raise ValueError('Wrong evaluation archive')
    evidence_totals = {strategy: Counter() for strategy in STRATEGIES}
    for case, row in zip(cases, archive['rows'], strict=True):
        if (row['question'], row['gold_ids']) != (case['question'], case['gold_ids']):
            raise ValueError('Changed question or work')
        gold = set(row['gold_ids'])
        for strategy in STRATEGIES:
            record = row[strategy]
            if len(set(record['ids'])) != 10 or not set(record['ids']) <= engine.by_id.keys():
                raise ValueError('Duplicate or unknown retrieval result')
            rank = next((order for order, wid in enumerate(record['ids'], 1) if wid in gold), None)
            if record['rank'] != rank:
                raise ValueError('Inconsistent rank')
            response = record['response']
            cited = set(re.findall(r'\[(T[0-9a-f]{12})\]', response['answer']))
            if cited != set(response['cited_ids']) or not cited <= engine.by_id.keys():
                raise ValueError('Citation metadata differs from answer')
            correct = response['status'] == 'answered' and bool(cited & gold)
            f1 = 2 / (1 + len(cited)) if cited & gold else 0
            if correct != response['answered_with_gold'] or f1 != response['citation_f1']:
                raise ValueError('Wrong answer score')
            selected = response.get('evidence_index')
            if selected:
                if len(cited) != 1:
                    raise ValueError('Expected a single selected work')
                doc = engine.by_id[next(iter(cited))]
                if not 1 <= selected <= len(doc['paragraphs']) or doc['paragraphs'][selected-1] not in response['answer']:
                    raise ValueError('Model-selected paragraph not found')
            support = set(response['support'])
            if support:
                if not correct or selected not in support or len(support) != len(response['support']):
                    raise ValueError('Invalid support')
                doc = engine.by_id[next(iter(gold))]
                if any(not 1 <= pos <= len(doc['paragraphs']) or doc['paragraphs'][pos-1] not in response['answer']
                       for pos in support):
                    raise ValueError('Highlight absent from original work')
            if suite == 'blind':
                expected = set(case['supporting_paragraphs'])
                if (row['expected_support'] != case['supporting_paragraphs']
                        or response['all_support'] != expected.issubset(support)
                        or response['support_recall'] != len(expected & support) / len(expected)):
                    raise ValueError('Incorrect support score')
                evidence_totals[strategy].update(required=len(expected), correct_highlights=len(support & expected),
                                                 highlights_on_gold=len(support))
    for strategy in STRATEGIES:
        metrics = summarize([row[strategy] for row in archive['rows']])
        if archive['summary'][strategy] != metrics:
            raise ValueError(f'Mismatched summary {strategy}')
        print(suite, strategy, 'correct', metrics['correct'], '/', len(cases),
              'first', metrics['hits_at_k'][0], 'top five', metrics['hits_at_k'][-1],
              'wrong', metrics['wrong'], 'deferred', metrics['deferred'], dict(evidence_totals[strategy]))


def main():
    if file_sha(ROOT / 'data/documents.jsonl') != CORPUS_SHA:
        raise ValueError('Rebuild the pinned corpus')
    engine = Retriever(dense=False)
    for suffix, suite in [('regression', 'dev'), ('blind', 'blind')]:
        verify(CODE / 'evaluation' / f'iteration7-{suffix}.json', engine, suite)


if __name__ == '__main__':
    main()
