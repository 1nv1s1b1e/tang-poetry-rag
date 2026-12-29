"""Controlled full-poem vs passage retrieval with the same generation backend."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from tangrag.core import Assistant, CODE, ROOT, Retriever, norm
from tangrag.passages import CLUE_K, CLUE_WEIGHT, WHOLE_K, clue_parts
from scripts.compare_retrieval import datasets_for, save, score_answer


SUITE_SHA = 'a305d05c4b772f8f7082854b901fac17f856dc654b97f882e8a5854c69589101'
CORPUS_SHA = 'a7d4c61d1edc18610d97dc92300baf19208748f755b89596edae1e1d45f8728d'
STRATEGIES = ('rerank', 'passage')


def dataset(retriever, name):
    first = datasets_for(retriever, 'all', True)
    audit = datasets_for(retriever, 'audit', True)
    if name == 'dev':
        return first['scene'] + first['holdout'] + audit['audit']
    if name == 'pilot':
        return audit['audit'][:3] + first['scene'][:3]
    raw = (CODE / 'evaluation/scene-multi-blind.json').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SUITE_SHA:
        raise ValueError('Unexpected multi-clue question set')
    cases = json.loads(raw.decode('utf8'))
    previous = [entry for group in [*first.values(), *audit.values()] for entry in group]
    used = {wid for item in previous for wid in item['gold_ids']}
    titles = {norm(retriever.by_id[wid]['title']) for wid in used}
    if len(cases) != 36:
        raise ValueError('Expected 36 new questions')
    for index, case in enumerate(cases, 1):
        wid, = case['gold_ids']
        doc = retriever.by_id[wid]
        title = norm(doc['title'])
        evidence = case['supporting_paragraphs']
        question = norm(case['question'])
        poem = norm(''.join(doc['paragraphs']))
        if (wid in used or title in titles or title in question or norm(doc['author']) in question
                or any(question[start:start + 5] in poem for start in range(len(question) - 4))
                or not all(doc[key] == case[key] for key in ['author', 'title'])
                or not case['evidence'] or case['evidence'] not in '\n'.join(doc['paragraphs'])
                or len(set(evidence)) < 2 or not all(type(num) is int and 1 <= num <= len(doc['paragraphs'])
                                                    for num in evidence)):
            raise ValueError(f'Invalid or overlapping test case {index}')
        used.add(wid)
        titles.add(title)
    return cases


class Measured:
    """Observe the one search that actually feeds the answer. Never send gold labels."""
    def __init__(self, retriever):
        self.engine = retriever
        self.docs = retriever.docs
        self.by_id = retriever.by_id
        self.normalized = retriever.normalized
        self.hits = None
        self.elapsed = None

    def search(self, question, k, strategy):
        start = perf_counter()
        self.hits = self.engine.search(question, max(10, k), strategy)
        self.elapsed = round((perf_counter() - start) * 1000, 2)
        return self.hits[:k]


def observe(question, strategy, retriever, generate):
    monitor = Measured(retriever)
    start = perf_counter()
    if generate:
        answer = Assistant(monitor).ask(question, strategy=strategy)
    else:
        monitor.search(question, 10, strategy)
        answer = None
    elapsed = round((perf_counter() - start) * 1000, 2)
    if not monitor.hits:
        monitor.search(question, 10, strategy)
        used_search = False
    else:
        used_search = True
    hits = monitor.hits
    record = dict(ids=[hit['id'] for hit in hits], reranker=[hit.get('rerank_score') for hit in hits],
                  search_ms=monitor.elapsed, total_ms=elapsed, answer_used_search=used_search if generate else None)
    if strategy == 'passage':
        record['clue_scores'] = [hit.get('clue_score') for hit in hits]
        record['pool_size'] = hits[0].get('candidate_count')
    return record, answer


def grade(record, answer, case, docs):
    gold = set(case['gold_ids'])
    rank = next((index for index, wid in enumerate(record['ids'], 1) if wid in gold), None)
    record['rank'] = rank
    if answer is None:
        return record
    response = score_answer(answer, gold)
    indices = []
    for reference in answer.get('references', []):
        wid = reference['id']
        source = docs[wid]
        support = reference.get('evidence_indices', [])
        if (reference['url'] != source['url'] or reference['paragraphs'] != source['paragraphs']
                or f'[{wid}]' not in response['answer']):
            raise ValueError('Bad provenance')
        for number in support:
            if not 1 <= number <= len(source['paragraphs']) or source['paragraphs'][number - 1] not in response['answer']:
                raise ValueError('Unsubstantiated quotation')
        if wid in gold and response['status'] == 'answered':
            indices.extend(support)
    response['support'] = indices
    if 'supporting_paragraphs' in case:
        targets = set(case['supporting_paragraphs'])
        response['support_recall'] = len(targets.intersection(indices)) / len(targets)
        response['all_support'] = targets.issubset(indices)
    record['response'] = response
    return record


def summarize(records):
    size = len(records)
    metrics = dict(n=size, hits_at_k=[sum(bool(row['rank']) and row['rank'] <= cutoff for row in records)
                                      for cutoff in range(1, 6)],
                   mrr_at_5=round(sum(1 / row['rank'] for row in records
                                      if row['rank'] and row['rank'] <= 5) / size, 6),
                   median_search_ms=round(median(row['search_ms'] for row in records), 2),
                   median_total_ms=round(median(row['total_ms'] for row in records), 2))
    if 'response' in records[0]:
        replies = [row['response'] for row in records]
        correct = sum(reply['answered_with_gold'] for reply in replies)
        answered = sum(reply['status'] == 'answered' for reply in replies)
        metrics.update(answered=answered, correct=correct, wrong=answered - correct, deferred=size - answered,
                       statuses=dict(Counter(reply['status'] for reply in replies)),
                       citation_f1=round(sum(reply['citation_f1'] for reply in replies) / size, 6))
        if 'all_support' in replies[0]:
            metrics.update(full_support=sum(reply['all_support'] for reply in replies),
                           support_recall=round(sum(reply['support_recall'] for reply in replies) / size, 6))
    return metrics


def evaluate(engine, cases, generate, progress=None):
    rows = []
    for index, case in enumerate(cases):
        order = STRATEGIES if index % 2 == 0 else STRATEGIES[::-1]
        row = {'question': case['question'], 'gold_ids': case['gold_ids'], 'clues': clue_parts(case['question'])}
        if 'supporting_paragraphs' in case:
            row['expected_support'] = case['supporting_paragraphs']
        for strategy in order:
            observation, output = observe(case['question'], strategy, engine, generate)
            row[strategy] = grade(observation, output, case, engine.by_id)
        rows.append(row)
        if progress:
            progress(rows)
    return dict(summary={strategy: summarize([row[strategy] for row in rows]) for strategy in STRATEGIES},
                rows=rows)


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('pilot', 'dev', 'blind'), required=True)
    parser.add_argument('--ranking-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Please choose a new output file')
    if hashlib.sha256((ROOT / 'data/documents.jsonl').read_bytes()).hexdigest() != CORPUS_SHA:
        raise ValueError('Run with the pinned 12,000 works')
    engine = Retriever()
    cases = dataset(engine, args.suite)
    for strategy in STRATEGIES:
        engine.search('黄昏时江边的渔舟，岸上的树影', 5, strategy)
    tmp = args.output.with_suffix('.partial')
    if tmp.exists():
        parser.error('Unfinished records exist. Choose a different output file.')

    def progress(rows):
        if len(rows) % 4 == 0 or len(rows) == len(cases):
            print('completed', len(rows), '/', len(cases), flush=True)
            save(tmp, {'rows': rows})

    output = evaluate(engine, cases, not args.ranking_only, progress)
    output.update(suite=args.suite, corpus_sha256=CORPUS_SHA, question_sha256=SUITE_SHA if args.suite == 'blind' else None,
                  config=dict(generation=not args.ranking_only,
                              model=os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M').split('/')[-1],
                              temperature=0, whole_k=WHOLE_K, clue_k=CLUE_K, weight=CLUE_WEIGHT,
                              order='alternate per question after warming both, one retrieval per answer'))
    save(args.output, output)
    if tmp.exists():
        tmp.unlink()
    print(json.dumps(output['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
