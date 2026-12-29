"""Compare retrieval on fixed question sets, optionally scoring single-turn answers."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

from tangrag.core import CODE, ROOT, Assistant, Retriever
from tangrag.evaluation import benchmark_cases
from tangrag.rerank import REVISION

SCENE_SHA256 = '5320ed70b033407e11e2a2a22d19a6e549f4a892cc7b7ae06413020bd5142e44'
HOLDOUT_SHA256 = '89c7d76c966ef13c4f5709d4b00a1fdde0252f2d461e4e6f4a1692f54fedb007'
AUDIT_SHA256 = 'c411cea8f24bda73d3ea3d14dc98757bbac123a525e0601c3f1bbeb5fc628d8e'
STRATEGIES = ('vector', 'bm25', 'hybrid_v2', 'hybrid')
VALIDATION_FALLBACK = 'generation failed citation/quote validation; extractive answer returned'
DEFAULT_OUTPUT = ROOT / 'runtime/compare-retrieval.json'


def scene_cases(by_id, dev, *, split='scene'):
    name, count, checksum = {
        'scene': ('scene-queries.json', 24, SCENE_SHA256),
        'holdout': ('scene-holdout.json', 36, HOLDOUT_SHA256),
        'audit': ('scene-audit.json', 24, AUDIT_SHA256),
    }[split]
    raw = (CODE / 'evaluation' / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f'{name} checksum mismatch')
    cases = json.loads(raw)
    if not isinstance(cases, list) or len(cases) != count:
        raise ValueError(f'Expected {count} questions in {name}')
    used = {wid for case in dev for wid in case['gold_ids']}
    for i, case in enumerate(cases, 1):
        ids = case['gold_ids']
        if not case['question'].strip() or not isinstance(ids, list) or not ids or used.intersection(ids):
            raise ValueError(f'Scene {i}: empty question, missing or overlapping targets')
        used.update(ids)
        for wid in ids:
            doc = by_id.get(wid)
            if not doc or any(doc[k] != case[k] for k in ('author', 'title')):
                raise ValueError(f'Scene {i}: unknown work or mismatched attribution')
            if not case['evidence'].strip() or case['evidence'] not in '\n'.join(doc['paragraphs']):
                raise ValueError(f'Scene {i}: evidence absent from source')
    return cases


def datasets_for(retriever, split, include_holdout):
    dev = benchmark_cases(retriever.docs)
    datasets = {'dev': dev}
    if split != 'dev':
        scene = scene_cases(retriever.by_id, dev)
        datasets['scene'] = scene
        if include_holdout or split == 'audit':
            datasets['holdout'] = scene_cases(retriever.by_id, dev + scene, split='holdout')
        if split == 'audit':
            previous = dev + scene + datasets['holdout']
            datasets['audit'] = scene_cases(retriever.by_id, previous, split='audit')
    return datasets if split == 'all' else {split: datasets[split]}


def score_answer(output, gold):
    error = output.get('generation_error')
    if error and error != VALIDATION_FALLBACK:
        raise RuntimeError('Generation failed, check model and API availability')
    cited = list(dict.fromkeys(ref['id'] for ref in output['references']))
    hits = len(gold.intersection(cited))
    response = {k: output.get(k) for k in ('status', 'mode', 'answer', 'usage', 'generation_error')}
    for key in ('selection', 'evidence_index'):
        if key in output:
            response[key] = output[key]
    response.update(cited_ids=cited, answered_with_gold=output['status'] == 'answered' and hits > 0,
                    citation_f1=2 * hits / (len(cited) + hits) if hits else 0)
    return response


def summarize(records):
    ranks = [r['gold_rank'] for r in records if r['gold_rank'] and r['gold_rank'] <= 5]
    metrics = dict(top1_hits=ranks.count(1), recall_at_5_hits=len(ranks),
                   mrr_at_5=sum(1 / rank for rank in ranks) / len(records))
    if 'retrieval_ms' in records[0]:
        metrics['median_ms'] = round(median(row['retrieval_ms'] for row in records), 2)
    if 'response' in records[0]:
        answers = [r['response'] for r in records]
        metrics.update(answered_with_gold=sum(a['answered_with_gold'] for a in answers),
                       citation_f1_macro=sum(a['citation_f1'] for a in answers) / len(answers),
                       mode_counts=Counter(a['mode'] or 'none' for a in answers),
                       status_counts=Counter(a['status'] for a in answers))
    return metrics


def compare(cases, retriever, agent=None, *, strategies=STRATEGIES, timed=False):
    rows = []
    for case in cases:
        question, gold = case['question'], set(case['gold_ids'])
        results = {}
        for strategy in strategies:
            start = perf_counter()
            hits = retriever.search(question, 10, strategy)
            elapsed_ms = (perf_counter() - start) * 1000
            ids = [doc['id'] for doc in hits]
            rank = next((i for i, wid in enumerate(ids, 1) if wid in gold), None)
            record = dict(retrieved_ids=ids, gold_rank=rank)
            if timed:
                record['retrieval_ms'] = round(elapsed_ms, 2)
            if strategy == 'rerank':
                record['logits'] = [hit.get('rerank_score') for hit in hits]
            if agent is not None and strategy in ('hybrid_v2', 'hybrid', 'rerank'):
                output = agent.ask(question, generate=True, strategy=strategy)
                record['response'] = score_answer(output, gold)
            results[strategy] = record
        rows.append(dict(question=question, gold_ids=case['gold_ids'], strategies=results))
    summary = {method: summarize([row['strategies'][method] for row in rows]) for method in strategies}
    return dict(n=len(rows), summary=summary, rows=rows)


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'scene', 'holdout', 'audit', 'all'), default='all',
                        help='Use audit explicitly to run the independent verification set')
    parser.add_argument('--rerank', action='store_true', help='Compare v0.3 hybrid with rerank and include holdout')
    parser.add_argument('--answers', action='store_true', help='Also run each hybrid or reranked answer')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists() and args.output.resolve() != DEFAULT_OUTPUT.resolve():
        parser.error('Choose a new output path to preserve archived results')
    retriever = Retriever()
    datasets = datasets_for(retriever, args.split, args.rerank or args.split == 'holdout')
    result = dict(embedding='BAAI/bge-small-zh-v1.5', splits={})
    if 'scene' in datasets:
        result['scene_sha256'] = SCENE_SHA256
    if 'holdout' in datasets:
        result['holdout_sha256'] = HOLDOUT_SHA256
    if 'audit' in datasets:
        result['audit_sha256'] = AUDIT_SHA256
    strategies = STRATEGIES
    if args.rerank:
        strategies = ('vector', 'bm25', 'hybrid', 'rerank')
        result['reranker'] = dict(repo='Xenova/bge-reranker-base', revision=REVISION)
        retriever.search('描写远处湖面倒影的诗', 5, 'rerank')
    agent = Assistant(retriever) if args.answers else None
    if args.answers:
        model = os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M')
        result['model'] = model.replace('\\', '/').split('/')[-1]
        print('model', result['model'], flush=True)
    for name, cases in datasets.items():
        split = compare(cases, retriever, agent, strategies=strategies, timed=args.rerank)
        result['splits'][name] = split
        print(name, len(cases), json.dumps(split['summary']), flush=True)
    save(args.output, result)


if __name__ == '__main__':
    main()
