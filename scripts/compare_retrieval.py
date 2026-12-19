"""Compare retrieval on fixed question sets, optionally scoring single-turn answers."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tangrag.core import ROOT, Assistant, Retriever
from tangrag.evaluation import benchmark_cases

SCENE_SHA256 = '5320ed70b033407e11e2a2a22d19a6e549f4a892cc7b7ae06413020bd5142e44'
STRATEGIES = ('vector', 'bm25', 'hybrid_v2', 'hybrid')
VALIDATION_FALLBACK = 'generation failed citation/quote validation; extractive answer returned'
DEFAULT_OUTPUT = ROOT / 'runtime/compare-retrieval.json'


def scene_cases(by_id, dev):
    raw = (ROOT / 'evaluation/scene-queries.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCENE_SHA256:
        raise ValueError('scene-queries.json checksum mismatch')
    cases = json.loads(raw)
    if not isinstance(cases, list) or len(cases) != 24:
        raise ValueError('Expected 24 scene queries')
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


def score_answer(output, gold):
    error = output.get('generation_error')
    if error and error != VALIDATION_FALLBACK:
        raise RuntimeError('Generation failed, check model and API availability')
    cited = list(dict.fromkeys(ref['id'] for ref in output['references']))
    hits = len(gold.intersection(cited))
    response = {k: output.get(k) for k in ('status', 'mode', 'answer', 'usage', 'generation_error')}
    response.update(cited_ids=cited, answered_with_gold=output['status'] == 'answered' and hits > 0,
                    citation_f1=2 * hits / (len(cited) + hits) if hits else 0)
    return response


def summarize(records):
    ranks = [r['gold_rank'] for r in records if r['gold_rank'] and r['gold_rank'] <= 5]
    metrics = dict(top1_hits=ranks.count(1), recall_at_5_hits=len(ranks),
                   mrr_at_5=sum(1 / rank for rank in ranks) / len(records))
    if 'response' in records[0]:
        answers = [r['response'] for r in records]
        metrics.update(answered_with_gold=sum(a['answered_with_gold'] for a in answers),
                       citation_f1_macro=sum(a['citation_f1'] for a in answers) / len(answers),
                       mode_counts=Counter(a['mode'] or 'none' for a in answers),
                       status_counts=Counter(a['status'] for a in answers))
    return metrics


def compare(cases, retriever, agent=None):
    rows = []
    for case in cases:
        question, gold = case['question'], set(case['gold_ids'])
        strategies = {}
        for strategy in STRATEGIES:
            ids = [doc['id'] for doc in retriever.search(question, 10, strategy)]
            rank = next((i for i, wid in enumerate(ids, 1) if wid in gold), None)
            record = dict(retrieved_ids=ids, gold_rank=rank)
            if agent is not None and strategy in ('hybrid_v2', 'hybrid'):
                output = agent.ask(question, generate=True, strategy=strategy)
                record['response'] = score_answer(output, gold)
            strategies[strategy] = record
        rows.append(dict(question=question, gold_ids=case['gold_ids'], strategies=strategies))
    summary = {s: summarize([row['strategies'][s] for row in rows]) for s in STRATEGIES}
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
    parser.add_argument('--split', choices=('dev', 'scene', 'all'), default='all')
    parser.add_argument('--answers', action='store_true', help='Run Agent for hybrid_v2 and hybrid')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists() and args.output.resolve() != DEFAULT_OUTPUT.resolve():
        parser.error('Choose a new output path to preserve archived results')
    retriever = Retriever()
    dev = benchmark_cases(retriever.docs)
    datasets = {}
    result = dict(embedding='BAAI/bge-small-zh-v1.5', splits={})
    if args.split != 'scene':
        datasets['dev'] = dev
    if args.split != 'dev':
        datasets['scene'] = scene_cases(retriever.by_id, dev)
        result['scene_sha256'] = SCENE_SHA256
    agent = Assistant(retriever) if args.answers else None
    if args.answers:
        model = os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M')
        result['model'] = model.replace('\\', '/').split('/')[-1]
        print('model', result['model'], flush=True)
    for name, cases in datasets.items():
        split = compare(cases, retriever, agent)
        result['splits'][name] = split
        print(name, len(cases), json.dumps(split['summary']), flush=True)
    save(args.output, result)


if __name__ == '__main__':
    main()
