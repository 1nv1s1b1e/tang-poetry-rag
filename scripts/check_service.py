"""Reproduce the end-to-end acceptance checks against a running local FastAPI instance."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.request import Request, ProxyHandler, build_opener

from scripts.compare_retrieval import save
from scripts.evaluate_attribution import load_cases, extract, score, summarize
from scripts.evaluate_dialogue import evaluate as dialogue, NoRedirect, SUITES
from scripts.evaluate_terms import verified_cases, score as score_terms
from tangrag.core import load_docs


EXAMPLES = [
    ('passages', '开头是炉子里的香烟浓得快成了云，后面一边写蝴蝶围着花飞，一边写成对的鸳鸯游出水纹。求这首诗的出处。'),
    ('two_sources', '“孤舟蓑笠翁”和“清泉石上流”出自同一首诗吗？'),
    ('author', '“独钓寒江雪”是《山居秋暝》里的原句吗？'),
    ('disambiguation', '《登鹳雀楼》的首句是什么？'),
    ('terms', '找一首原文里同时有“松间”和“石上”的诗'),
    ('compare', '比较柳宗元《江雪》和王维《山居秋暝》中的山水意象，并引用原文。'),
    ('off_topic', '明天南京的天气怎么样？'),
    ('unknown', '《一篇没有收录的诗》的原文'),
]


def client(base):
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}/?', base):
        raise ValueError('Expected a local HTTP service')
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def fetch(path, body=None):
        request = Request(base.rstrip('/') + path, data=json.dumps(body).encode() if body else None,
                          headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=300 if body else 10) as reply:
            return json.load(reply)

    return fetch


def compact(payload):
    return {key: value for key, value in payload.items() if key not in ('session_id', 'input_sha256')}


def audit_response(out, docs):
    for name in ['references', 'corrections', 'options']:
        for ref in out.get(name, []):
            doc = docs[ref['id']]
            for field in ('title', 'author', 'paragraphs', 'source_line', 'record_index', 'source_file', 'url'):
                if doc[field] != ref[field]:
                    raise ValueError(f'Diverging source {field}')
            for number in ref.get('evidence_indices', []):
                if not 1 <= number <= len(ref['paragraphs']):
                    raise ValueError('Invalid paragraph number')
    if out.get('generation_error') == 'unavailable':
        raise RuntimeError('Generation service failed')


def examples(post, docs, complete):
    results = []
    for kind, question in EXAMPLES:
        if not complete and kind in ['compare', 'passages']:
            continue
        start = perf_counter()
        out = post(dict(question=question, strategy='passage', long_context=kind == 'compare'))
        ok = False
        if kind == 'passages':
            ok = (out['status'] == 'answered' and out['selected_id'] == 'T0f879d57b059'
                  and {1, 2} <= set(out['references'][0]['evidence_indices']))
        elif kind in ('two_sources', 'author'):
            ids = {'Te0bd3a728b2b', 'T5fe40b59c1a2'} if kind == 'two_sources' else {'Te0bd3a728b2b'}
            ok = (out['status'] == 'refused' and not out['references']
                  and {ref['id'] for ref in out['corrections']} == ids)
        elif kind == 'disambiguation':
            ok = out['status'] == 'clarify' and 'Tb23c598ea5df' in [doc['id'] for doc in out['options']]
        elif kind == 'terms':
            ok = out['selected_id'] == 'T5fe40b59c1a2' and out['references'][0]['evidence_indices'] == [2]
        elif kind == 'compare':
            trace = out.get('selection_trace', {})
            refs = out['references']
            ok = (out['status'] == 'answered' and out.get('generation_validation_passed')
                  and out.get('measured_input_over_32768') and out['usage']['prompt_tokens'] > 32768
                  and trace.get('review_usage', {}).get('prompt_tokens', 0) > 0
                  and out.get('reading_usage', {}).get('prompt_tokens', 0) > 0
                  and [ref['id'] for ref in refs] == ['Te0bd3a728b2b', 'T5fe40b59c1a2']
                  and all(ref['paragraphs'][ref['evidence_indices'][0] - 1] in out['answer'] for ref in refs))
        elif kind == 'off_topic':
            ok = out['status'] == 'refused' and not out['references']
        elif kind == 'unknown':
            ok = out['status'] == 'clarify' and not out['references']
        results.append(dict(kind=kind, question=question, answer=compact(out), passed=bool(ok),
                            seconds=round(perf_counter()-start, 3)))
        print(kind, out['status'], bool(ok), flush=True)
    return results


def full_checks(post, docs):
    conversations = {}
    for name in SUITES:
        report = dialogue(post, name, 'passage')
        conversations[name] = report
        print('dialogue', name, report['turns'], report['sessions'], flush=True)
    terms = []
    for extra in (None, 'terms-holdout', 'terms-check'):
        for case in verified_cases(extra):
            out = post(dict(question=case['question'], strategy='passage'))
            measured = score_terms(case, out)
            ok = measured['full_coverage'] if case['gold_ids'] else (
                measured['status'] == 'refused' and not measured['reference_ids'])
            terms.append(dict(question=case['question'], gold_ids=case['gold_ids'], status=measured['status'],
                              cited=measured['reference_ids'], passed=bool(ok)))
    print('terms', sum(row['passed'] for row in terms), '/', len(terms), flush=True)
    quotes = []
    cases, _ = load_cases('final')
    for case in cases:
        reply = post(dict(question=case['question'], strategy='passage'))
        public = extract(reply, docs)
        quotes.append(dict(case, response=public, score=score(case, public, docs)))
    print('verification', summarize(quotes), flush=True)
    return dict(dialogue=conversations, terms=terms, attribution=quotes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offline', action='store_true', help='Skip the two checks requiring a generator')
    parser.add_argument('--quick', action='store_true', help='Run only the representative examples')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Please choose a new output path')
    fetch = client(args.base_url)
    docs = {doc['id']: doc for doc in load_docs()}
    health = fetch('/health')
    if health.get('corpus_documents') != len(docs) or not health.get('passages_available'):
        raise RuntimeError('Complete the 12,000-poem setup including reranker and paragraph index')

    def post(payload):
        result = fetch('/api/chat', payload)
        audit_response(result, docs)
        return result

    snapshot = dict(corpus_documents=health['corpus_documents'], passages=health['passage_count'],
                    mode='offline' if args.offline else 'complete',
                    examples=examples(post, docs, not args.offline))
    ok = all(row['passed'] for row in snapshot['examples'])
    if not args.quick:
        snapshot.update(full_checks(post, docs))
        turns = [item['turns'] for item in snapshot['dialogue'].values()]
        ok = (ok and all(item['total'] == item['passed'] for item in turns)
              and all(item['passed'] for item in snapshot['terms'])
              and all(item['score']['strict'] for item in snapshot['attribution']))
    snapshot['passed'] = ok
    save(args.output, snapshot)
    if not ok:
        raise SystemExit('Some checks failed. Inspect the output file.')


if __name__ == '__main__':
    main()
