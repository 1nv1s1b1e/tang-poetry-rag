"""Read-only views of fixed experiments for the live demo and the portable reader."""
from functools import lru_cache
import json

from .core import CODE, load_docs
from .text import norm


def read(name):
    return json.loads((CODE / 'evaluation' / f'{name}.json').read_text(encoding='utf8'))


def bundle():
    docs = {doc['id']: doc for doc in load_docs()}
    sources = {}

    def cite(wid):
        if wid not in sources:
            sources[wid] = {key: docs[wid][key] for key in ('author', 'title', 'paragraphs', 'url')}
            sources[wid]['search'] = norm(docs[wid]['author'] + docs[wid]['title'])
        return wid

    def scenes():
        def describe(item):
            answer = item['response']
            return dict(rank=item['rank'], answer=answer['answer'], ms=item['search_ms'],
                        correct=answer['answered_with_gold'], status=answer['status'],
                        marked=answer['support'], choices=[cite(wid) for wid in item['ids'][:5]])
        cases = []
        for row in read('iteration7-blind')['rows']:
            work, = row['gold_ids']
            cases.append(dict(question=row['question'], source=cite(work), expected=row['expected_support'],
                              before=describe(row['rerank']), after=describe(row['passage'])))
        return cases

    def quotations():
        def describe(item):
            answer = item['response']
            return dict(answer=answer['answer'], correct=item['score']['strict'], status=answer['status'],
                        clarified=item['score']['corrected'], references=[cite(x['id']) for x in answer['references']])
        rows = []
        for first, last in zip(read('iteration8-final-v7')['rows'], read('iteration8-final-v8')['rows'], strict=True):
            if first['question'] != last['question']:
                raise ValueError('Expected identical quotation questions')
            expected = {}
            for quote, wid in zip(last['quotes'], last['quote_ids'], strict=True):
                work = docs[wid]
                selected = [i for i, line in enumerate(work['paragraphs'], 1) if norm(quote) in norm(line)]
                expected.setdefault(cite(wid), []).extend(selected)
            rows.append(dict(question=last['question'], kind=last['kind'], matches=bool(last['gold_ids']),
                             sources=expected, before=describe(first), after=describe(last)))
        return rows

    def long_records(name):
        def point(item):
            trace = item['trace']
            return dict(where=item['where'], initial=trace['initial'], reviewed=trace['reviewed'],
                        chosen=item['passage_ids'], literal=trace.get('literal'), valid=item['valid'],
                        initial_ok=item['initial_hits'] == 2, hit=all(item['matches']),
                        tokens=item['usage']['prompt_tokens'], answer=item['answer'])
        records = read('final-long-' + name)
        details = []
        for row in records['rows']:
            item = dict(question=row['question'],
                        targets=[[cite(work['id']), work['valid_paragraphs']] for work in row['targets']])
            for mode in ('marked', 'unmarked', 'short'):
                item[mode] = {entry['where']: point(entry) for entry in row[mode]}
            details.append(item)
        return details

    def choices():
        saved = read('iteration8-selector-checks')
        models = ['base', 'lora-a', 'lora-b', 'lora-c']
        rows = []
        for i, (case, options) in enumerate(zip(read('attribution-final'), saved['natural_options'], strict=True)):
            ids = [cite(wid) for wid in options]
            rotations = []
            for n in range(4):
                key = f'natural_rotation_{n}' if n else 'natural'
                scores = [saved['scores'][model][key]['predictions'][i] for model in models]
                order = ids[n:] + ids[:n]
                label = order.index(case['gold_ids'][0]) + 1 if case['gold_ids'] else 0
                if not all(row['case'] == i and row['label'] == label for row in scores):
                    raise ValueError('Option rotation does not match expected source')
                rotations.append(dict(label=label, order=order, guesses=[row['predicted'] for row in scores]))
            rows.append(dict(question=case['question'], rotations=rotations))
        return rows

    return dict(scene=scenes(), check=quotations(), acceptance=long_records('acceptance'),
                checked=long_records('checked'), fresh=long_records('fresh'), selector=choices(), sources=sources)


@lru_cache(maxsize=1)
def render():
    template = (CODE / 'static/experiments.html').read_text(encoding='utf8')
    if template.count('%%RESULTS%%') != 1:
        raise ValueError('Expected one results placeholder')
    raw = json.dumps(bundle(), ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    return template.replace('%%RESULTS%%', raw)
