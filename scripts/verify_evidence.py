"""Recheck the archived answer comparisons without invoking a model."""
from collections import Counter
import json
import re

from tangrag.core import ROOT, load_docs, norm
from scripts.evaluate_terms import verified_cases


def read(name):
    return json.loads((ROOT / 'evaluation' / f'{name}.json').read_text(encoding='utf8'))


def verify_scenes(earlier, later, docs):
    for split, newer in later['splits'].items():
        older = earlier['splits'][split]
        matched = [0, 0]
        statuses = [Counter(), Counter()]
        checked = 0
        for rows in zip(older['rows'], newer['rows'], strict=True):
            before, after = rows
            assert (before['question'], before['gold_ids']) == (after['question'], after['gold_ids'])
            methods = [row['strategies']['rerank'] for row in rows]
            assert methods[0]['retrieved_ids'] == methods[1]['retrieved_ids']
            for version, method in enumerate(methods):
                output = method['response']
                statuses[version][output['status']] += 1
                correct = output['status'] == 'answered' and bool(set(output['cited_ids']) & set(after['gold_ids']))
                assert correct == output['answered_with_gold']
                matched[version] += correct
            output = methods[1]['response']
            if output.get('selection') == 'selected':
                wid, = output['cited_ids']
                assert wid in methods[1]['retrieved_ids'][:5]
                number = output['evidence_index']
                assert 1 <= number <= len(docs[wid]['paragraphs'])
                assert docs[wid]['paragraphs'][number - 1] in output['answer']
                assert re.findall(r'\[(T[0-9a-f]{12})\]', output['answer']) == [wid]
                checked += 1
        for index, trial in enumerate((older, newer)):
            summary = trial['summary']['rerank']
            assert matched[index] == summary['answered_with_gold']
            assert statuses[index] == summary['status_counts']
        print(split, 'answered with target', *matched, 'verified passages', checked)


def verify_terms(docs):
    for name, runs in read('iteration5-terms')['sets'].items():
        cases = verified_cases(None if name == 'development' else name)
        for version, run in runs.items():
            for case, row in zip(cases, run['details'], strict=True):
                assert row['question'] == case['question'] and row['gold_ids'] == case['gold_ids']
                if version != 'v5':
                    continue
                if not case['gold_ids']:
                    assert row['status'] == 'refused' and not row['reference_ids'] and not row['citation_ids']
                    continue
                assert row['status'] == 'answered'
                assert set(row['reference_ids']) == set(row['citation_ids']) == set(case['gold_ids'])
                for wid in case['gold_ids']:
                    rendered = row['answer'].split('[' + wid + ']')[1].split('《')[0].strip()
                    assert all(line in docs[wid]['paragraphs'] for line in rendered.splitlines())
                    assert all(norm(term) in norm(rendered) for term in case['required_terms'])
        print(name, 'term queries checked', len(cases))


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to keep verification enabled')
    docs = {doc['id']: doc for doc in load_docs()}
    verify_scenes(read('iteration4-answers'), read('iteration5-answers'), docs)
    verify_scenes(read('iteration5-audit-v4'), read('iteration5-audit-v5'), docs)
    verify_terms(docs)
    result = read('iteration5-comparison')
    assert result['usage']['prompt_tokens'] > 32768
    assert len({ref['id'] for ref in result['references']}) == 2
    for ref in result['references']:
        index, = ref['evidence_indices']
        work = docs[ref['id']]
        assert work['url'] == ref['url'] and 1 <= index <= len(work['paragraphs'])
        assert work['paragraphs'][index - 1] in result['answer']
    print('both original passages verified')


if __name__ == '__main__':
    main()
