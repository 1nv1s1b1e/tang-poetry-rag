"""Replay frozen term co-occurrence cases. Scores measure API status and citations only."""
import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
import urllib.request
from urllib.parse import urlsplit

from tangrag.core import CODE, ROOT, load_docs, norm


SHA256 = {
    'data/documents.jsonl': 'a7d4c61d1edc18610d97dc92300baf19208748f755b89596edae1e1d45f8728d',
    'evaluation/no-source.json': '1b2a1901320fabe0fe1fd48ebe91ff8549900f2384ef3ec40c26242f6583de43',
    'evaluation/with-source.json': '7e60bd894ecb98f05d94e2df2c3ef7d5b2d24d866b09365ab87cd26af8b415e8',
}
EXTRA_SETS = {
    'terms-holdout': 'df00db586a1ac8ec52cf24d723ce66745fe1db65b62ee9ebbbf713a5d156f8df',
    'terms-check': 'af7f45b1ab3e2440aa87884f790890c63aa2405c4c69a63302d3e988ddc479b2',
}
STATUSES = ('answered', 'refused', 'uncertain', 'clarify')
WORK_ID = r'T[0-9a-f]{12}'


def checksums(extra):
    if not extra:
        return SHA256
    return {'data/documents.jsonl': SHA256['data/documents.jsonl'],
            f'evaluation/{extra}.json': EXTRA_SETS[extra]}


def verified_cases(extra=None):
    for name, expected in checksums(extra).items():
        contents = ((CODE if name.startswith('evaluation/') else ROOT) / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {name}')
    docs = {d['id']: norm(''.join(d['paragraphs'])) for d in load_docs()}
    if len(docs) != 12000:
        raise ValueError('Expected 12000 unique works')
    cases = []
    sources = (extra,) if extra else ('no-source', 'with-source')
    for source in sources:
        rows = json.loads((CODE / 'evaluation' / f'{source}.json').read_text(encoding='utf8'))
        for index, case in enumerate(rows, 1):
            group = ('with-source' if case['gold_ids'] else 'no-source') if extra else source
            terms = re.findall('[“「"]([^”」"]+)[”」"]', case['question'])
            matches = [{wid for wid, text in docs.items() if norm_term in text}
                       for norm_term in map(norm, terms)]
            gold = sorted(set.intersection(*matches))
            if (terms != case['required_terms'] or list(map(len, matches)) != case['term_document_counts']
                    or len(gold) != case['joint_document_count'] or gold != case.get('gold_ids', [])
                    or bool(gold) != (group == 'with-source')):
                raise ValueError(f'Invalid gold: {group} #{index}')
            cases.append(dict(case, group=group, index=index, gold_ids=gold))
    return cases


def ask(base_url, question):
    payload = json.dumps({'question': question, 'strategy': 'rerank'}).encode()
    request = urllib.request.Request(base_url.rstrip('/') + '/api/chat', payload,
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.load(response)


def score(case, response):
    status = response.get('status')
    status = status if status in STATUSES else 'unverified'
    answer = response.get('answer') or ''
    refs = [r.get('id') for r in response.get('references') or []]
    refs = [wid if re.fullmatch(WORK_ID, wid or '') else None for wid in refs]
    citations = re.findall(r'\[(' + WORK_ID + r')\]', answer)
    gold = set(case['gold_ids'])
    valid = (status == 'answered' and bool(refs) and set(refs) == set(citations)
             and set(refs) <= gold and re.findall(r'\[(T[^\]\n]*)\]', answer) == citations)
    outcome = status
    if status == 'answered':
        outcome = ('valid_citations' if valid else 'invalid_citations') if gold else 'answered_without_match'
    review = status == 'unverified' or not answer.strip() or (
        status == 'refused' and bool(refs or citations))
    selected = response.get('selected_id')
    answer = re.sub(r'(?i)(?:\b[a-z]:[\\/]|/(?:home|Users|tmp|var|root)/)[^\n]*', '[路径已隐藏]', answer)
    if response.get('session_id'):
        answer = answer.replace(str(response['session_id']), '[会话已隐藏]')
    return dict(case, status=status, outcome=outcome, needs_review=review,
                answer=answer, reference_ids=refs, citation_ids=citations,
                selected_id=selected if re.fullmatch(WORK_ID, selected or '') else None,
                candidate_count=len(response.get('candidates') or []),
                option_count=len(response.get('options') or []),
                generation_error=bool(response.get('generation_error')),
                valid_citations=valid, full_coverage=valid and set(refs) == gold)


def evaluate(base_url, extra=None):
    details = []
    for case in verified_cases(extra):
        try:
            detail = score(case, ask(base_url, case['question']))
        except (OSError, HTTPException, ValueError, TypeError, AttributeError, KeyError) as exc:
            detail = score(case, {})
            detail['error_type'] = type(exc).__name__
        details.append(detail)
    summary = {'sha256': checksums(extra), 'strategy': 'rerank'}
    for group in ('no-source', 'with-source'):
        rows = [d for d in details if d['group'] == group]
        counts = {s: sum(d['status'] == s for d in rows) for s in (*STATUSES, 'unverified')}
        counts.update(total=len(rows), needs_review=sum(d['needs_review'] for d in rows),
                      generation_errors=sum(d['generation_error'] for d in rows))
        if group == 'no-source':
            counts['answered_without_match'] = sum(d['outcome'] == 'answered_without_match' for d in rows)
        else:
            multi = [d for d in rows if len(d['gold_ids']) > 1]
            counts.update(valid_citations=sum(d['valid_citations'] for d in rows),
                          invalid_citations=sum(d['outcome'] == 'invalid_citations' for d in rows),
                          full_coverage=sum(d['full_coverage'] for d in rows),
                          multi_total=len(multi),
                          multi_full_coverage=sum(d['full_coverage'] for d in multi))
        summary[group] = counts
    return {'summary': summary, 'details': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--extra', choices=EXTRA_SETS, help='Evaluate one of the additional question sets')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1', '::1'):
        parser.error('Expected a local HTTP service')
    if args.output.exists():
        parser.error('Choose a new output path to preserve existing results')
    result = evaluate(args.base_url, args.extra)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
