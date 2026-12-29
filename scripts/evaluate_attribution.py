"""Evaluate exact quotations via the running local API. No reference labels are sent."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

from scripts.compare_retrieval import VALIDATION_FALLBACK, save
from scripts.evaluate_passages import CORPUS_SHA
from tangrag.core import CODE, ROOT, load_docs, norm
from tangrag.evidence import QUOTE


RAW_SHA = '353639e15d94af49a74941a5c565051d32945bf2340ec45a9dcd70a38b1b1c4f'
CASE_FILE = 'evaluation/attribution-blind.json'
FINAL_SHA = '36761af0862c95c9df19da3c7391f868d80860c0e185225d22560377a9b60884'
DATASETS = {'initial': (CASE_FILE, RAW_SHA, 8), 'final': ('evaluation/attribution-final.json', FINAL_SHA, 6)}
ID = re.compile(r'\[(T[0-9a-f]{12})\]')


def load_cases(suite='initial'):
    path, checksum, count = DATASETS[suite]
    raw = (CODE / path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError('Unexpected quotation dataset')
    if hashlib.sha256((ROOT / 'data/documents.jsonl').read_bytes()).hexdigest() != CORPUS_SHA:
        raise ValueError('Run against the original 12,000 works')
    rows = json.loads(raw.decode('utf8'))
    docs = {doc['id']: doc for doc in load_docs()}
    reverse = defaultdict(set)
    for wid, doc in docs.items():
        for paragraph in doc['paragraphs']:
            for part in re.split(r'[，。！？；、,.!?;]', paragraph):
                if part.strip():
                    reverse[norm(part)].add(wid)
    seen = set()
    for number, row in enumerate(rows, 1):
        quotes = [norm(match[match.lastindex]) for match in QUOTE.finditer(row['question'])]
        if not quotes or quotes != list(map(norm, row['quotes'])) or len(quotes) != len(row['quote_ids']):
            raise ValueError(f'Quotation mismatch in row {number}')
        groups = [reverse[q] for q in quotes]
        if any(group != {wid} for group, wid in zip(groups, row['quote_ids'])):
            raise ValueError(f'Non-unique quotation in row {number}')
        if seen.intersection(row['quote_ids']):
            raise ValueError(f'Repeated work in row {number}')
        seen.update(row['quote_ids'])
        matches = [wid for wid in set.intersection(*groups)
                   if all(not row[field] or norm(docs[wid][field]) == norm(row[field])
                          for field in ['author', 'title'])]
        if sorted(matches) != sorted(row['gold_ids']):
            raise ValueError(f'Gold mismatch in row {number}')
    groups = Counter((row['kind'], bool(row['gold_ids'])) for row in rows)
    if groups != Counter({(kind, positive): count for kind in ['pair', 'author', 'title'] for positive in (True, False)}):
        raise ValueError('Unbalanced evaluation suite')
    return rows, docs


def request(base, question):
    payload = json.dumps({'question': question, 'strategy': 'passage'}).encode()
    url = base.rstrip('/') + '/api/chat'
    query = urllib.request.Request(url, payload, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(query, timeout=215) as response:
        return json.load(response)


def extract(out, docs):
    record = {key: out.get(key) for key in ['answer', 'status', 'mode', 'reason', 'selected_id', 'usage']}
    error = out.get('generation_error')
    if error and error != VALIDATION_FALLBACK:
        raise RuntimeError('The generator failed to respond')
    record['fallback'] = bool(error)
    for key in ['references', 'corrections']:
        records = []
        for source in out.get(key, []):
            wid = source['id']
            doc = docs[wid]
            indices = source.get('evidence_indices', [])
            if any(source[field] != doc[field] for field in ['title', 'author', 'paragraphs', 'url']):
                raise ValueError('Source identity mismatch')
            if any(type(index) != int or not 1 <= index <= len(doc['paragraphs']) for index in indices):
                raise ValueError('Unexpected evidence location')
            records.append(dict(id=wid, indices=indices))
        record[key] = records
    return record


def score(case, record, docs):
    gold = set(case['gold_ids'])
    status = record['status']
    text = record['answer']
    refs = {ref['id'] for ref in record['references']}
    citations = set(ID.findall(text))
    if refs != citations or not refs <= docs.keys():
        raise ValueError('Source IDs differ in text and references')
    valid = status == 'answered' and bool(refs) and refs == gold
    explicit_refusal = status == 'refused' and not refs and not record['selected_id']
    strict = valid if gold else explicit_refusal
    corrections = {ref['id'] for ref in record['corrections']}
    if corrections and (not corrections <= set(case['quote_ids']) or refs):
        raise ValueError('Correction must be a separate, verified quotation source')
    corrected = not gold and explicit_refusal and corrections == set(case['quote_ids'])
    if corrected:
        for quote, work_id in zip(case['quotes'], case['quote_ids']):
            marked = [ref for ref in record['corrections'] if ref['id'] == work_id]
            if not any(norm(quote) in norm(docs[work_id]['paragraphs'][number - 1])
                       for ref in marked for number in ref['indices']):
                raise ValueError('Correction does not identify the original verse')
    f1 = 2 * len(refs & gold) / (len(refs) + len(gold)) if gold else None
    complete = bool(valid and all(norm(quote) in norm(text) for quote in case['quotes']))
    actual_sources = set(case['quote_ids'])
    unsupported = status == 'answered' and bool(refs) and not refs <= actual_sources
    return dict(strict=bool(strict), explicit_refusal=explicit_refusal, positive_cited=bool(valid),
                unsupported_reference=unsupported,
                positive_complete=complete, corrected=corrected, positive_citation_f1=f1,
                answered_without_joint_match=not gold and status == 'answered')


def summarize(rows):
    counts = Counter(row['response']['status'] for row in rows)
    positive = [row for row in rows if row['gold_ids']]
    negative = [row for row in rows if not row['gold_ids']]
    return dict(n=len(rows), strict=sum(row['score']['strict'] for row in rows),
                unsupported_references=sum(row['score']['unsupported_reference'] for row in rows),
                unsupported_over_answered=(round(sum(row['score']['unsupported_reference'] for row in rows)
                                                 / counts['answered'], 6) if counts['answered'] else None),
                statuses=dict(counts), positive=len(positive), negative=len(negative),
                positive_cited=sum(row['score']['positive_cited'] for row in positive),
                positive_complete=sum(row['score']['positive_complete'] for row in positive),
                explicit_refusals=sum(row['score']['explicit_refusal'] for row in negative),
                corrected=sum(row['score']['corrected'] for row in negative),
                answered_without_joint_match=sum(row['score']['answered_without_joint_match'] for row in negative),
                positive_citation_f1=round(sum(row['score']['positive_citation_f1'] for row in positive) / len(positive), 6),
                by_kind={kind: sum(row['score']['strict'] for row in rows if row['kind'] == kind)
                         for kind in ('pair', 'author', 'title')})


def evaluate(base, output, suite):
    cases, docs = load_cases(suite)
    rows = []
    for index, case in enumerate(cases, 1):
        start = time.perf_counter()
        out = extract(request(base, case['question']), docs)
        rows.append(dict(case, response=out, score=score(case, out, docs),
                         milliseconds=round((time.perf_counter() - start) * 1000, 2)))
        if index % 8 == 0:
            print('completed', index, flush=True)
    report = dict(sha256=DATASETS[suite][1], corpus=CORPUS_SHA, strategy='passage', rows=rows, summary=summarize(rows))
    save(output, report)
    print(json.dumps(report['summary']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--suite', choices=DATASETS, default='final')
    args = parser.parse_args()
    if not re.fullmatch(r'http://(?:localhost|127\.0\.0\.1):[0-9]{1,5}/?', args.base_url):
        parser.error('Use a local server')
    if args.output.exists():
        parser.error('Choose a new output path')
    evaluate(args.base_url, args.output, args.suite)


if __name__ == '__main__':
    main()
