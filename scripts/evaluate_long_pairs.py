"""Compare the same two poems alone and under three different long-context placements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter

from tokenizers import Tokenizer
from scripts.compare_retrieval import save
from tangrag.core import CODE, load_docs, norm
from tangrag.evaluation import compare_passages, tokenizer_file, place_targets, numbered_block, marked_block


SHA = '820c505ff49095a98a244ae1f18534847ff334d396f5f5ff7b2d699288621075'
TRANSFER_SHA = '79af88cee6da9e32dae29a3dc5bae1295f10f0692e86cd8126e2e4d1f72d923e'
ACCEPT_SHA = 'bbe010e460451d129f7ea2322a32992c24a64796176368317cf8644110f76fb0'
FRESH_SHA = '91ed12406c8b0ac1e824b1bbceab4a65a5b573a2385e9f12a7d3fa49aa56f942'
SUITES = {'pairs': SHA, 'transfer': TRANSFER_SHA, 'acceptance': ACCEPT_SHA, 'fresh': FRESH_SHA}
PLACEMENTS = ('short', 'early', 'middle', 'late')
SEED = 20261229


def pairs(docs, suite='pairs'):
    raw = (CODE / f'evaluation/long-{suite}.json').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SUITES[suite]:
        raise ValueError('Changed comparison questions')
    cases = json.loads(raw.decode('utf8'))
    used = set()
    for case in cases:
        if len(case['works']) != 2:
            raise ValueError('Each question must specify two poems')
        for target in case['works']:
            work = docs[target['id']]
            if work['id'] in used or any(target[field] != work[field] for field in ('title', 'author')):
                raise ValueError('Repeated or incorrectly attributed work')
            used.add(work['id'])
            if norm(work['author']) + norm(work['title']) not in norm(case['question']):
                raise ValueError('Question does not identify the work')
            for paragraph, text in zip(target['valid_paragraphs'], target['evidence'], strict=True):
                if not 1 <= paragraph <= len(work['paragraphs']) or work['paragraphs'][paragraph-1] != text:
                    raise ValueError('Incorrect evidence')
    return cases


def block(doc):
    return numbered_block(doc)


def pool(tokenizer, documents, targets):
    forbidden = {doc['id'] for doc in targets}
    size = sum(len(tokenizer.encode(block(doc)).ids) for doc in targets)
    records = []
    for item in documents:
        if item['id'] not in forbidden:
            added = len(tokenizer.encode(block(item)).ids)
            if added > 800:
                continue
            records.append(item)
            size += added
            if size >= 35400:
                break
    if size < 35400:
        raise ValueError('Insufficient distractors')
    return records


def measure(question, targets, fillers, where, review=False, retain=True, retry=False, marked=False,
            precise=False, check_terms=False):
    order, offset = place_targets(targets, fillers, where)
    positions = {work['id']: index for index, work in enumerate(targets, 1)}
    material = '\n'.join(marked_block(work, positions[work['id']]) if marked and work['id'] in positions
                         else block(work) for work in order)
    start = perf_counter()
    trace = {}
    prompt, answer, refs, usage, reading_usage, ok = compare_passages(
        question, material, targets, review=review and where != 'short', trace=trace,
        retain=retain, retry_reading=retry, precise=precise, check_terms=check_terms)
    latency = perf_counter() - start
    if not usage or not usage.get('prompt_tokens'):
        raise RuntimeError('No token usage from inference backend')
    if [ref['id'] for ref in refs] != [doc['id'] for doc in targets]:
        raise ValueError('Reference order changed')
    indices = [ref.get('evidence_indices', [None])[0] for ref in refs]
    return dict(where=where, offset=offset, works=len(order), usage=usage, reading_usage=reading_usage,
                input_sha256=hashlib.sha256(prompt.encode()).hexdigest(), seconds=round(latency, 3),
                passage_ids=indices, valid=ok, answer=answer, trace=trace)


def verify_measurement(item, targets, docs):
    results = []
    for index, target in zip(item['passage_ids'], targets, strict=True):
        work = docs[target['id']]
        if type(index) is int:
            if (not 1 <= index <= len(work['paragraphs']) or work['paragraphs'][index-1] not in item['answer']
                    or '[' + target['id'] + ']' not in item['answer']):
                raise ValueError('Returned passage is not in the source')
        results.append(bool(item['valid'] and index in target['valid_paragraphs']))
    return results


def summarize(rows):
    summary = {}
    for where in PLACEMENTS:
        values = [cell for row in rows for cell in row['trials'] if cell['where'] == where]
        lengths = [cell['usage']['prompt_tokens'] for cell in values]
        if not lengths:
            raise ValueError('Missing placement')
        summary[where] = dict(n=len(values), low=min(lengths), high=max(lengths),
                              over_32k=sum(number > 32768 for number in lengths),
                              valid=sum(cell['valid'] for cell in values),
                              both=sum(all(cell['matches']) for cell in values),
                              matched=sum(sum(cell['matches']) for cell in values))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--suite', choices=SUITES, default='pairs')
    parser.add_argument('--review', action='store_true', help='Recheck only the requested works, save both selections')
    parser.add_argument('--legacy-guard', action='store_true', help='Use the pre-release guard that blocked all quotes')
    parser.add_argument('--retry-reading', action='store_true', help='Try a single paraphrase after failed validation')
    args = parser.parse_args()
    tmp = args.output.with_suffix('.partial')
    if args.output.exists() or tmp.exists():
        parser.error('Please provide a new output path')
    docs = {doc['id']: doc for doc in load_docs()}
    cases = pairs(docs, args.suite)
    tokenizer = Tokenizer.from_file(str(tokenizer_file()))
    ordered = list(docs.values())
    random.Random(SEED).shuffle(ordered)
    rows = []
    for number, case in enumerate(cases[:1] if args.smoke else cases):
        targets = [docs[entry['id']] for entry in case['works']]
        distractors = pool(tokenizer, ordered, targets)
        row = {'question': case['question'], 'targets': case['works'], 'trials': []}
        first = number % len(PLACEMENTS)
        for where in PLACEMENTS[first:] + PLACEMENTS[:first]:
            record = measure(case['question'], targets, distractors, where, args.review, not args.legacy_guard,
                             args.retry_reading)
            record['matches'] = verify_measurement(record, case['works'], docs)
            row['trials'].append(record)
            print(number+1, where, 'input', record['usage']['prompt_tokens'],
                  'valid', record['valid'], 'hits', sum(record['matches']), flush=True)
            save(tmp, {'rows': rows + [row]})
        rows.append(row)
    summary = summarize(rows)
    save(args.output, dict(sha256=SUITES[args.suite], seed=SEED,
                           summary=summary, rows=rows, smoke=args.smoke, review=args.review, suite=args.suite,
                           legacy_guard=args.legacy_guard, retry_reading=args.retry_reading,
                           model=os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M').split('/')[-1],
                           temperature=0))
    tmp.unlink(missing_ok=True)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
