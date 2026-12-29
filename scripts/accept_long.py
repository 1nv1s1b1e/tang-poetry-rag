"""Paired long-context test. The initial and two-poem checks are scored separately."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
from statistics import median

from tokenizers import Tokenizer

from scripts.compare_retrieval import save
from scripts.evaluate_long_pairs import (pairs, pool, measure, verify_measurement, tokenizer_file,
                                         SEED, SUITES)
from tangrag.core import load_docs, norm
from tangrag.evaluation import comparison_targets


POSITIONS = ['early', 'middle', 'late']


def count_correct(nums, targets):
    return sum(num in work['valid_paragraphs'] for num, work in zip(nums, targets, strict=True)) if nums else 0


def tag(cell, case, docs):
    targets = case['works']
    cell['matches'] = verify_measurement(cell, targets, docs)
    cell['initial_hits'] = count_correct(cell['trace']['initial'], targets)
    cell['review_hits'] = count_correct(cell['trace']['reviewed'], targets)
    cell['displayed_hits'] = count_correct(cell['passage_ids'], targets)
    if cell['where'] != 'short' and cell['usage']['prompt_tokens'] <= 32768:
        raise ValueError('Backend did not report a full long input')
    return cell


def summarize(rows):
    summary = {}
    for name in ['short', 'unmarked', 'marked']:
        subset = [item for row in rows for item in row[name]]
        lengths = [item['usage']['prompt_tokens'] for item in subset]
        summary[name] = dict(n=len(subset), min_tokens=min(lengths), max_tokens=max(lengths),
                             median_seconds=round(median(item['seconds'] for item in subset), 3),
                             initial_both=sum(item['initial_hits'] == 2 for item in subset),
                             reviewed_both=sum(item['review_hits'] == 2 for item in subset),
                             displayed_both=sum(item['displayed_hits'] == 2 for item in subset),
                             format_pass=sum(item['valid'] for item in subset),
                             complete=sum(all(item['matches']) for item in subset),
                             retries=sum('retry_usage' in item['trace'] for item in subset),
                             initial_by_position=dict(Counter(item['where'] for item in subset
                                                              if item['initial_hits'] == 2)),
                             decisions=dict(Counter(item['trace'].get('decision', 'direct') for item in subset)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=['acceptance', 'fresh'], default='acceptance')
    parser.add_argument('--check-terms', action='store_true', help='Also check uniquely occurring explicit phrases')
    args = parser.parse_args()
    path = args.output
    checkpoint = path.with_suffix('.pending')
    if path.exists() or checkpoint.exists():
        parser.error('Use a new output file')
    docs = {doc['id']: doc for doc in load_docs()}
    normalized = {wid: (norm(doc['title']), norm(doc['author'])) for wid, doc in docs.items()}
    cases = pairs(docs, args.suite)
    used = {entry['id'] for group in SUITES if group != args.suite
            for item in pairs(docs, group) for entry in item['works']}
    tokenizer = Tokenizer.from_file(str(tokenizer_file()))
    ordered = list(docs.values())
    random.Random(SEED).shuffle(ordered)
    rows = []
    for index, case in enumerate(cases):
        targets = comparison_targets(case['question'], list(docs.values()), normalized)
        if [item['id'] for item in targets] != [entry['id'] for entry in case['works']]:
            raise ValueError('Could not resolve named works')
        if used.intersection(doc['id'] for doc in targets):
            raise ValueError('Evaluation work already seen')
        distractors = pool(tokenizer, ordered, targets)
        entry = dict(question=case['question'], targets=case['works'], marked=[], unmarked=[], short=[])
        initial = measure(case['question'], targets, distractors, 'short', retry=True, precise=True)
        entry['short'].append(tag(initial, case, docs))
        offset = index % len(POSITIONS)
        for number, where in enumerate(POSITIONS[offset:] + POSITIONS[:offset]):
            order = ['unmarked', 'marked'] if (number + index) % 2 == 0 else ['marked', 'unmarked']
            for strategy in order:
                result = measure(case['question'], targets, distractors, where, review=True, retry=True,
                                 marked=strategy == 'marked', precise=True, check_terms=args.check_terms)
                entry[strategy].append(tag(result, case, docs))
                print(index + 1, where, strategy, 'input', result['usage']['prompt_tokens'],
                      'initial', result['initial_hits'], 'check', result['review_hits'],
                      'full answer', all(result['matches']), flush=True)
                save(checkpoint, dict(rows=rows + [entry]))
        rows.append(entry)
    summary = summarize(rows)
    report = dict(suite=args.suite, sha256=SUITES[args.suite], seed=SEED, temperature=0, check_terms=args.check_terms,
                  model=os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M').split('/')[-1],
                  scope='Known titles. Same filler order. Only target boundary markers change in long first pass.',
                  rows=rows, summary=summary)
    save(path, report)
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
