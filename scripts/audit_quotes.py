"""Check all returned lines, including answers longer or shorter than one paragraph."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import re
from types import SimpleNamespace

from scripts.compare_grounding import SYSTEMS, lookup, score
from scripts.compare_retrieval import save
from scripts.evaluate_passages import dataset, SUITE_SHA
from tangrag.core import CODE, load_docs
from tangrag.text import norm


def segments(text):
    # Some JSON replies spell out the two characters "\n" between paragraphs.
    text = text.replace(r'\n', '\n').replace(r'\r', '\r')
    return [piece.strip() for piece in re.split(r'[，。？！；、,.;?!\r\n]+', text) if piece.strip()]


def audit_item(record, case, work, mode, normalize_passages=False):
    quote = record['quote']
    if mode == 'verified':
        # Use the entire displayed answer, not the one primary paragraph extracted for the original test.
        quote = record['raw'].partition('\n')[2]
    attributed = record['score']['attribution']
    if mode == 'verified' and attributed and f"[{work['id']}]" not in record['raw']:
        raise ValueError('Source identifier not present in the displayed response')
    words = segments(quote) if attributed else []
    source = {line for paragraph in work['paragraphs'] for line in segments(paragraph)}
    normalized = set(map(norm, source))
    other = [line for line in words if line not in source]
    different = [line for line in words if norm(line) not in normalized]
    cited = set()
    if words:
        if normalize_passages:
            words = [norm(word) for word in words]
        for i, paragraph in enumerate(work['paragraphs'], 1):
            stanza = segments(paragraph)
            if normalize_passages:
                stanza = [norm(line) for line in stanza]
            if stanza and any(stanza == words[pos:pos + len(stanza)] for pos in range(len(words))):
                cited.add(i)
    target = set(case['supporting_paragraphs'])
    return dict(correct_attribution=attributed, lines=len(words), non_identical=other,
                unmatched_normalized=different, every_line_exact=bool(words and not other),
                every_line_normalized=bool(words and not different),
                paragraphs=sorted(cited), missing=sorted(target - cited), additional=sorted(cited - target),
                has_a_complete_paragraph=bool(cited), covers_all=target <= cited,
                exact_set=target == cited)


def paired(records):
    """Exploratory exact two-sided McNemar test on discordant pairs."""
    counts = Counter((r['retrieval']['covers_all'], r['verified']['covers_all']) for r in records)
    b, c = counts[True, False], counts[False, True]
    n = b + c
    probability = min(1, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return dict(both=counts[True, True], neither=counts[False, False], generation_only=b,
                extraction_only=c, exact_two_sided_p=round(probability, 6))


def audit(rows, cases, docs, multi=False, normalize_passages=False):
    index = lookup(list(docs.values()))
    records = []
    for row, case in zip(rows, cases, strict=True):
        if row['question'] != case['question'] or row['gold_ids'] != case['gold_ids']:
            raise ValueError('Question or expected source changed')
        wid, = case['gold_ids']
        verified = dict(question=case['question'], expected=wid, needed=case['supporting_paragraphs'])
        for mode in SYSTEMS:
            item = row[mode]
            if item['score'] != score(item, case, index):
                raise ValueError('Original scores could not be reconstructed')
            verified[mode] = audit_item(item, case, docs[wid], mode, normalize_passages)
        records.append(verified)
    summary = {}
    for mode in SYSTEMS:
        items = [row[mode] for row in records]
        totals = Counter(n=len(items))
        for name in ['correct_attribution', 'every_line_exact', 'every_line_normalized',
                     'has_a_complete_paragraph', 'covers_all', 'exact_set', 'lines']:
            totals[name] = sum(row[name] for row in items)
        for field in ['paragraphs', 'missing', 'additional', 'non_identical', 'unmatched_normalized']:
            totals[field] = sum(len(row[field]) for row in items)
        totals['necessary'] = sum(len(row['needed']) for row in records)
        totals['recovered'] = totals['necessary'] - totals['missing']
        summary[mode] = dict(totals)
    if multi:
        return dict(summary=summary, rows=records, sha256=SUITE_SHA, paired=paired(records),
                    normalized_passages=normalize_passages,
                    scope='One to four supporting paragraphs requested. Check all displayed lines against '
                          'the original work. Ignore punctuation and escaped newlines. Passages use '
                          + ('simplified characters.' if normalize_passages else 'original characters.'))
    return dict(summary=summary, rows=records, sha256=SUITE_SHA,
                scope='Post-hoc line audit of the same responses. Exact characters, ignoring sentence punctuation. '
                      'The two generative controls were prompted for one couplet. The website may show several.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=CODE / 'evaluation/final-grounding.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--normalize-passages', action='store_true',
                        help='Also accept simplified characters for full-paragraph matching in the multi condition')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Please choose a new output file')
    docs = {work['id']: work for work in load_docs()}
    engine = SimpleNamespace(docs=list(docs.values()), by_id=docs)
    original = json.loads(args.source.read_text(encoding='utf8'))
    if original['sha256'] != SUITE_SHA or original['smoke']:
        raise ValueError('Use a complete paired experiment')
    if args.normalize_passages and not original.get('multi'):
        parser.error('Use the multi-paragraph experiment for this sensitivity check')
    result = audit(original['rows'], dataset(engine, 'blind'), docs, multi=original.get('multi', False),
                   normalize_passages=args.normalize_passages)
    save(args.output, result)
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
