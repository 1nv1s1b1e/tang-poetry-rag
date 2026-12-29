"""Verify final web responses, original records and long-context archives without a backend."""
import json
import hashlib
import re

from scripts.accept_long import POSITIONS, summarize as acceptance_summary, tag
from scripts.evaluate_attribution import load_cases as quote_cases, score as quotation_score
from scripts.evaluate_long_pairs import pairs, SUITES, summarize, verify_measurement
from scripts.verify_dialogue import replay
from scripts.check_service import audit_response, examples as exercise_examples
from scripts.evaluate_dialogue import SUITES as DIALOGUES
from scripts.evaluate_terms import verified_cases as literal_cases
from scripts.compare_grounding import lookup, score as grounding_score, totals, SYSTEMS
from scripts.evaluate_passages import dataset, SUITE_SHA
from scripts.audit_quotes import audit as quote_audit
from scripts.check_fresh import verify as verify_fresh
from tangrag.core import CODE, ROOT, load_docs, COMMIT, PINNED
from tangrag.evaluation import explicit_evidence
from tangrag.passages import file_sha, PassageIndex
from tangrag.text import norm


def read(name):
    return json.loads((CODE / 'evaluation' / (name + '.json')).read_text(encoding='utf8'))


def sources(docs):
    raw_count = 0
    checks = json.loads((CODE / 'data/checksums.json').read_text(encoding='utf8'))
    if checks['commit'] != COMMIT or len(checks['files']) != 58:
        raise ValueError('Wrong source revision')
    verified = set()
    grouped = {}
    for wid, doc in docs.items():
        grouped.setdefault(doc['source_file'], []).append((wid, doc))
    for name, digest in checks['files'].items():
        path = ROOT / 'data/raw' / name
        if file_sha(path) != digest:
            raise ValueError('Source hash mismatch')
        text = path.read_text(encoding='utf8')
        records = json.loads(text)
        raw_count += len(records)
        body = text.splitlines()
        line_numbers = [number for number, line in enumerate(body, 1) if re.match(r'^\s*"author"\s*:', line)]
        for wid, doc in grouped.get(name, []):
            source = records[doc['record_index']]
            for field in ('author', 'title', 'paragraphs'):
                if source[field] != doc[field]:
                    raise ValueError('Original text differs')
            original = '\n'.join([source['author'], source['title'], *source['paragraphs']])
            if 'T' + hashlib.sha256(original.encode()).hexdigest()[:12] != wid:
                raise ValueError('Work ID mismatch')
            line = line_numbers[doc['record_index']]
            expected = PINNED + '%E5%85%A8%E5%94%90%E8%AF%97/' + name + f'#L{line}'
            if doc['source_line'] != line or doc['url'] != expected or doc['source_id'] != source['id']:
                raise ValueError('Incorrect source link')
            verified.add(wid)
    if verified != docs.keys() or len(docs) != 12000 or raw_count != 57607:
        raise ValueError('Unexpected number of works')
    passages = PassageIndex(ROOT, list(docs.values()))
    if len(passages.vectors) != 56236:
        raise ValueError('Expected 56,236 passages')
    print('Source files', len(checks['files']), 'records', raw_count, 'verified URLs', len(verified),
          'paragraphs', len(passages.vectors))


def compare_runs(docs):
    named = set()
    for suite in SUITES:
        group = pairs(docs, suite)
        names = [norm(work['title']) for row in group for work in row['works']]
        if any(name in named for name in names) or len(set(names)) != len(names):
            raise ValueError('Long-context work title reused')
        named.update(names)
    for key, suite in [('baseline', 'pairs'), ('pilot', 'transfer'), ('reviewed', 'transfer'),
                       ('release', 'transfer')]:
        archive = read('final-long-' + key)
        if SUITES[suite] != archive['sha256'] or archive['smoke']:
            raise ValueError('Unexpected benchmark')
        for case, row in zip(pairs(docs, suite), archive['rows'], strict=True):
            if row['question'] != case['question'] or row['targets'] != case['works']:
                raise ValueError('Long-context targets changed')
            points = {cell['where']: cell for cell in row['trials']}
            if len(points) != 4 or set(points) != set(POSITIONS + ['short']):
                raise ValueError('Incorrect placements')
            for where, item in points.items():
                if item['matches'] != verify_measurement(item, row['targets'], docs):
                    raise ValueError('Long passage grading mismatch')
                if where != 'short' and item['usage']['prompt_tokens'] <= 32768:
                    raise ValueError('Short input counted as long')
                if key != 'baseline' and where != 'short':
                    first = points['short']['input_sha256']
                    if item['trace'].get('review_sha256') != first:
                        raise ValueError('The review did not use the short reference input')
        if summarize(archive['rows']) != archive['summary']:
            raise ValueError('Long-context summary mismatch')
        print('Long comparison', key, [(where, result['both']) for where, result in archive['summary'].items()])


def acceptance(docs, checked=False, suite='acceptance'):
    name = 'fresh' if suite == 'fresh' else ('checked' if checked else 'acceptance')
    report = read('final-long-' + name)
    if bool(report.get('check_terms')) != checked:
        raise ValueError('Term verification flag mismatch')
    if report['sha256'] != SUITES[suite] or report['suite'] != suite:
        raise ValueError('Unexpected paired acceptance suite')
    for case, row in zip(pairs(docs, suite), report['rows'], strict=True):
        if case['question'] != row['question'] or case['works'] != row['targets']:
            raise ValueError('Wrong question')
        short, = row['short']
        for key in ('unmarked', 'marked'):
            if sorted(cell['where'] for cell in row[key]) != sorted(POSITIONS):
                raise ValueError('Missing paired placement')
            for item in [short, *row[key]]:
                if item != tag(dict(item), case, docs):
                    raise ValueError('Selection or citation mismatch')
                if item['where'] != 'short':
                    if item['trace']['review_sha256'] != short['input_sha256']:
                        raise ValueError('Short review input mismatch')
                    trace = item['trace']
                    chosen = trace['reviewed']
                    if 'literal' in trace:
                        targets = [docs[work['id']] for work in case['works']]
                        expected = explicit_evidence(case['question'], targets)
                        if not checked or expected != (trace['literal']['phrase'], trace['literal']['positions']):
                            raise ValueError('Unsupported phrase correction')
                        chosen = trace['literal']['positions']
                    if chosen != item['passage_ids'] and trace['has_passages']:
                        raise ValueError('Wrong review output')
        for before, after in zip(row['unmarked'], row['marked'], strict=True):
            if (before['where'], before['offset'], before['works']) != (after['where'], after['offset'], after['works']):
                raise ValueError('Long comparison is not paired')
    if report['summary'] != acceptance_summary(report['rows']):
        raise ValueError('Long-pair summary mismatch')
    for name, stats in report['summary'].items():
        label = 'Fresh' if suite == 'fresh' else ('Regression' if checked else 'Acceptance')
        print(label, name, 'n', stats['n'],
              'initial', stats['initial_both'], 'both', stats['complete'])


def web_checks(docs):
    data = read('final-service')
    if (not data['passed'] or data['mode'] != 'complete' or len(data['examples']) != 8
            or set(data['dialogue']) != set(DIALOGUES) or len(data['terms']) != 56
            or len(data['attribution']) != 36 or data['corpus_documents'] != len(docs)
            or data['passages'] != 56236):
        raise ValueError('Incomplete acceptance test')
    saved = iter(data['examples'])

    def answer(payload):
        item = next(saved)
        if item['question'] != payload['question']:
            raise ValueError('Question changed in web examples')
        audit_response(item['answer'], docs)
        if not item['passed'] or 'session_id' in item['answer']:
            raise ValueError('Check failed or still contains a session ID')
        return item['answer']

    for actual, expected in zip(exercise_examples(answer, docs, True), data['examples'], strict=True):
        if not actual['passed'] or actual['kind'] != expected['kind']:
            raise ValueError('Incorrect demo example')
    for suite, trial in data['dialogue'].items():
        if trial['suite'] != suite or trial['strategy'] != 'passage':
            raise ValueError('Unexpected dialogue suite')
        audited = replay(trial)
        if audited['turns']['passed'] != audited['turns']['total']:
            raise ValueError('Failed conversation')
    expected_terms = [item for extra in (None, 'terms-holdout', 'terms-check') for item in literal_cases(extra)]
    for row, case in zip(data['terms'], expected_terms, strict=True):
        if (row['question'], row['gold_ids']) != (case['question'], case['gold_ids']):
            raise ValueError('Unexpected literal question or label')
        valid = ((row['status'] == 'answered' and set(row['cited']) == set(row['gold_ids']))
                 if row['gold_ids'] else (row['status'] == 'refused' and not row['cited']))
        if not row['passed'] or not valid:
            raise ValueError('Inconsistent literal result')
    for row, case in zip(data['attribution'], quote_cases('final')[0], strict=True):
        if any(row[field] != value for field, value in case.items()):
            raise ValueError('Unexpected attribution question or label')
        if row['score'] != quotation_score(row, row['response'], docs) or not row['score']['strict']:
            raise ValueError('Wrong verification outcome')
        if not row['gold_ids'] and not row['score']['corrected']:
            raise ValueError('Missing attribution correction')
    print('Demo examples', len(data['examples']), 'dialogue turns',
          sum(record['turns']['passed'] for record in data['dialogue'].values()),
          'term checks', len(data['terms']), 'quotation checks', len(data['attribution']))


def grounding(docs, multi=False):
    from types import SimpleNamespace
    archive = read('final-grounding-multi' if multi else 'final-grounding')
    engine = SimpleNamespace(docs=list(docs.values()), by_id=docs)
    index = lookup(engine.docs)
    cases = dataset(engine, 'blind')
    if (archive['smoke'] or archive['sha256'] != SUITE_SHA or archive.get('multi', False) != multi
            or archive['summary'] != totals(archive['rows'])):
        raise ValueError('Wrong paired report')
    for question, row in zip(cases, archive['rows'], strict=True):
        if row['question'] != question['question'] or row['gold_ids'] != question['gold_ids']:
            raise ValueError('Mismatch between paired items')
        for mode in SYSTEMS:
            result = row[mode]
            if result['score'] != grounding_score(result, question, index):
                raise ValueError('Incorrect grounding score')
            if mode != 'verified':
                if (len(result['candidate_ids']) != (5 if mode == 'retrieval' else 0)
                        or len(set(result['candidate_ids'])) != len(result['candidate_ids'])
                        or not set(result['candidate_ids']) <= docs.keys()):
                    raise ValueError('Wrong candidate count')
                if result['status'] != 'malformed':
                    raw = json.loads(result['raw'])
                    if any(raw[field].strip() != result[field] for field in ('author', 'title', 'quote')):
                        raise ValueError('Generation changed after parsing')
            elif result['score']['verifiable'] and result['quote'] not in result['raw']:
                raise ValueError('Returned quotation is absent')
    rescored = quote_audit(archive['rows'], cases, docs, multi=multi)
    if rescored != read('final-line-audit-multi' if multi else 'final-line-audit'):
        raise ValueError('Wrong line-level metrics')
    if multi:
        alternate = quote_audit(archive['rows'], cases, docs, multi=True, normalize_passages=True)
        if alternate != read('final-line-audit-normalized'):
            raise ValueError('Normalized evidence coverage changed')
        print('Paired full coverage', rescored['paired'], 'simplified', alternate['paired'])
    print('Correct title and every quoted line in source',
          {name: data['every_line_exact'] for name, data in rescored['summary'].items()})


def main():
    docs = {item['id']: item for item in load_docs()}
    sources(docs)
    compare_runs(docs)
    acceptance(docs)
    acceptance(docs, checked=True)
    acceptance(docs, checked=True, suite='fresh')
    grounding(docs)
    grounding(docs, multi=True)
    web_checks(docs)
    fresh = read('final-fresh-web')
    verify_fresh(fresh, docs)
    print('Long comparisons over HTTP', fresh['summary'])


if __name__ == '__main__':
    main()
