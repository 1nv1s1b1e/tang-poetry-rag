"""Re-score the multi-turn response archives against the pinned local corpus."""
import json

from scripts.evaluate_dialogue import ROOT, SUITES, evaluate, load_cases


def replay(archive):
    rows = iter(archive['details'])
    current = {}
    active_group = None

    def post(payload):
        nonlocal active_group
        row = next(rows)
        if row['group'] != active_group:
            current.clear()
            active_group = row['group']
        if row['question'] != payload['question'] or row['choice'] != payload.get('selected_id'):
            raise ValueError('Question or candidate choice diverged from the recorded conversation')
        if payload.get('session_id') != current.get(row['lane']):
            raise ValueError('Session mismatch')
        actual = dict(row['actual'])
        actual['session_id'] = current.setdefault(row['lane'], row['lane'])
        for key in ('options', 'references'):
            actual[key] = [{'id': wid} for wid in actual[key]]
        return actual

    rescored = evaluate(post, archive['suite'], archive['strategy'])
    if next(rows, None) is not None or rescored != archive:
        raise ValueError('Recomputed outcomes differ from the archive')
    return rescored


def main():
    seen_titles, seen_ids = set(), set()
    for suite in SUITES:
        works, _ = load_cases(suite)
        ids = {item['id'] for item in works.values()}
        if seen_ids.intersection(ids) or seen_titles.intersection(works):
            raise ValueError('Overlapping dialogue suites')
        seen_ids.update(ids)
        seen_titles.update(works)
        versions = ('v5', 'pilot', 'v6') if suite == 'transfer' else ('v5', 'v6')
        for version in versions:
            path = ROOT / 'evaluation' / f'iteration6-{suite}-{version}.json'
            report = json.loads(path.read_text(encoding='utf8'))
            if report['suite'] != suite or report['strategy'] != 'hybrid':
                raise ValueError(f'Unexpected suite or retrieval strategy in {path.name}')
            stats = replay(report)
            print(suite, version, 'turns', stats['turns'], 'sessions', stats['sessions'])
    print('Distinct works', len(seen_ids))


if __name__ == '__main__':
    main()
