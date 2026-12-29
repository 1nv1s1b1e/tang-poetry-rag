"""Reconstruct the tests and check the recorded scores offline without importing Torch."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.evaluate_attribution import DATASETS, load_cases, score, summarize
from scripts.selector_data import SEED, fingerprint, split_cases
from scripts.stress_selector import literal_predictions, suites
from scripts.train_selector import metrics
from tangrag.core import CODE, load_docs


def read(name):
    return json.loads((CODE / 'evaluation' / f'iteration8-{name}.json').read_text(encoding='utf8'))


def verify_quotes():
    seen = set()
    for suite in ('initial', 'final'):
        cases, docs = load_cases(suite)
        ids = {wid for case in cases for wid in case['quote_ids']}
        if seen.intersection(ids):
            raise ValueError('Reused work across quotation suites')
        seen |= ids
        versions = ['v7', 'pilot', 'v8'] if suite == 'initial' else ['v7', 'v8']
        for version in versions:
            report = read(suite + '-' + version)
            if report['sha256'] != DATASETS[suite][1]:
                raise ValueError('Wrong question set')
            for case, record in zip(cases, report['rows'], strict=True):
                if not all(record[key] == value for key, value in case.items()):
                    raise ValueError('Changed question')
                if score(case, record['response'], docs) != record['score']:
                    raise ValueError('Score mismatch')
            summary = summarize(report['rows'])
            if summary != report['summary']:
                raise ValueError('Summary mismatch')
            print(suite, version, summary['strict'], '/', summary['n'], 'unsupported',
                  summary['unsupported_references'], '/', summary['statuses']['answered'])
    return seen


def check_scores(cases, report):
    for index, (row, prediction) in enumerate(zip(cases, report['predictions'], strict=True)):
        if ((index, row['kind'], row['label']) != (prediction['case'], prediction['kind'], prediction['label'])
                or type(prediction['predicted']) is not int or not 0 <= prediction['predicted'] <= 4):
            raise ValueError('Prediction order or target mismatch')
    if metrics(report['predictions']) != report['summary']:
        raise ValueError('Incorrect label statistics')


def verify_adapter(seen):
    docs = load_docs()
    works = {doc['id']: doc for doc in docs}
    splits, reserved = split_cases(docs)
    distinct = [wid for rows in splits.values() for row in rows for wid in row['choices']]
    if len(set(distinct)) != len(distinct) or set(distinct) & (seen | reserved):
        raise ValueError('Data leakage across splits')
    checks = read('selector-checks')
    tests = suites(splits, works)
    if [row['choices'] for row in tests['natural']] != checks['natural_options']:
        raise ValueError('Changed distractor choice')
    for name, rows in tests.items():
        if fingerprint(rows) != checks['tests'][name] or literal_predictions(rows, works) != checks['controls'][name]:
            raise ValueError('Challenge definition mismatch')
        for model in ('base', 'lora-a', 'lora-b', 'lora-c'):
            check_scores(rows, checks['scores'][model][name])
    for seed, suffix in enumerate('abc', SEED):
        report = read('lora-' + suffix)
        if report['params']['train_seed'] != seed or not report['base_recheck']:
            raise ValueError('Unexpected seed or adapter state')
        for split, rows in splits.items():
            if fingerprint(rows) != report['dataset']['splits'][split]['sha256']:
                raise ValueError('Dataset mismatch')
        epoch = max(report['epochs'], key=lambda item: item['dev']['correct'])
        if report['chosen_epoch'] != epoch['epoch']:
            raise ValueError('Incorrect checkpoint selection')
        for key in ['baseline', 'tuned']:
            check_scores(splits['test'], report[key])
            model = 'lora-' + suffix if key == 'tuned' else 'base'
            if checks['scores'][model]['original']['predictions'] != report[key]['predictions']:
                raise ValueError('Rerun of the original order differs')
        if suffix == 'a':
            directory = Path(__file__).resolve().parents[1] / 'experiments/selector/adapter'
            with (directory / 'adapter_model.safetensors').open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != report['adapter_sha256']:
                    raise ValueError('Published adapter mismatch')
        print(seed, 'base', report['baseline']['summary']['correct'], 'LoRA', report['tuned']['summary']['correct'],
              'natural', checks['scores']['lora-' + suffix]['natural']['summary']['correct'])
    print('Different works in synthetic benchmark', len(distinct))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quotes-only', action='store_true')
    args = parser.parse_args()
    seen = verify_quotes()
    if not args.quotes_only:
        verify_adapter(seen)


if __name__ == '__main__':
    main()
