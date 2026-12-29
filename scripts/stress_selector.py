"""Stress-test the saved LoRA selector on rotations, omitted evidence and natural wording."""
import argparse
import json
from pathlib import Path
import random

from scripts.evaluate_attribution import load_cases
from scripts.selector_data import SEED, fingerprint, prepare, matches
from scripts.train_selector import device_for_job, dump, encode, metrics, read_model, score, seed_training
from tangrag.core import load_docs, norm


def hard_cases(all_rows, works, original_cases):
    used = {wid for rows in all_rows.values() for case in rows for wid in case['choices']}
    quoted = {wid for case in original_cases for wid in case['quote_ids']}
    if used & quoted:
        raise ValueError('Question also used by a synthetic example')
    excluded = used | quoted
    wanted_titles = {norm(works[wid]['title']) for wid in excluded}
    rest = [doc for wid, doc in works.items() if wid not in excluded and len(doc['text']) < 110
            and norm(doc['title']) not in wanted_titles]
    rng = random.Random(SEED)
    rng.shuffle(rest)
    rows = []
    used_extra = set()
    characters = {doc['id']: set(norm(doc['text'])) for doc in rest}
    for case in original_cases:
        choices = list(dict.fromkeys(case['quote_ids']))
        if case['title'] and not case['gold_ids']:
            alternative = next((doc for doc in rest if norm(doc['title']) == norm(case['title'])
                                and doc['id'] not in used_extra), None)
            if alternative:
                choices.append(alternative['id'])
                used_extra.add(alternative['id'])
        query = set(norm(case['question']))
        candidates = (doc for doc in rest if doc['id'] not in used_extra)
        close = sorted(candidates,
                       key=lambda doc: (bool(case['author'] and norm(case['author']) == norm(doc['author'])),
                                        len(characters[doc['id']] & query)), reverse=True)
        for doc in close:
            if len(choices) == 4:
                break
            if doc['id'] not in choices:
                choices.append(doc['id'])
                used_extra.add(doc['id'])
        if len(choices) != 4:
            raise ValueError('Insufficient distractors')
        rng.shuffle(choices)
        if case['gold_ids']:
            gold, = case['gold_ids']
            correct = choices.index(gold) + 1
        else:
            correct = 0
        rows.append(dict(case, choices=choices, label=correct))
    return rows


def rotate(rows, shift):
    changed = []
    for row in rows:
        choices = row['choices'][shift:] + row['choices'][:shift]
        label = (row['label'] - 1 - shift) % 4 + 1 if row['label'] else 0
        changed.append(dict(row, choices=choices, label=label))
    return changed


def omitted(rows, spares):
    extra = iter(doc for entry in spares for doc in entry['choices'])
    changed = []
    for row in rows:
        if row['label']:
            choices = row['choices'].copy()
            choices[row['label'] - 1] = next(extra)
            changed.append(dict(row, choices=choices, label=0))
    return changed


def literal_predictions(rows, works):
    trial = []
    for index, row in enumerate(rows):
        candidates = [pos for pos, wid in enumerate(row['choices'], 1) if matches(row, works[wid])]
        if len(candidates) > 1:
            raise ValueError('Ambiguous test')
        trial.append(dict(case=index, kind=row['kind'], label=row['label'],
                          predicted=next(iter(candidates), 0)))
    result = metrics(trial)
    if result['correct'] != len(trial):
        raise ValueError('Test generation failed exact check')
    return result


def suites(splits, works):
    natural, _ = load_cases('final')
    test = splits['test']
    fixed = hard_cases(splits, works, natural)
    negative = [row for row in test if row['label'] == 0]
    cases = {'original': test, 'rotated': rotate(test, 1), 'missing': omitted(test, negative),
             'natural': fixed}
    for shift in (1, 2, 3):
        cases[f'natural_rotation_{shift}'] = rotate(fixed, shift)
    return cases


def run(args):
    from peft import PeftModel
    import torch
    import hashlib
    seed_training(SEED)
    device = device_for_job()
    args.output.mkdir(parents=True, exist_ok=False)
    splits, _ = prepare(args.output / 'data')
    works = {doc['id']: doc for doc in load_docs()}
    tests = suites(splits, works)
    control = {name: literal_predictions(rows, works) for name, rows in tests.items()}
    tokenizer, model, digits = read_model(args.model)
    model.to(device)
    token_ids = {name: encode(tokenizer, rows, works) for name, rows in tests.items()}
    scores = {}
    for key, directory in [('base', None)] + [(path.name, path) for path in args.runs]:
        if directory:
            expected = json.loads((directory / 'result.json').read_text(encoding='utf8'))
            checkpoint = directory / 'selector'
            with (checkpoint / 'adapter_model.safetensors').open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['adapter_sha256']:
                    raise ValueError('Unexpected saved adapter')
            if not scores.get('base'):
                raise ValueError('Evaluate the original model first')
            if not hasattr(model, 'peft_config'):
                model = PeftModel.from_pretrained(model, checkpoint, adapter_name=key, local_files_only=True)
            else:
                model.load_adapter(checkpoint, adapter_name=key, local_files_only=True)
            model.set_adapter(key)
        trial = {}
        for name, rows in tests.items():
            trial[name] = score(model, rows, token_ids[name], digits, 4, tokenizer.pad_token_id, device)
            print(key, name, trial[name]['summary']['correct'], '/', len(rows), flush=True)
        if directory and trial['original']['predictions'] != expected['tuned']['predictions']:
            print('Rerun differs from training job, retaining both', key, flush=True)
        scores[key] = trial
    report = dict(controls=control, tests={name: fingerprint(rows) for name, rows in tests.items()},
                  scores=scores, primary_seed=SEED,
                  natural_options=[row['choices'] for row in tests['natural']])
    dump(args.output / 'selector-checks.json', report)
    print('peak MiB', torch.cuda.max_memory_allocated() // 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/qwen3-0.6b'))
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len({path.name for path in args.runs}) != len(args.runs) or args.output.exists():
        parser.error('Use a new output directory and distinct run folder names')
    run(args)


if __name__ == '__main__':
    main()
