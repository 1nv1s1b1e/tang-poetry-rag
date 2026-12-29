"""Re-evaluate the shipped adapter against a fresh copy of the original 0.6B model."""
import argparse
from pathlib import Path

from scripts.selector_data import split_cases, SEED
from scripts.stress_selector import suites
from scripts.train_selector import device_for_job, dump, encode, read_model, score, seed_training
from tangrag.core import load_docs
from tangrag.passages import file_sha


def main():
    from peft import PeftModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/qwen3-0.6b'))
    parser.add_argument('--adapter', type=Path, default=Path(__file__).resolve().parents[1] / 'experiments/selector/adapter')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    seed_training(SEED)
    device = device_for_job()
    docs = load_docs()
    works = {doc['id']: doc for doc in docs}
    splits, _ = split_cases(docs)
    tests = suites(splits, works)
    tokenizer, model, digits = read_model(args.model)
    model.to(device)
    records = dict(adapter_sha256=file_sha(args.adapter / 'adapter_model.safetensors'))
    for key in ['base', 'adapter']:
        if key == 'adapter':
            model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True, is_trainable=False)
        records[key] = {}
        for name in ['original', 'natural']:
            rows = tests[name]
            inputs = encode(tokenizer, rows, works)
            result = score(model, rows, inputs, digits, 4, tokenizer.pad_token_id, device)
            records[key][name] = result
            print(key, name, result['summary']['correct'], '/', len(rows), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, records)


if __name__ == '__main__':
    main()
