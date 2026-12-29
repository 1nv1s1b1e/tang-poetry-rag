"""Train a small LoRA evidence selector with one supervised answer token per prompt."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

from scripts.selector_data import SEED, prepare, format_input, fingerprint
from tangrag.core import load_docs


REPO = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
WEIGHT_SHA = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'


def read_model(directory):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    model_dir = Path(directory)
    with (model_dir / 'model.safetensors').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHT_SHA:
            raise ValueError('Unexpected base model weights')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    digits = [tokenizer.encode(str(label), add_special_tokens=False) for label in range(5)]
    if any(len(ids) != 1 for ids in digits):
        raise ValueError('The five answer labels must be distinct single tokens')
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation='sdpa')
    model.config.use_cache = False
    return tokenizer, model, [ids[0] for ids in digits]


def encode(tokenizer, cases, works):
    encoded = []
    for case in cases:
        choices = [works[wid] for wid in case['choices']]
        prompt = tokenizer.apply_chat_template(format_input(case['question'], choices), tokenize=False,
                                                enable_thinking=False, add_generation_prompt=True)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) > 640:
            raise ValueError('Would truncate source evidence')
        encoded.append(tokens)
    return encoded


def collate(rows, pad_id, device):
    import torch
    length = max(map(len, rows))
    padded = [[pad_id] * (length - len(ids)) + ids for ids in rows]
    mask = [[0] * (length - len(ids)) + [1] * len(ids) for ids in rows]
    ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention = torch.tensor(mask, dtype=torch.long, device=device)
    positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
    return dict(input_ids=ids, attention_mask=attention, position_ids=positions, use_cache=False, logits_to_keep=1)


def metrics(rows):
    if not rows:
        raise ValueError('Empty evaluation split')
    n = len(rows)
    positive = [row for row in rows if row['label']]
    negative = [row for row in rows if not row['label']]
    correct = sum(row['label'] == row['predicted'] for row in rows)
    assigned = sum(bool(row['predicted']) for row in rows)
    supported = sum(row['label'] == row['predicted'] for row in positive)
    false_assignment = sum(bool(row['predicted']) for row in negative)
    return dict(n=n, correct=correct, accuracy=round(correct/n, 6),
                positive=len(positive), positive_right=supported, negative=len(negative),
                no_match_wrong=false_assignment, no_match_correct=len(negative) - false_assignment,
                accepted=assigned, wrong_assignments=assigned - supported,
                unsupported_fraction=round((assigned - supported) / assigned, 6) if assigned else None,
                by_kind={kind: dict(n=sum(row['kind'] == kind for row in rows),
                                    correct=sum(row['kind'] == kind and row['label'] == row['predicted'] for row in rows))
                         for kind in sorted({row['kind'] for row in rows})},
                distribution=dict(Counter(str(row['predicted']) for row in rows)))


def score(model, rows, tokens, digits, batch, pad, device):
    import torch
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(tokens), batch):
            data = collate(tokens[start:start+batch], pad, device)
            logits = model(**data).logits[:, -1, :].float()
            predictions = logits[:, digits].argmax(dim=1).tolist()
            for offset, prediction in enumerate(predictions):
                item = rows[start+offset]
                outputs.append(dict(case=start+offset, kind=item['kind'], label=item['label'], predicted=prediction))
    return dict(summary=metrics(outputs), predictions=outputs)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def seed_training(seed):
    import torch
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for_job():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This training configuration needs a free BF16 CUDA device')
    if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError('Not enough free GPU memory for this run')
    return torch.device('cuda:0')


def run(args):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    start = time.perf_counter()
    seed_training(args.train_seed)
    device = device_for_job()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    sizes = dict(train=48, dev=24, test=24) if args.smoke else None
    splits, manifest = prepare(root / 'data', seed=SEED, sizes=sizes)
    works = {doc['id']: doc for doc in load_docs()}
    tokenizer, base, digits = read_model(args.model)
    base = base.to(device)
    inputs = {name: encode(tokenizer, rows, works) for name, rows in splits.items()}
    print('device', torch.cuda.get_device_name(device), 'longest example',
          max(len(tokens) for group in inputs.values() for tokens in group), flush=True)
    pad = tokenizer.pad_token_id
    baseline_dev = score(base, splits['dev'], inputs['dev'], digits, args.batch, pad, device)
    print('base dev', baseline_dev['summary'], flush=True)
    config = LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16, lora_dropout=.05,
                        target_modules=['q_proj', 'v_proj'], bias='none')
    model = get_peft_model(base, config)
    trainable, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad],
                                  lr=args.lr, weight_decay=.01)
    params = {'base': REPO, 'revision': REVISION, 'sha256': WEIGHT_SHA, 'split_seed': SEED,
              'train_seed': args.train_seed, 'lr': args.lr, 'epochs': args.epochs, 'batch': args.batch,
              'accumulate': args.accumulate, 'rank': 8, 'alpha': 16, 'dropout': .05,
              'targets': ['q_proj', 'v_proj'], 'trainable': trainable, 'total': total,
              'max_grad_norm': 1.0, 'weight_decay': .01, 'model_dtype': 'bfloat16',
              'answer_tokens': digits, 'constrained_scores': 'argmax at first answer position over 0..4 only',
              'loss': 'full vocabulary cross entropy on the first answer token only',
              'selection': 'greatest dev exact accuracy, earliest epoch on ties',
              'smoke': args.smoke, 'device': torch.cuda.get_device_name(device),
              'versions': {name: importlib.metadata.version(name) for name in
                           ['torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'numpy']}}
    history = []
    best = -1
    best_epoch = 0
    checkpoint = root / 'selector'
    seed_training(args.train_seed)
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(inputs['train'])))
        random.Random(args.train_seed + epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batches = math.ceil(len(order) / args.batch)
        for number, begin in enumerate(range(0, len(order), args.batch), 1):
            indexes = order[begin:begin+args.batch]
            batch = collate([inputs['train'][idx] for idx in indexes], pad, device)
            labels = torch.tensor([digits[splits['train'][idx]['label']] for idx in indexes],
                                  device=device, dtype=torch.long)
            logits = model(**batch).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            denominator = min(args.accumulate, batches - ((number - 1) // args.accumulate) * args.accumulate)
            (loss / denominator).backward()
            losses.append(loss.item())
            if number % args.accumulate == 0 or number == batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if number % 20 == 0 or number == batches:
                print('epoch', epoch, 'batch', number, '/', batches, 'loss',
                      round(sum(losses[-20:])/len(losses[-20:]), 4), 'peak MiB',
                      torch.cuda.max_memory_allocated()//2**20, flush=True)
        dev = score(model, splits['dev'], inputs['dev'], digits, args.batch, pad, device)
        history.append(dict(epoch=epoch, mean_loss=sum(losses)/len(losses), dev=dev['summary'],
                            batch_loss=[round(value, 6) for value in losses]))
        print('dev', epoch, dev['summary'], flush=True)
        if dev['summary']['correct'] > best:
            best = dev['summary']['correct']
            best_epoch = epoch
            model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
            adapter_cfg = json.loads((checkpoint / 'adapter_config.json').read_text(encoding='utf8'))
            adapter_cfg['base_model_name_or_path'] = REPO
            adapter_cfg['revision'] = REVISION
            dump(checkpoint / 'adapter_config.json', adapter_cfg)
        dump(root / 'progress.json', history)
    del optimizer
    del model, base, logits, loss
    torch.cuda.empty_cache()
    _, unwrapped, new_digits = read_model(args.model)
    if new_digits != digits:
        raise ValueError('Reopened base model has a different tokenizer')
    unwrapped.to(device)
    base_test = score(unwrapped, splits['test'], inputs['test'], digits, args.batch, pad, device)
    tuned = PeftModel.from_pretrained(unwrapped, checkpoint, is_trainable=False, local_files_only=True)
    tuned_test = score(tuned, splits['test'], inputs['test'], digits, args.batch, pad, device)
    with tuned.disable_adapter():
        neutral = score(tuned, splits['dev'], inputs['dev'], digits, args.batch, pad, device)
    if neutral['predictions'] != baseline_dev['predictions']:
        raise RuntimeError('Disabling the adapter did not recover the baseline predictions')
    combined = dict(params=params, dataset=manifest, baseline_dev=baseline_dev['summary'],
                    epochs=history, chosen_epoch=best_epoch, baseline=base_test, tuned=tuned_test,
                    base_recheck=True,
                    split_ids_sha256=fingerprint([entry['choices'] for entry in splits['test']]),
                    seconds=round(time.perf_counter()-start, 2),
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    with (checkpoint / 'adapter_model.safetensors').open('rb') as stream:
        combined['adapter_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    dump(root / 'result.json', combined)
    print('base test', base_test['summary'])
    print('lora test', tuned_test['summary'])
    print('selected', best_epoch, 'elapsed', combined['seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/qwen3-0.6b'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--train-seed', type=int, default=SEED)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or min(args.epochs, args.batch, args.accumulate) < 1 or args.lr <= 0:
        parser.error('Choose a fresh output directory and positive training parameters')
    run(args)


if __name__ == '__main__':
    main()
