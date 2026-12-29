"""Deterministic four-way evidence selection plus a "none" option for adapter training."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from tangrag.core import ROOT, load_docs
from tangrag.evaluation import benchmark_cases
from tangrag.text import norm


SEED = 20261229
SIZES = {'train': 768, 'dev': 96, 'test': 192}
KINDS = ('pair', 'author', 'title')
SYSTEM = ('请从四首候选唐诗中选一首，同时满足题中给定的全部条件。只看诗名、作者和原文。'
          '原句可简繁转换，不能改字或把不同作品拼在一起。只答编号1、2、3或4。都不满足只答0。')
PATTERN = re.compile(r'[\u3400-\u9fff]{5,7}，[\u3400-\u9fff]{5,7}。')
SUITES = ('scene-queries', 'scene-holdout', 'scene-audit', 'scene-multi-blind',
          'with-source', 'terms-holdout', 'terms-check', 'attribution-blind')


def read_case_file(name):
    return json.loads((ROOT / 'evaluation' / (name + '.json')).read_text(encoding='utf8'))


def reserved_ids(docs):
    ids = {wid for case in benchmark_cases(docs) for wid in case['gold_ids']}
    for name in SUITES:
        for row in read_case_file(name):
            ids.update(row.get('gold_ids', ()))
            ids.update(row.get('quote_ids', ()))
    for name in ('dialogue-cases', 'dialogue-transfer', 'dialogue-audit'):
        ids.update(value[0] for value in read_case_file(name)['works'].values())
    return ids


def clauses(doc):
    return [norm(part) for para in doc['paragraphs']
            for part in re.split(r'[，。！？；、,.!?;]', para) if part.strip()]


def eligible(docs):
    reserved = reserved_ids(docs)
    if not reserved <= {doc['id'] for doc in docs}:
        raise ValueError('Expected the original 12,000-poem corpus')
    blocked = {norm(doc['title']) for doc in docs if doc['id'] in reserved}
    blocked.update(norm(title) for title in ['静夜思', '春晓', '江雪', '相思', '春望', '登高', '登鹳雀楼', '山居秋暝'])
    counts = Counter(line for doc in docs for line in clauses(doc))
    works = []
    for doc in docs:
        title = norm(doc['title'])
        if (doc['id'] in reserved or title in blocked or not 2 <= len(doc['paragraphs']) <= 4
                or not 2 <= len(title) <= 14 or len(norm(doc['author'])) < 2
                or not all(PATTERN.fullmatch(para) for para in doc['paragraphs'])):
            continue
        if all(counts[line] == 1 for line in clauses(doc)):
            works.append(doc)
            blocked.add(title)
    return works, reserved


def matches(item, doc):
    return (all(norm(line) in clauses(doc) for line in item['quotes'])
            and (not item['author'] or norm(doc['author']) == norm(item['author']))
            and (not item['title'] or norm(doc['title']) == norm(item['title'])))


def statement(kind, lines, author, title, variant):
    if kind == 'pair':
        templates = ('“{}”和“{}”同出哪首诗？', '同时写到“{}”和“{}”的作品是哪一首？',
                     '找一首原文里有“{}”也有“{}”的诗。')
        return templates[variant].format(*lines)
    if kind == 'author':
        templates = ('“{}”出自{}的哪一首诗？', '请查“{}”，要求诗的作者是{}。',
                     '哪首诗有“{}”这一句，而且是{}所作？')
        return templates[variant].format(lines[0], author)
    templates = ('“{}”这句在《{}》里吗？', '请查原句“{}”，作品须为《{}》。',
                 '我记得“{}”写在《{}》中，帮我核对。')
    return templates[variant].format(lines[0], title)


def example(group, kind, label, variant, rng):
    start = label - 1 if label else rng.randrange(4)
    left = group[start]
    right = left if label else rng.choice([other for other in group
                                         if other['id'] != left['id'] and other['author'] != left['author']])
    first = rng.randrange(len(left['paragraphs']))
    quotes = [rng.choice(clauses(left)[2 * first:2 * first + 2])]
    if kind == 'pair':
        indexes = [idx for idx in range(len(right['paragraphs'])) if not label or idx != first]
        second = rng.choice(indexes)
        quotes.append(rng.choice(clauses(right)[2 * second:2 * second + 2]))
    author = norm(right['author']) if kind == 'author' else ''
    title = norm(right['title']) if kind == 'title' else ''
    row = dict(kind=kind, question=statement(kind, quotes, author, title, variant), quotes=quotes,
               title=title, author=author, choices=[doc['id'] for doc in group], label=label)
    found = [pos for pos, doc in enumerate(group, 1) if matches(row, doc)]
    if found != ([label] if label else []):
        raise ValueError('Ambiguous evidence')
    return row


def split_cases(docs, sizes=None, seed=SEED):
    sizes = sizes or SIZES
    available, reserved = eligible(docs)
    rng = random.Random(seed)
    rng.shuffle(available)
    used = set()
    parts = {}
    for split, count in sizes.items():
        if count % 24:
            raise ValueError('Use multiples of 24 for balanced groups')
        plan = [(kind, label) for kind in KINDS for label in (0, 0, 0, 0, 1, 2, 3, 4)] * (count // 24)
        rng.shuffle(plan)
        rows = []
        for kind, label in plan:
            while True:
                group = [available.pop() for _ in range(4)]
                if len({norm(doc['author']) for doc in group}) == 4:
                    break
            row = example(group, kind, label, 2 if split == 'test' else rng.randrange(2), rng)
            if used.intersection(row['choices']) or reserved.intersection(row['choices']):
                raise ValueError('Source overlap')
            used.update(row['choices'])
            rows.append(row)
        parts[split] = rows
    return parts, reserved


def format_input(question, choices):
    options = [f'{num}. {doc["author"]}《{doc["title"]}》' + ''.join(doc['paragraphs'])
               for num, doc in enumerate(choices, 1)]
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': '\n'.join(options) + '\n问题：' + question + '\n答案编号'}]


def fingerprint(obj):
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare(directory, seed=SEED, sizes=None):
    docs = load_docs()
    rows, reserved = split_cases(docs, sizes=sizes, seed=seed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=seed, reserved_count=len(reserved), reserved_sha256=fingerprint(sorted(reserved)),
                    protocol='Four pieces of evidence, label 0 when no single work matches, disjoint title, work and line sets.',
                    splits={})
    for split, examples in rows.items():
        path = directory / (split + '.jsonl')
        output = ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in examples).encode()
        if path.exists() and path.read_bytes() != output:
            raise ValueError('Different split already present')
        path.write_bytes(output)
        manifest['splits'][split] = dict(n=len(examples), sha256=fingerprint(examples),
                                          labels=dict(Counter(item['label'] for item in examples)))
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    return rows, manifest
