"""Passage-level retrieval over aligned, unmodified paragraphs of complete Tang poems."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .text import _convert, norm


SCHEMA = 'bge-small-zh-v1.5-int8/paragraphs-v1'
MAX_CLUES = 6
MAX_SUPPORT = 4
WHOLE_K = 14
CLUE_K = 16
CLUE_WEIGHT = .75
QUESTION_TAIL = re.compile(
    r'(?:求|请问|请告诉我|这首|这是|是什|是哪|谁知道|想找|找一下|哪首|记得|能否|有没有|能帮我|怎么|谁写|大家|有人|原诗|我想找)'
    r'(?:这首|原文|诗的|写的|这几句的|诗|读过|知道|这|的|五言|七言|这样的|这首诗的|原|这个|古诗|这首古诗的){0,4}'
    r'(?:诗|原句|作者|出处|标题|题名|题目|全文|原文|作品|叫什么|哪首|名字|怎么找|吗|怎样写|哪一首).{0,3}$'
)


def file_sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def available(root):
    directory = root / 'data/index'
    return all((directory / name).is_file() for name in ('passages.npy', 'passages.json'))


def build_passages(root, docs, encoder):
    source = root / 'data/documents.jsonl'
    original = file_sha(source)
    paragraphs = [_convert(para) for doc in docs for para in doc['paragraphs']]
    if not paragraphs or any(not doc['paragraphs'] for doc in docs):
        raise ValueError('缺少诗歌正文')
    matrix = encoder.encode(paragraphs, batch=96)
    if (matrix.dtype != np.float32 or matrix.ndim != 2 or matrix.shape[0] != len(paragraphs)
            or not np.isfinite(matrix).all()):
        raise ValueError('原诗段落和编码结果不一致')
    directory = root / 'data/index'
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        array = Path(temp) / 'passages.npy'
        np.save(array, matrix, allow_pickle=False)
        metadata = dict(schema=SCHEMA, corpus_sha256=original, documents=len(docs),
                        passages=len(matrix), dimensions=matrix.shape[1], sha256=file_sha(array))
        description = Path(temp) / 'passages.json'
        description.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')
        if file_sha(source) != original:
            raise RuntimeError('生成段落索引期间语料发生变化')
        array.replace(directory / array.name)
        description.replace(directory / description.name)
    return metadata


def clue_parts(question):
    """Keep original clue text. Only split at punctuation and omit short requests."""
    parts = []
    for fragment in re.split(r'[，。；、：！？,.!?;\n]', question):
        fragment = fragment.strip()
        simple = norm(fragment)
        if len(simple) >= 4 and not QUESTION_TAIL.fullmatch(simple) and fragment not in parts:
            parts.append(fragment)
        if len(parts) == MAX_CLUES:
            break
    return parts if len(parts) >= 2 else [question]


def top_clue_scores(similarities, starts):
    """Collapse the passage axis by a separate max per work for every query fragment."""
    return np.maximum.reduceat(similarities, starts, axis=1)


def standardize(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), .01)


def extend_pool(original, whole, coverage):
    best_whole = np.argsort(-whole, kind='stable')[:WHOLE_K]
    best_coverage = np.argsort(-coverage, kind='stable')[:CLUE_K]
    return list(dict.fromkeys([*original, *map(int, best_whole), *map(int, best_coverage)]))


def combined_score(raw, coverage):
    return float(raw) + CLUE_WEIGHT * float(coverage)


def locate_evidence(primary, support, total):
    selected = [primary]
    for index in support:
        if type(index) is int and 1 <= index <= total and index not in selected:
            selected.append(index)
            if len(selected) == MAX_SUPPORT:
                break
    return sorted(selected)


def passage_window(total, support, best):
    """Use the best matching passages, then their immediate neighbours in source order."""
    if total <= 8:
        return list(range(1, total + 1))
    seeds = list(dict.fromkeys([best, *support]))
    chosen = [index for index in seeds if 1 <= index <= total][:8]
    for distance in range(1, total + 1):
        for index in seeds:
            for offset in (-distance, distance):
                if len(chosen) == 8:
                    return sorted(chosen)
                number = index + offset
                if 1 <= number <= total and number not in chosen:
                    chosen.append(number)
    return sorted(chosen)


@dataclass
class ClueMatches:
    whole: np.ndarray
    coverage: np.ndarray
    similarities: np.ndarray
    bounds: np.ndarray
    fragments: list

    def support(self, work_index):
        if len(self.fragments) < 2:
            return []
        start, stop = self.bounds[work_index:work_index + 2]
        best = self.similarities[1:, start:stop].argmax(axis=1) + 1
        return sorted(set(best.tolist()))

    def window(self, work_index):
        start, stop = self.bounds[work_index:work_index + 2]
        best = int(self.similarities[0, start:stop].argmax()) + 1
        return passage_window(int(stop - start), self.support(work_index), best)


class PassageIndex:
    def __init__(self, root, docs):
        directory = root / 'data/index'
        if not available(root):
            raise RuntimeError('尚未建立段落索引，请运行 python -m tangrag passages')
        info = json.loads((directory / 'passages.json').read_text(encoding='utf8'))
        boundaries = np.cumsum([0] + [len(doc['paragraphs']) for doc in docs])
        if (info.get('schema') != SCHEMA or len(docs) != info['documents']
                or info['passages'] != boundaries[-1] or np.any(np.diff(boundaries) <= 0)
                or info['corpus_sha256'] != file_sha(root / 'data/documents.jsonl')):
            raise RuntimeError('段落索引与语料不一致，请重建段落索引')
        path = directory / 'passages.npy'
        if file_sha(path) != info['sha256']:
            raise RuntimeError('段落向量校验失败，请重建段落索引')
        self.vectors = np.load(path, mmap_mode='r', allow_pickle=False)
        if self.vectors.shape != (info['passages'], info['dimensions']) or self.vectors.dtype != np.float32:
            raise RuntimeError('段落向量的尺寸或类型不匹配')
        self.bounds = boundaries

    def match(self, question, encoder, question_vector):
        fragments = clue_parts(question)
        query = np.asarray(question_vector, dtype=np.float32).reshape(1, -1)
        if len(fragments) > 1:
            extra = encoder.encode([_convert(fragment) for fragment in fragments], query=True)
            query = np.concatenate([query, extra], axis=0)
        similarities = query @ self.vectors.T
        best = top_clue_scores(similarities, self.bounds[:-1])
        scores = standardize(best)
        pieces = scores[1:] if len(fragments) > 1 else scores
        coverage = pieces.mean(axis=0) + .3 * pieces.min(axis=0)
        return ClueMatches(scores[0], coverage, similarities, self.bounds, fragments)
