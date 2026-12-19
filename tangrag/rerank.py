"""BGE pair scoring for shortlists from the existing poetry index."""
import hashlib
import os
from pathlib import Path

import numpy as np


REVISION = '280bcc27a84e0b898c251e06fddb25171bd9b101'
FILES = {
    'tokenizer.json': '48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c',
    'onnx/model_quantized.onnx': 'dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244',
}
MODEL_DIR = Path('models/bge-reranker-base')


def model_present(root):
    return all((root / MODEL_DIR / Path(name).name).is_file() for name in FILES)


def valid_file(path, expected):
    if not path.is_file():
        return False
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() == expected


def candidate_indices(hybrid_order, dense, lexical):
    pool = [*hybrid_order[:20], *np.argsort(-dense)[:20], *np.argsort(-lexical)[:10]]
    return list(dict.fromkeys(pool))


class Reranker:
    def __init__(self, root):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        directory = root / MODEL_DIR
        for name, expected in FILES.items():
            if not valid_file(directory / Path(name).name, expected):
                raise RuntimeError(f'缺少或损坏的重排文件 {name}，请先运行 python -m scripts.download_reranker')
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(6, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(directory / 'model_quantized.onnx'),
                                          sess_options=options, providers=['CPUExecutionProvider'])

    def score(self, query, texts):
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        scores = np.empty(len(texts), dtype=np.float32)
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            pairs = [(query, texts[index]) for index in batch]
            tokens = self.tokenizer.encode_batch(pairs)
            inputs = {
                'input_ids': np.asarray([item.ids for item in tokens], dtype=np.int64),
                'attention_mask': np.asarray([item.attention_mask for item in tokens], dtype=np.int64),
            }
            scores[batch] = self.model.run(['logits'], inputs)[0].reshape(-1)
        if not np.isfinite(scores).all():
            raise RuntimeError('重排模型返回非有限分数')
        return scores
