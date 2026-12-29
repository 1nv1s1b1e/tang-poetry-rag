"""Fetch the exact Chinese Poetry source and CPU encoder with verified, atomic downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import requests


CODE = Path(__file__).resolve().parent
ROOT = Path(os.getenv('TANGRAG_ROOT', CODE)).resolve()
PINS = json.loads((CODE / 'data/checksums.json').read_text(encoding='utf8'))
COMMIT = PINS['commit']
ENCODER = '7999e1d3359715c523056ef9478215996d62a620'
EXPORT = '75c43b069aac4d136ba6bc1122f995fedcfd2781'
TOKENIZER = 'cdbee75f17c01a7cc42f958dc650907174af0554'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def jobs(long_context=False):
    repo = f'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/{COMMIT}'
    queue = [(f'{repo}/全唐诗/{name}', ROOT / 'data/raw' / name, expected)
             for name, expected in PINS['files'].items()]
    queue.append((f'{repo}/LICENSE', ROOT / 'data/SOURCE-LICENSE', PINS['license']))
    directory = ROOT / 'models/bge-small-zh-v1.5'
    for name, expected in PINS['encoder'].items():
        if name.endswith('.onnx'):
            url = f'https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{EXPORT}/onnx/{name}'
        else:
            url = f'https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/{ENCODER}/{name}'
        queue.append((url, directory / name, expected))
    if long_context:
        url = f'https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/{TOKENIZER}/tokenizer.json'
        queue.append((url, ROOT / 'models/qwen-tokenizer/tokenizer.json', PINS['qwen_tokenizer']))
    return queue


def fetch(job, attempts=4):
    url, path, expected = job
    if path.is_file() and digest(path) == expected:
        return 'cached'
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 100)) as response:
                response.raise_for_status()
                with temp.open('wb') as stream:
                    for block in response.iter_content(2**20):
                        stream.write(block)
            if digest(temp) != expected:
                raise ValueError(f'{path.name} 的 SHA256 与固定版本不一致')
            temp.replace(path)
            return 'downloaded'
        except (ValueError, requests.RequestException):
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2**attempt, 5))
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long-context', action='store_true', help='Also fetch the Qwen tokenizer')
    parser.add_argument('--rerank', action='store_true', help='Also fetch the optional reranker')
    parser.add_argument('--offline', action='store_true', help='Verify the cache, never access the network')
    args = parser.parse_args()
    queue = jobs(args.long_context)
    if args.rerank:
        from tangrag.rerank import FILES, REVISION, MODEL_DIR
        for name, checksum in FILES.items():
            url = f'https://huggingface.co/Xenova/bge-reranker-base/resolve/{REVISION}/{name}'
            queue.append((url, ROOT / MODEL_DIR / Path(name).name, checksum))
    if args.offline:
        broken = [str(path.relative_to(ROOT)) for _, path, sha in queue if not path.is_file() or digest(path) != sha]
        if broken:
            raise SystemExit('文件缺失或校验失败：' + '、'.join(broken))
        print('verified cache', len(queue))
        return
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fetch, queue))
    print('verified', len(results), 'downloaded', results.count('downloaded'), 'cached', results.count('cached'))


if __name__ == '__main__':
    main()
