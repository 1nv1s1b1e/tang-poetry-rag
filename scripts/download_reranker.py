"""Fetch and verify the optional ONNX reranker, without changing the poetry index."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from tangrag.rerank import FILES, MODEL_DIR, REVISION, valid_file


def main():
    directory = Path(__file__).resolve().parents[1] / MODEL_DIR
    directory.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        target = directory / Path(name).name
        if valid_file(target, checksum):
            print('已核对', target.name)
            continue
        url = f'https://huggingface.co/Xenova/bge-reranker-base/resolve/{REVISION}/{name}'
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            path = Path(temp.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with path.open('wb') as out:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        out.write(chunk)
            if not valid_file(path, checksum):
                raise RuntimeError(f'{name} SHA256 校验失败')
            path.replace(target)
            print('已安装', target.name)
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
