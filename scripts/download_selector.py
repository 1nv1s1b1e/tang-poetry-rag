"""Download the small, optional evidence selector base, separately from the live service."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from scripts.train_selector import REPO, REVISION, WEIGHT_SHA
from tangrag.passages import file_sha


CHECKSUMS = {
    'config.json': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'generation_config.json': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
    'LICENSE': '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e',
    'merges.txt': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5',
    'model.safetensors': WEIGHT_SHA,
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
}


def fetch(folder, name, digest):
    target = folder / name
    if target.is_file() and file_sha(target) == digest:
        return target
    url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with pending.open('wb') as stream:
                for block in response.iter_content(2**20):
                    stream.write(block)
        if file_sha(pending) != digest:
            raise ValueError(f'Unexpected checksum for {name}')
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/qwen3-0.6b'))
    args = parser.parse_args()
    args.model.mkdir(parents=True, exist_ok=True)
    for name, checksum in CHECKSUMS.items():
        print('verified', fetch(args.model, name, checksum).name, flush=True)


if __name__ == '__main__':
    main()
