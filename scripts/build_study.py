"""Bundle the fixed results for viewing without a server."""
import argparse
from pathlib import Path

from tangrag.study import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    content = render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(content)
    print('Offline experiments ready', args.output.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
