"""One command for data preparation, verification, and the local FastAPI demo."""
import argparse
import json
import os
import subprocess
import sys

from tangrag.core import CODE, ROOT
from tangrag.passages import file_sha
from scripts.evaluate_passages import CORPUS_SHA


def run(*args):
    print('>', ' '.join(['python', *args]), flush=True)
    subprocess.run([sys.executable, '-B', '-X', 'utf8', *args], check=True, cwd=CODE)


def setup(offline=False):
    args = ['download.py', '--long-context', '--rerank']
    if offline:
        args.append('--offline')
    run(*args)
    run('-m', 'tangrag', 'ingest', '--limit', '12000')
    if file_sha(ROOT / 'data/documents.jsonl') != CORPUS_SHA:
        raise ValueError('The fixed 12,000 works have changed')
    run('-m', 'tangrag', 'index')
    run('-m', 'tangrag', 'passages')


def verify():
    run('download.py', '--long-context', '--rerank', '--offline')
    for module in ['verify_archives', 'verify_evidence', 'verify_dialogue', 'verify_passages',
                   'verify_attribution', 'verify_final']:
        run('-m', 'scripts.' + module)
    run('-m', 'unittest', 'discover', '-s', 'tests')


def serve(port):
    if not (ROOT / 'data/index/metadata.json').exists():
        raise SystemExit('请先执行 python -m scripts.project setup')
    from tangrag.web import health, model_health
    state = health()
    print('诗库与索引', json.dumps(state, ensure_ascii=False))
    if (state['status'] != 'ready' or not state.get('passages_available')
            or (os.getenv('TANGRAG_OFFLINE') != '1' and not state.get('long_context_available'))):
        raise SystemExit('诗库或索引不完整，请重新运行 setup')
    backend = model_health()
    if backend['status'] == 'offline':
        print('已启用离线查诗。不会连接生成服务。', flush=True)
    elif not backend['listed']:
        print('未检测到配置的生成模型。仍可核对原文、接句和查词。', flush=True)
    print(f'http://127.0.0.1:{port}/', flush=True)
    import uvicorn
    from tangrag.web import app
    uvicorn.run(app, host='127.0.0.1', port=port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['setup', 'verify', 'serve'])
    parser.add_argument('--offline', action='store_true', help='Set up from cache or serve without a generator')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    if args.action == 'setup':
        setup(args.offline)
    elif args.action == 'verify':
        verify()
    else:
        if args.offline:
            os.environ['TANGRAG_OFFLINE'] = '1'
        serve(args.port)


if __name__ == '__main__':
    main()
