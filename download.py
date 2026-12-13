import concurrent.futures, hashlib, json, pathlib, requests, time
ROOT = pathlib.Path(__file__).parent
COMMIT = 'b8594f81a89752241442f2ce267d6f66f96704ee'
def get(job):
    url, path = job
    if path.exists() and path.stat().st_size > 100: return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            r=requests.get(url, timeout=120); r.raise_for_status()
            path.write_bytes(r.content); return
        except Exception:
            if attempt==3: raise
            time.sleep(2)
if __name__=='__main__':
    jobs=[(f'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/{COMMIT}/全唐诗/poet.tang.{i}.json', ROOT/'data'/'raw'/f'poet.tang.{i}.json') for i in range(0,58000,1000)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool: list(pool.map(get,jobs))
    print('source files',len(jobs),flush=True)
    rev='7999e1d3359715c523056ef9478215996d62a620'; out=ROOT/'models'/'bge-small-zh-v1.5'
    files=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt']
    for f in files: get((f'https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/{rev}/{f}',out/f))
    export='75c43b069aac4d136ba6bc1122f995fedcfd2781'
    get((f'https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{export}/onnx/model_quantized.onnx',out/'model_quantized.onnx'))
    (out/'onnx_revision.json').write_text(json.dumps({'repo':'Xenova/bge-small-zh-v1.5','revision':export,'file':'onnx/model_quantized.onnx','precision':'int8'}),encoding='utf8')
    (out/'revision.json').write_text(json.dumps({'repo':'BAAI/bge-small-zh-v1.5','revision':rev}),encoding='utf8')
    get((f'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/{COMMIT}/LICENSE',ROOT/'data'/'SOURCE-LICENSE'))
    print('model complete',rev,flush=True)
