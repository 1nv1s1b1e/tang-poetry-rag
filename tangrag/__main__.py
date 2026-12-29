import argparse,json
from .core import STRATEGIES, ingest, build_index, Assistant
def main():
    p=argparse.ArgumentParser(description='唐诗原文 RAG course project')
    p.add_argument('command',choices=['ingest','index','passages','ask','ask-long','evaluate','serve','long-context','prepare-sft'])
    p.add_argument('--limit',type=int,default=12000)
    p.add_argument('--question',default='请给出柳宗元《江雪》的原文')
    p.add_argument('--strategy', choices=STRATEGIES, default='hybrid',
                   help='Retrieval method for ask')
    p.add_argument('--port',type=int,default=7860)
    p.add_argument('--no-generation',action='store_true')
    args=p.parse_args()
    if args.command=='ingest':
        result=ingest(args.limit);result={k:v for k,v in result.items() if k!='source_files'}
    elif args.command=='index':result=build_index()
    elif args.command=='passages':
        from .core import ROOT, Encoder, load_docs
        from .passages import build_passages
        result = build_passages(ROOT, load_docs(), Encoder())
    elif args.command=='ask':
        result = Assistant().ask(args.question, generate=not args.no_generation, strategy=args.strategy)
    elif args.command=='ask-long':
        from .evaluation import ask_long
        result=ask_long(args.question, review=True)
    elif args.command=='evaluate':
        from .evaluation import evaluate
        result=evaluate(generate=not args.no_generation)
    elif args.command=='long-context':
        from .evaluation import long_context
        result=long_context()
    elif args.command=='prepare-sft':
        from .evaluation import prepare_sft
        result=prepare_sft()
    else:
        from .web import app
        import uvicorn
        uvicorn.run(app,host='127.0.0.1',port=args.port);return
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
