"""Replay retrieval only; run as python -m scripts.verify_retrieval."""
import json
from tangrag.core import Retriever
from tangrag.evaluation import benchmark_cases
r=Retriever();cases=benchmark_cases(r.docs);out={}
for strategy in ('vector','bm25','hybrid'):
    rows=[]
    for case in cases:
        hits=[d['id'] for d in r.search(case['question'],5,strategy)]
        rows.append({'question':case['question'],'retrieved_ids':hits,'gold_ids':case['gold_ids']})
    out[strategy]={'n':len(rows),'top1':sum(x['retrieved_ids'][0] in x['gold_ids'] for x in rows),'recall_at_5':sum(bool(set(x['retrieved_ids'])&set(x['gold_ids'])) for x in rows),'rows':rows}
print(json.dumps(out,ensure_ascii=False,indent=2))
