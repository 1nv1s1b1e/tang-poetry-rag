"""Recompute archived retrieval and citation metrics without a model or network."""
import json,math,pathlib
root=pathlib.Path(__file__).resolve().parents[1]
for path in sorted((root/'evaluation').glob('*-results.json')):
    result=json.loads(path.read_text(encoding='utf8'))
    for strategy,metrics in result['metrics'].items():
        rows=[r for r in result['rows'] if r['strategy']==strategy]
        n=len(rows);f1=[]
        for row in rows:
            cited={x['id'] for x in row['response'].get('references',[])}
            tp=len(cited & set(row['gold_ids']))
            precision=tp/len(cited) if cited else 0
            recall=float(bool(tp))
            f1.append(2*precision*recall/(precision+recall) if precision+recall else 0)
        measured={'top1_accuracy':sum(r['retrieved_ids'][0] in r['gold_ids'] for r in rows)/n,'recall_at_5':sum(bool(set(r['retrieved_ids'][:5])&set(r['gold_ids'])) for r in rows)/n,'citation_f1_macro':sum(f1)/n}
        assert n==metrics['n']==12
        for key,value in measured.items():assert math.isclose(value,metrics[key]),(path,key,value,metrics[key])
        print(path.name,strategy,json.dumps(measured))
