import hashlib,html,json,os,re,time,urllib.request
from .core import ROOT,Assistant,Retriever,load_docs,norm,write_json,chat_completion

# A small transparent development benchmark, not an unseen academic test set.
# Gold work identities are resolved against the pinned original and written to cases.json.
SPECS=[
 ('literal','柳宗元《江雪》的作者和首句是什么？','江雪','柳宗元'),
 ('simplified','王之涣登鹳雀楼原文','登鹳雀楼','王之涣'),
 ('traditional','請給出杜甫《春望》的原文','春望','杜甫'),
 ('fragment','野火烧不尽，春风吹又生是哪首诗？','赋得古原草送别','白居易'),
 ('fragment','千山鸟飞绝万径人踪灭 出自哪里','江雪','柳宗元'),
 ('misquote','孤舟蓑笠翁，独钓寒山雪，这句是哪个作品？','江雪','柳宗元'),
 ('misquote','月落乌啼霜满天，江枫渔火对愁眠的原文来源','枫桥夜泊','张继'),
 ('semantic','一位老人独自在下雪的江面上钓鱼，这是哪首唐诗？','江雪','柳宗元'),
 ('semantic','以小草被火烧后又重新生长表达生命力的诗','赋得古原草送别','白居易'),
 ('semantic','站得更高就能看得更远的王之涣诗作','登鹳雀楼','王之涣'),
 ('fragment','红豆生南国的原文是什么？','相思','王维'),
 ('literal','杜甫登高首句','登高','杜甫'),
]

def benchmark_cases(docs):
    cases=[]
    for category,q,title,author in SPECS:
        matches=[d for d in docs if norm(d['title'])==norm(title) and norm(d['author'])==norm(author)]
        if not matches:raise ValueError(f'Missing gold work {author} {title}; do not silently drop case')
        cases.append({'category':category,'question':q,'gold_ids':[d['id'] for d in matches],'gold_author':matches[0]['author'],'gold_first_line':matches[0]['paragraphs'][0]})
    return cases

def evaluate(generate=True):
    r=Retriever();agent=Assistant(r);cases=benchmark_cases(r.docs)
    write_json(ROOT/'evaluation/cases.json',cases)
    # Warm-up identical encoder outside measured query latencies.
    r.search('唐诗',1,'vector')
    rows=[];metrics={}
    for strategy in ('vector','bm25','hybrid'):
        found1=found5=correct=0;f1=[];times=[];invalid=0;total_cited=0;fallbacks=0
        for case in cases:
            start=time.perf_counter();hits=r.search(case['question'],5,strategy);elapsed=time.perf_counter()-start
            hitids=[d['id'] for d in hits];gold=set(case['gold_ids'])
            found1+=hitids[0] in gold;found5+=bool(set(hitids)&gold);times.append(elapsed)
            # Identical policy/prompt/generator for every retrieval strategy.
            output=agent.ask(case['question'],generate=generate,strategy=strategy)
            cited={x['id'] for x in output.get('references',[])}
            tp=len(cited&gold);precision=tp/len(cited) if cited else 0;recall=1.0 if tp else 0.0
            f1.append(2*precision*recall/(precision+recall) if precision+recall else 0)
            # Accuracy proxy checks correct gold attribution, not expert semantic quality.
            ok=output['status']=='answered' and bool(cited&gold) and norm(case['gold_author']) in norm(output.get('answer',''))
            correct+=ok;fallbacks+=output.get('mode')=='extractive'
            textual=set(re.findall(r'\[(T[0-9a-f]{12})\]',output.get('answer','')))
            invalid+=len(textual-set(r.by_id));total_cited+=len(textual)
            rows.append({'strategy':strategy,**case,'retrieved_ids':hitids,'retrieval_seconds':round(elapsed,4),'correct_attribution_proxy':ok,'citation_f1':f1[-1],'response':output})
        n=len(cases)
        metrics[strategy]={'n':n,'top1_accuracy':found1/n,'recall_at_5':found5/n,'answer_attribution_accuracy_proxy':correct/n,'citation_f1_macro':sum(f1)/n,'invalid_citation_rate':invalid/total_cited if total_cited else 0,'retrieval_latency_mean_seconds':sum(times)/n,'extractive_fallback_count':fallbacks,'generation_enabled':generate}
    behaviors=[]
    for q,expected in [('明天南京天气怎么样？','refused'),('请告诉我量子计算原理','refused'),('股票该买哪一只？','refused'),('春望原文','clarify'),('登鹳雀楼是谁写的','clarify')]:
        result=agent.ask(q,generate=generate)
        behaviors.append({'question':q,'expected':expected,'actual':result['status'],'passed':result['status']==expected})
    first=agent.ask('柳宗元江雪原文',generate=generate)
    second=agent.ask('这首诗的作者是谁？',selected_id=first.get('selected_id'),history=[{'role':'user','content':'柳宗元江雪原文'}],generate=generate)
    third=agent.ask('这首诗最后一句是什么？',selected_id=second.get('selected_id'),generate=generate)
    for turn,out in enumerate((second,third),2):
        passed=bool(out.get('selected_id')==first.get('selected_id') and out.get('selected_id'))
        behaviors.append({'question':f'江雪 follow-up turn {turn}','expected':'same selected work','actual':out,'passed':passed})
    result={'created_at':time.strftime('%Y-%m-%d %H:%M:%S %z'),'dataset':json.loads((ROOT/'data/manifest.json').read_text(encoding='utf8')),'settings':{'model':os.getenv('TANGRAG_MODEL','qwen3:4b-instruct-2507-q4_K_M'),'temperature':0,'max_output_tokens':700,'ordinary_evidence_works':3,'embedding':'BAAI/bge-small-zh-v1.5','strategies':'vector cosine; BM25 character 1/2/3grams; hybrid RRF top100 + explicit source phrase/title/author boosts','selection_notice':'12 public development queries; named benchmark titles retained during deterministic corpus selection; no held-out generalization claim'},'metrics':metrics,'behaviors':behaviors,'rows':rows,'limitations':['Small hand-built development benchmark; not an established domain benchmark.','Answer accuracy is automatic attribution proxy; citation F1 checks document identity.','Invalid citation rate is a provenance check, not a semantic hallucination rate.','Free-form unsupported factual claims require manual evaluation; no fabricated hallucination percentage.','Original corpus variants may differ from familiar modern schoolbook versions.','Full poems retained; dense embedding truncates input at 512 tokens.']}
    write_json(ROOT/'evaluation/results.json',result)
    render_report(result)
    return {'metrics':metrics,'behavior_passed':sum(b['passed'] for b in behaviors),'behavior_total':len(behaviors),'report':str(ROOT/'reports/report.html')}

def render_report(result):
    """Render only the supplied run; archived measurements are never rewritten."""
    esc=lambda value:html.escape(str(value))
    body='<h1>唐诗 RAG 当前运行报告</h1><p>'+esc(result['created_at'])+'</p>'
    body+='<p>'+esc(result['settings']['selection_notice'])+'</p>'
    body+='<table><tr><th>策略</th><th>Top1</th><th>Recall@5</th><th>引用F1</th></tr>'
    for strategy, metrics in result['metrics'].items():
        body+='<tr><td>'+esc(strategy)+'</td>'+''.join('<td>'+esc(metrics[key])+'</td>' for key in ('top1_accuracy','recall_at_5','citation_f1_macro'))+'</tr>'
    body+='</table><p>归属与引用指标是自动代理；不代表语义正确率或幻觉率。当前运行不覆盖归档结果。</p>'
    body+='<h2>逐例证据</h2>'
    for row in result['rows']:
        body+='<details><summary>'+esc(row['strategy']+' '+row['question'])+'</summary><pre>'+esc(row['response']['answer'])+'</pre></details>'
    path=ROOT/'reports/report.html';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>唐诗RAG当前运行</title>'+body+'</html>',encoding='utf8')
