import hashlib,html,json,os,re,time,urllib.request
from .core import ROOT,Assistant,Retriever,load_docs,norm,write_json,chat_completion
from .evidence import checked_citations
from .dialogue import stated_author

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
    result={'created_at':time.strftime('%Y-%m-%d %H:%M:%S %z'),'dataset':json.loads((ROOT/'data/manifest.json').read_text(encoding='utf8')),'settings':{'model':os.getenv('TANGRAG_MODEL','qwen3:4b-instruct-2507-q4_K_M'),'temperature':0,'max_output_tokens':700,'ordinary_evidence_works':3,'embedding':'BAAI/bge-small-zh-v1.5','strategies':'vector cosine; BM25 character 1/2/3grams; adaptive top100 RRF (default 60, equal weights; 1, BM25 x0.25 for unanchored dense gap >=0.02) + phrase/title/author boosts','selection_notice':'12 public development queries; named benchmark titles retained during deterministic corpus selection; no held-out generalization claim'},'metrics':metrics,'behaviors':behaviors,'rows':rows,'limitations':['Small hand-built development benchmark; not an established domain benchmark.','Answer accuracy is automatic attribution proxy; citation F1 checks document identity.','Invalid citation rate is a provenance check, not a semantic hallucination rate.','Free-form unsupported factual claims require manual evaluation; no fabricated hallucination percentage.','Original corpus variants may differ from familiar modern schoolbook versions.','Full poems retained; dense embedding truncates input at 512 tokens.']}
    write_json(ROOT/'evaluation/results.json',result)
    render_report(result)
    return {'metrics':metrics,'behavior_passed':sum(b['passed'] for b in behaviors),'behavior_total':len(behaviors),'report':str(ROOT/'reports/report.html')}

def render_report(result):
    esc=lambda x:html.escape(str(x))
    body='<h1>唐诗原文 RAG · 可复现实验报告</h1><p>'+esc(result['created_at'])+'</p>'
    body+='<h2>项目与数据</h2><p>单首完整唐诗作为一个文档，保留原文，简繁归一仅用于检索。原始 JSON 的固定 commit、SHA256、记录序号和行号均保存在 data/manifest.json 与 documents.jsonl。按诗题消歧，多轮沿用明确选定的作品；普通 RAG 仅取3条证据。长上下文另行实测。</p>'
    body+='<p>原始去重作品 '+str(result['dataset']['unique_available'])+'；本次索引 '+str(result['dataset']['indexed_documents'])+'；去重 '+str(result['dataset']['duplicate_records_removed'])+' 条。固定版本 '+esc(result['dataset']['source_commit'])+'。</p>'
    body+='<h2>受控比较</h2><p>'+esc(result['settings']['selection_notice'])+'</p><table><tr><th>策略</th><th>Top1</th><th>Recall@5</th><th>归属准确率代理</th><th>引用F1</th><th>检索耗时均值/s</th><th>抽取回退数</th></tr>'
    for key,m in result['metrics'].items():
        body+='<tr><td>'+esc(key)+'</td>'+''.join('<td>'+esc(f'{m[k]:.3f}')+'</td>' for k in ['top1_accuracy','recall_at_5','answer_attribution_accuracy_proxy','citation_f1_macro','retrieval_latency_mean_seconds','extractive_fallback_count'])+'</tr>'
    body+='</table><svg viewBox="0 0 600 150" role="img" aria-label="Recall at five comparison">'
    for i,(key,m) in enumerate(result['metrics'].items()):
        body+=f'<text x="0" y="{30+i*45}">{esc(key)}</text><rect x="90" y="{10+i*45}" width="{m["recall_at_5"]*420}" height="25" fill="#287672"/><text x="530" y="{30+i*45}">{m["recall_at_5"]:.2f}</text>'
    body+='</svg><h3>Recall@k 曲线</h3>'
    curves={}
    for strategy in result['metrics']:
        samples=[x for x in result['rows'] if x['strategy']==strategy]
        curves[strategy]=[sum(bool(set(x['gold_ids'])&set(x['retrieved_ids'][:k])) for x in samples)/len(samples) for k in range(1,6)]
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 300" role="img" aria-label="Recall at k curves"><rect width="650" height="300" fill="#faf8f2"/><path d="M60 20V240H560" fill="none" stroke="#61796d"/><text x="10" y="30">1.0</text><text x="10" y="245">0.0</text>'
    for k in range(1,6):svg+=f'<text x="{60+(k-1)*120}" y="265">{k}</text>'
    svg+='<text x="300" y="290">k</text>'
    for i,(strategy,values) in enumerate(curves.items()):
        color=['#27766c','#b37b2a','#5d65a7'][i]
        points=' '.join(f'{60+j*120},{240-value*220}' for j,value in enumerate(values))
        svg+=f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/><text x="{80+i*160}" y="16" fill="{color}">{strategy}</text>'
    svg+='</svg>';body+=svg
    plot=ROOT/'reports/recall_curve.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(svg,encoding='utf8')
    body+='<h2>方法</h2><p>BGE-small-zh-v1.5 的固定 Xenova int8 ONNX 导出做 CLS/L2 向量；中文字符1/2/3gram BM25；混合检索取两路各前 100 名。缺少明确诗题和完整诗句时，若向量第一与第五名的相似度相差至少 0.02，就降低字词排名的权重。普通证据3首；同名先消歧，原文/作者/上下句由程序核验，解读由 '+esc(result['settings']['model'])+' 生成，温度0。代码检查语料哈希、引用ID与逐字引文，不能据此保证所有自由陈述语义正确。</p>'
    body+='<h2>行为验收</h2><ul>'+''.join('<li>'+esc(b['question'])+'：'+('通过' if b['passed'] else '失败')+'</li>' for b in result['behaviors'])+'</ul>'
    body+='<h2>逐例证据</h2>'
    for row in result['rows']:
        out=row['response'];body+='<details><summary>'+esc(row['strategy']+' · '+row['question'])+'</summary><pre>'+esc(out.get('answer',''))+'</pre>'
        body+=''.join('<p><a href="'+esc(ref['url'])+'">'+esc(ref['id']+' '+ref['author']+'《'+ref['title']+'》')+'</a>，记录 '+str(ref['record_index'])+' (从0开始)</p>' for ref in out.get('references',[]))+'</details>'
    long_path=ROOT/'evaluation/long_context.json'
    body+='<h2>长上下文验收</h2>'
    if long_path.exists():body+='<pre>'+esc(long_path.read_text(encoding='utf8'))+'</pre>'
    else:body+='<p>本次没有三位置长文本测试记录。</p>'
    pilot=ROOT/'runtime/independent-long-context.json'
    if pilot.exists():body+='<h3>独立生产后端定位实测</h3><pre>'+esc(pilot.read_text(encoding='utf8'))+'</pre>'
    long_answer=ROOT/'evaluation/last_long_answer.json'
    if long_answer.exists():body+='<h3>用户问题的长证据问答实测</h3><pre>'+esc(long_answer.read_text(encoding='utf8'))+'</pre>'
    body+='<h2>限制与下一步</h2><ul>'+''.join('<li>'+esc(x)+'</li>' for x in result['limitations'])+'</ul><p>未来：增加独立人工标注测试集、用两名评审核验诗意解释、比较 embedding 与重排、扩展长诗分块检索，按需做 LoRA。可选微调脚本只准备可追溯训练数据，不宣称已训练或提升。</p>'
    body+='<h2>运行与部署</h2><p>Web Demo 默认监听 127.0.0.1:7860；代码和启动步骤见 README.md。当前逐例结果见 evaluation/results.json。</p>'
    content='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>唐诗RAG实验报告</title><style>body{max-width:1050px;margin:40px auto;padding:0 24px;font:17px/1.75 system-ui;color:#203b3a;background:#faf8f2}h1,h2{line-height:1.3}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccd7d1;padding:10px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf1eb;padding:18px}details{border-bottom:1px solid #ccd7d1;padding:12px}a{color:#126a76}svg{width:100%;max-height:200px;margin:20px 0}</style>'+body+'</html>'
    path=ROOT/'reports/report.html';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf8')
    md='# 唐诗原文助教：中文领域 RAG 实验报告\n\n'
    md+='## 项目概述\n\n面向唐诗阅读的中文领域问答系统，支持原文、作者、诗句来源、诗意解读、多轮追问、同名消歧、引用与不确定回答。普通 Web 使用短 RAG；CLI 提供可交互长证据问答与定位验收。\n\n'
    md+='## 数据来源与处理\n\n固定 chinese-poetry/chinese-poetry commit `'+result['dataset']['source_commit']+'`，58个全唐诗JSON，去重后57,432首；本实验索引12,000首完整原诗。作者、诗题、段落保持原文，简繁归一用于检索。先保留指定常见诗题全部版本，再以稳定SHA256 ID补足；不是独立随机盲测。每个作品附源文件、记录序号、行号、URL和稳定ID。\n\n'
    md+='## 模型与方法\n\nBGE-small-zh-v1.5，固定 Xenova int8 ONNX 导出，CLS/L2，查询指令，CPU；词法对照为字符1/2/3gram BM25。先合并两路各前 100 名，再按诗题、作者和原句加分。没有明确题名和完整诗句且向量第一与第五名相差至少 0.02 时，降低字词排名的权重。生成器 `'+result['settings']['model']+'`，温度0、普通输出700 tokens、3首证据。三个策略使用同一消歧和生成策略。事实型原文/作者/首末上下句直接核验；解释生成后验证引用与引文。\n\n'
    md+='## 真实实验结果\n\n12条公开开发问题，包含简繁、引用片段、误引和语义描述；gold依据固定原诗。\n\n|策略|Top1|Recall@5|回答归属准确率代理|引用F1|检索均值/s|\n|---|---:|---:|---:|---:|---:|\n'
    for strategy,m in result['metrics'].items():md+='|'+strategy+'|'+ '|'.join(f'{m[k]:.3f}' for k in ['top1_accuracy','recall_at_5','answer_attribution_accuracy_proxy','citation_f1_macro','retrieval_latency_mean_seconds'])+'|\n'
    md+='\n![Recall@k曲线](recall_curve.svg)\n\n归属准确率代理要求非不确定状态、正确引用gold且包含作者。引用F1按文档身份计算；gold替代版本任一命中即recall=1。这些不是人工语义准确率。无效引用率为0只表示程序最终输出的ID有效；语义幻觉率未完成独立人工评审，不能声称为0。\n\n'
    md+='## 长上下文与多轮\n\n'
    if long_path.exists():
        for test in json.loads(long_path.read_text(encoding='utf8'))['tests']:
            md+='- '+test['position']+'：后端实际输入 '+str(test['backend_usage'].get('prompt_tokens'))+' tokens，精确复制 '+('通过' if test['passed'] else '未通过')+'，'+str(test['seconds'])+'秒。\n'
    if long_answer.exists():
        sample=json.loads(long_answer.read_text(encoding='utf8'));md+='\n可交互 `ask-long` 实测：'+sample['question']+'；后端输入 '+str(sample['usage']['prompt_tokens'])+' tokens，'+sample['mode']+'，引用与逐字引文校验 '+str(sample['generation_validation_passed'])+'。完整输出见 evaluation/last_long_answer.json。\n'
    md+='\n拒答、同名消歧与三轮作品记忆 '+str(sum(b['passed'] for b in result['behaviors']))+'/'+str(len(result['behaviors']))+' 项通过；单元测试命令见 README.md。长定位测试只证明复制定位能力，不等于长文复杂推理准确率。\n\n'
    md+='## 问题分析与迭代\n\n首次混合实现中，短诗题作为任意子串误匹配普通提问；修正为明确标题意图，并对完整半句匹配加分。首次真实结果保存在 evaluation/iteration1-results.json，逐例可核验。某些纯语义描述仍检索错误；无可靠生成时只显示不确定候选。原文存在异文，例如课本常见版本不一定等于本库版本。精确上下句使用原文锚点，避免生成器凭记忆续错。\n\n'
    md+='## Demo与运行\n\n本地 Web 默认监听127.0.0.1:7860。`python -m tangrag serve`，`bash run.sh evaluate`，`bash run.sh long-context`，`bash run.sh ask-long --question ...`。详细步骤见README，完整可独立阅读HTML为 reports/report.html。\n\n'
    md+='## 创新与改进方向\n\n用原文版本与可点击记录锚点支持可追溯引用；以诗句精确规则补足语义检索；把多轮作品选择与生成文字分开，明确事实提取和阅读解读。未来扩展独立人工标注集、人工陈述级幻觉审查、长诗分块与重排。LoRA可选，本次没有训练；已准备1000条保留来源的抽取示范并排除开发评测作品，不能称为已测提升。\n\n'
    (ROOT/'reports/current.md').write_text(md,encoding='utf8')

def long_context():
    from tokenizers import Tokenizer
    docs=load_docs();tokenizer_path=os.environ['TANGRAG_TOKENIZER']
    tokenizer=Tokenizer.from_file(str(__import__('pathlib').Path(tokenizer_path)/'tokenizer.json'))
    # Local token count is an estimate when tokenizer revisions differ. Backend usage is authoritative.
    known=next(d for d in docs if norm(d['title'])=='江雪' and norm(d['author'])=='柳宗元')
    obscure=next(d for d in docs if len(d['paragraphs']) in (2,3) and d['id']!=known['id'])
    targets=[known,obscure];pool=[d for d in docs if d['id'] not in {x['id'] for x in targets}]
    blocks=[];tokens=0
    for d in pool:
        block=f'[{d["id"]}] {d["text"]}\n'
        blocks.append(block);tokens+=len(tokenizer.encode(block).ids)
        if tokens>35400:break
    system='这是证据定位测试。仅从给定证据复制指定ID的首段。按 ID：原文首段 格式回答，不要解释。'
    positions=os.environ.get('TANGRAG_LONG_POSITIONS','early,middle,late').split(',');results=[]
    for position in positions:
        ordered=list(blocks);at={'early':0,'middle':len(blocks)//2,'late':len(blocks)}[position]
        ordered[at:at]=[f'[{d["id"]}] {d["text"]}\n' for d in targets]
        user='\n'.join(ordered)+'\n请按顺序复制 '+', '.join(d['id'] for d in targets)+' 的首段。'
        messages=[{'role':'system','content':system},{'role':'user','content':user}]
        estimated=len(tokenizer.encode(system+'\n'+user).ids)
        start=time.perf_counter();output=chat_completion(messages,400);answer=output['choices'][0]['message']['content'];usage=output.get('usage',{});actual=usage.get('prompt_tokens',0)
        correct=all(d['id'] in answer and norm(d['paragraphs'][0]) in norm(answer) for d in targets)
        record={'position':position,'input_sha256':hashlib.sha256(user.encode()).hexdigest(),'local_tokenizer':'user-supplied tokenizer (path omitted)','estimated_prompt_tokens':estimated,'backend_usage':usage,'measured_input_over_32768':actual>32768,'exact_target_copy_passed':correct,'passed':actual>32768 and correct,'seconds':round(time.perf_counter()-start,3),'answer':answer,'expected':{d['id']:d['paragraphs'][0] for d in targets}}
        results.append(record);write_json(ROOT/'evaluation/long_context.json',{'tests':results,'note':'Real original poetry distractors. Backend prompt_tokens is the measured input size; tokenizer estimate is disclosed separately. No claim of semantic long-document QA accuracy.'})
        print(json.dumps(record,ensure_ascii=False),flush=True)
    path=ROOT/'evaluation/results.json'
    if path.exists():render_report(json.loads(path.read_text(encoding='utf8')))
    return {'tests':results}

def comparison_targets(question, docs, normalized=None):
    """Resolve each explicit title independently, in the order requested."""
    marked = list(dict.fromkeys(norm(name) for name in re.findall('《([^》]+)》', question)))
    query = norm(question)
    groups = {}
    for doc in docs:
        if normalized is None:
            title, author = norm(doc['title']), norm(doc['author'])
        else:
            title, author = normalized[doc['id']][:2]
        if marked:
            if title not in marked:
                continue
        elif len(title) < 2 or author + title not in query:
            continue
        groups.setdefault(title, []).append(doc)
    if marked and set(marked) != groups.keys():
        return []
    names = marked or sorted(groups, key=query.index)
    authors = {entry[1] for entry in normalized.values()} if normalized is not None else {norm(doc['author']) for doc in docs}
    resolved = []
    for title in names:
        choices = groups[title]
        author = stated_author(question, title, authors) if marked else None
        named = [doc for doc in choices if norm(doc['author']) == author] if author else [
            doc for doc in choices if norm(doc['author']) + title in query]
        if author and not named:
            return []
        if not marked and not named:
            continue
        if len(named or choices) != 1:
            return []
        resolved.append((named or choices)[0])
    return resolved if 2 <= len(resolved) <= 4 else []


def compare_passages(question, evidence, targets):
    """Copy citations from the source even when generation misses part of the comparison."""
    fields = {f'passage_{position}': {'type': 'integer', 'minimum': 0,
                                     'maximum': len(work['paragraphs'])}
              for position, work in enumerate(targets, 1)}
    schema = {'type': 'object', 'properties': fields, 'required': list(fields),
              'additionalProperties': False}
    keys = [f'passage_{position}' for position in range(1, len(targets) + 1)]
    mapping = '\n'.join(f"{key} 对应 [{work['id']}] 《{work['title']}》"
                        for key, work in zip(keys, targets))
    prompt = '原文证据：\n' + evidence + '\n问题：' + question + '\n' + mapping
    system = '从证据中为每首指定的诗挑最贴合问题的一段，按括号中的段号填写，无法确定填 0。仅返回段号。'
    usage = {}
    reading_usage = {}
    unavailable = False
    try:
        response = chat_completion([{'role': 'system', 'content': system},
                                    {'role': 'user', 'content': prompt}], 100, schema=schema)
        usage = response.get('usage') or {}
        choice = json.loads(response['choices'][0]['message']['content'])
        numbers = [choice[key] for key in keys]
        valid = set(choice) == set(fields) and all(
            type(number) is int and 1 <= number <= len(work['paragraphs'])
            for number, work in zip(numbers, targets))
        if valid:
            lines = '\n'.join(f"{work['author']}《{work['title']}》 {work['paragraphs'][number - 1]}"
                              for number, work in zip(numbers, targets))
            analysis = chat_completion([
                {'role': 'system', 'content': '只根据提供的诗句，用简洁自然的简体中文比较这些诗的景物和感受。'
                 '写一小段约八十字的解读。不要引用原句，不用任何引号，不加标题或网址，原文由系统另附。'
                 '不要推断作者生平或写作背景。'},
                {'role': 'user', 'content': '原诗选段：\n' + lines + '\n问题（程序会附原诗）：' + question},
            ], 240)
            reading_usage = analysis.get('usage') or {}
            reading = analysis['choices'][0]['message']['content'].strip()
            valid = (0 < len(reading) <= 200 and
                     not re.search(r"""[\[\]“”‘’「」『』"']|https?://""", reading, re.I))
    except OSError:
        valid = False
        unavailable = True
    except (KeyError, TypeError, AttributeError, ValueError, IndexError):
        valid = False
    parts, references = [], []
    for position, work in enumerate(targets):
        reference = Assistant.reference(work)
        if valid:
            number = numbers[position]
            reference['evidence_indices'] = [number]
            text = work['paragraphs'][number - 1]
        else:
            text = '\n'.join(work['paragraphs'])
        parts.append(f"《{work['title']}》——{work['author']} [{work['id']}]\n{text}")
        references.append(reference)
    if unavailable:
        parts.append('生成服务暂时无法完成比较，先列出各首原文。')
    else:
        parts.append('一种读法：' + reading if valid else '这次未能核对全部选段，先列出各首原文。')
    return prompt, '\n\n'.join(parts), references, usage, reading_usage, valid


def ask_long(question, *, agent=None, save=True, require_comparison=False):
    """User-callable long evidence QA; measured context, fixed source references."""
    from tokenizers import Tokenizer
    from pathlib import Path
    if agent is None:
        r = Retriever()
        agent = Assistant(r)
    else:
        r = agent.retriever
    comparing = require_comparison or re.search('比较|对比|异同|相同点|不同点', norm(question))
    targets = comparison_targets(question, r.docs, r.normalized) if comparing else []
    if comparing and not targets and (require_comparison or len(re.findall('《([^》]+)》', question)) >= 2):
        return {'status': 'clarify', 'answer': '有诗名未收录或对应多首作品，请核对题名，补充作者并指定两到四首诗。',
                'references': []}
    policy = agent.ask(question, generate=False)
    if policy['status'] == 'refused' or (policy['status'] == 'clarify' and not targets) or policy.get('mode') == 'literal-search':
        return policy
    tokenizer_path=os.environ['TANGRAG_TOKENIZER']
    tokenizer=Tokenizer.from_file(str(Path(tokenizer_path)/'tokenizer.json'))
    target_ids = {work['id'] for work in targets}
    top = targets + [work for work in r.search(question, 5, 'hybrid') if work['id'] not in target_ids]
    seen = {work['id'] for work in top}
    ordered=top+[d for d in r.docs if d['id'] not in seen]
    blocks=[];used=[];count=0
    for d in ordered:
        if d['id'] in target_ids:
            numbered = '\n'.join(f'({index}){line}' for index, line in enumerate(d['paragraphs'], 1))
            block = f"[{d['id']}] {d['author']}《{d['title']}》\n{numbered}\n"
        else:
            block = f'[{d["id"]}] {d["text"]}\n'
        blocks.append(block)
        used.append(d)
        count += len(tokenizer.encode(block).ids)
        if count > 35400:
            break
    start = time.perf_counter()
    if targets:
        if not target_ids <= {work['id'] for work in used}:
            return {'status': 'clarify', 'answer': '所选原诗超过输入长度，请减少比较的作品。', 'references': []}
        prompt, answer, references, usage, reading_usage, verified = compare_passages(question, '\n'.join(blocks), targets)
    else:
        system = '你是唐诗原文助教。只依据证据回答，找不到就说不确定。原句逐字复制，解释标为一种读法。年代生平等无证据事实不要猜。引用真实作品ID如 [Txxxxxxxxxxxx]，不得生成网址。'
        prompt = '原文证据：\n' + '\n'.join(blocks) + '\n用户问题：' + question
        response = chat_completion([{'role': 'system', 'content': system},
                                    {'role': 'user', 'content': prompt}], 1000)
        answer = response['choices'][0]['message']['content']
        cited = checked_citations(answer, used)
        verified = bool(cited)
        usage = response.get('usage') or {}
        references = [agent.reference(r.by_id[wid]) for wid in sorted(cited)] if verified else policy['references']
        if not verified:
            answer = policy['answer']
    output = {'question': question, 'answer': answer,
              'mode': 'long-context-generated' if verified else 'verified-extraction-fallback',
              'generation_validation_passed': verified, 'references': references, 'usage': usage,
              'measured_input_over_32768': usage.get('prompt_tokens', 0) > 32768,
              'evidence_works': len(used), 'input_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
              'seconds': round(time.perf_counter() - start, 3),
              'limitation': 'Citation and quote validation do not establish semantic correctness of free-form claims.'}
    if targets:
        output['reading_usage'] = reading_usage
    if save:
        write_json(ROOT/'evaluation/last_long_answer.json',output)
    return output

def prepare_sft():
    # Optional: reserve evaluation poems completely. No training is run or claimed here.
    docs=load_docs();reserved={x for c in benchmark_cases(docs) for x in c['gold_ids']};train=[]
    for d in docs:
        if d['id'] in reserved or len(d['text'])>1000:continue
        train.append({'source_id':d['id'],'source_url':d['url'],'messages':[{'role':'system','content':'你是唐诗助教，仅依据证据回答并引用证据ID。'},{'role':'user','content':f'证据 [{d["id"]}] {d["text"]}\n请给出这首诗的题目、作者和首段。'},{'role':'assistant','content':f'《{d["title"]}》，{d["author"]}；首段：{d["paragraphs"][0]} [{d["id"]}]'}]})
        if len(train)>=1000:break
    path=ROOT/'data/sft/train.jsonl';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in train),encoding='utf8')
    result={'prepared_examples':len(train),'reserved_evaluation_ids':sorted(reserved),'training_executed':False,'warning':'Extractive synthetic demonstrations only. Optional LoRA requires independent validation, GPU scheduling and measured pre/post comparison.'};write_json(ROOT/'data/sft/manifest.json',result);return result
