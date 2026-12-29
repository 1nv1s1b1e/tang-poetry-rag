import hashlib,json,os,re,time
from .core import ROOT,Assistant,Retriever,load_docs,norm,write_json,chat_completion
from .evidence import QUOTE, checked_citations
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
    """Render only this evaluation and explicitly label separately saved long runs."""
    from html import escape

    data = result['dataset']
    metrics = result['metrics']
    rows = result['rows']
    enabled = any(record.get('generation_enabled') for record in metrics.values())
    usage_count = sum(bool(row['response'].get('usage')) for row in rows)
    mode = (f'已启用生成，{usage_count}/{len(rows)} 个回答返回了模型用量' if enabled
            else '未启用生成，本次只复测检索和原文抽取')
    tags = [f"运行时间 {result['created_at']}", mode,
            f"所用版本 {data['source_commit']}",
            f"读取 {len(data['source_files'])} 份原文，去重后 {data['unique_available']:,} 首，本次索引 {data['indexed_documents']:,} 首。"]
    headings = ['检索方式', 'Top1', 'Recall@5', '答对出处', '引用 F1', '平均检索耗时（毫秒）', '抽取回退']
    table = []
    for strategy, scores in metrics.items():
        table.append([strategy, f"{scores['top1_accuracy']:.1%}", f"{scores['recall_at_5']:.1%}",
                      f"{scores['answer_attribution_accuracy_proxy']:.1%}", f"{scores['citation_f1_macro']:.1%}",
                      f"{1000 * scores['retrieval_latency_mean_seconds']:.1f}", str(scores['extractive_fallback_count'])])
    directory = ROOT / 'reports'
    directory.mkdir(parents=True, exist_ok=True)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 320" role="img" aria-label="不同检索方法前五的命中率">',
           '<rect width="720" height="320" fill="#fffef8"/>']
    for tick in range(5):
        level = 250 - 49 * tick
        svg.append(f'<line x1="72" x2="654" y1="{level}" y2="{level}" stroke="#dbe6dd"/>')
        svg.append(f'<text x="16" y="{level+5}" fill="#456159">{tick*25}%</text>')
    for cutoff in range(1, 6):
        horizontal = 72 + (cutoff-1)*145
        svg.append(f'<text x="{horizontal-9}" y="282" fill="#456159">K={cutoff}</text>')
    for order, strategy in enumerate(metrics):
        examples = [row for row in rows if row['strategy'] == strategy]
        counts = [sum(bool(set(row['gold_ids']).intersection(row['retrieved_ids'][:cutoff]))
                      for row in examples) for cutoff in range(1, 6)]
        color = ['#166b5a', '#99542b', '#456c98', '#754973', '#5f6740'][order % 5]
        points = ' '.join(f'{72+offset*145},{250-196*count/len(examples):.2f}' for offset, count in enumerate(counts))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{70+120*order}" y="28" fill="{color}">{escape(strategy)}</text>')
    graph = ''.join(svg) + '</svg>'
    (directory / 'recall_curve.svg').write_text(graph, encoding='utf8')
    md = ['# 唐诗原文助教 · 开发题复测', *tags, '## 检索与引用',
          '| ' + ' | '.join(headings) + ' |\n|' + '---|' * len(headings) + '\n' +
          '\n'.join('| ' + ' | '.join(record) + ' |' for record in table), '![命中曲线](recall_curve.svg)']
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
            '<title>开发题复测 · 唐诗原文助教</title><style>body{max-width:960px;margin:32px auto;padding:0 22px;'
            'font:16px/1.8 system-ui;color:#183f39;background:#f6f6ed}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
            'table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #cbd6c9;padding:9px;text-align:left}'
            'details{padding:10px 0}summary{cursor:pointer}a{color:#275f51}svg{max-width:720px;width:100%}'
            'div{overflow-x:auto}</style><h1>唐诗原文助教 · 开发题复测</h1>',
            *[f'<p>{escape(tag)}</p>' for tag in tags], '<h2>检索与引用</h2><div><table><tr>',
            ''.join(f'<th>{escape(title)}</th>' for title in headings), '</tr>']
    for record in table:
        html.append('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in record) + '</tr>')
    html.extend(['</table></div>', graph])
    notes = ['命中率按每道题预先指定的作品编号计算。答对出处要求明确作答、引用目标作品并写出作者。'
             '引用 F1 也计入候选中的出处。这里的开发题已用于调整策略，不能代表全部唐诗问题。']
    checks = result['behaviors']
    passed = sum(test['passed'] for test in checks)
    notes.append(f'拒答、同名选择和追问通过 {passed}/{len(checks)} 项。')
    saved = ROOT / 'evaluation/last_long_answer.json'
    if saved.exists():
        sample = json.loads(saved.read_text(encoding='utf8'))
        tokens = (sample.get('usage') or {}).get('prompt_tokens')
        usage = f'实际输入 {tokens:,} tokens' if tokens else '后端未返回用量'
        notes.append(f"另存的长上下文请求（单独运行）{sample['question']} · {usage} · {sample['mode']}")
    long_path = ROOT / 'evaluation/long_context.json'
    if long_path.exists():
        for item in json.loads(long_path.read_text(encoding='utf8'))['tests']:
            used = (item.get('backend_usage') or {}).get('prompt_tokens')
            notes.append(f"另存的定位测试 {item['position']}，输入 {used if used else '未返回用量'}，"
                         + ('通过。' if item['passed'] else '未通过。'))
    md.extend(['## 评分说明与运行检查', *notes, '详细回答见 evaluation/results.json。'])
    html.extend(['<h2>评分说明与运行检查</h2>', *[f'<p>{escape(note)}</p>' for note in notes],
                 '<h2>逐题回答</h2>'])
    for row in rows:
        out = row['response']
        html.append('<details><summary>' + escape(row['strategy'] + ' · ' + row['question']) +
                    '</summary><pre>' + escape(out.get('answer', '')) + '</pre>')
        for ref in out.get('references', []):
            html.append('<p><a href="' + escape(ref['url'], quote=True) + '">' +
                        escape(f"{ref['author']}《{ref['title']}》 · {ref['id']}") + '</a></p>')
        html.append('</details>')
    html.append('</html>')
    (directory / 'report.html').write_text('\n'.join(html), encoding='utf8')
    (directory / 'current.md').write_text('\n\n'.join(md) + '\n', encoding='utf8')


def tokenizer_file():
    from pathlib import Path
    specific = os.getenv('TANGRAG_TOKENIZER')
    folder = Path(specific) if specific else ROOT / 'models/qwen-tokenizer'
    return folder / 'tokenizer.json'

def long_context():
    from tokenizers import Tokenizer
    docs=load_docs()
    tokenizer=Tokenizer.from_file(str(tokenizer_file()))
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


def numbered_block(work):
    numbered = '\n'.join(f'({index}){line}' for index, line in enumerate(work['paragraphs'], 1))
    return f"[{work['id']}] {work['author']}《{work['title']}》\n{numbered}\n"


def marked_block(work, position):
    return f'【指定作品 {position} 开始】\n{numbered_block(work)}【指定作品 {position} 结束】\n'


def place_targets(targets, fillers, placement):
    offsets = {'short': 0, 'early': 0, 'middle': len(fillers) // 2, 'late': len(fillers)}
    if placement not in offsets:
        raise ValueError('Unknown placement')
    offset = offsets[placement]
    order = [] if placement == 'short' else fillers.copy()
    order[offset:offset] = targets
    return order, offset


def passage_numbers(response, keys, targets):
    try:
        choice = json.loads(response['choices'][0]['message']['content'])
        if not isinstance(choice, dict) or set(choice) != set(keys):
            return None
        numbers = [choice[key] for key in keys]
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    return numbers if all(type(number) is int and 1 <= number <= len(work['paragraphs'])
                          for number, work in zip(numbers, targets)) else None


def safe_reading(text, excerpts):
    if not 0 < len(text) <= 200 or re.search(r"""[\[\]']|https?://|<[^>]+>""", text, re.I):
        return False
    remainder = QUOTE.sub('', text)
    if re.search('[“”‘’「」『』"]', remainder):
        return False
    allowed = [norm(line) for line in excerpts]
    for quoted in QUOTE.finditer(text):
        value = norm(quoted[quoted.lastindex])
        if not value or not any(value in line for line in allowed):
            return False
    return True


def explicit_evidence(question, targets):
    """Use an explicitly requested literal phrase only when it has one match in each work."""
    text = norm(re.sub(r'《[^》]+》', '', question))
    if re.search('不要|不含|不写|没有|不出现|不是|除去|避开|去掉|无须|别引|或是|或者|未写', text):
        return None
    hints = re.findall(r'(?:引用?|找出|挑出|选出)(?:一联|一句)?(?:直接|同时)?(?:描写|写到|写|提到|包含|含有)'
                       r'([\u3400-\u9fff]{1,6}?)的(?:一联|一句|诗句|两句|原句|段落)', text)
    if len(hints) != 1 or re.search('和|与|以及|或|及|意象', hints[0]):
        return None
    positions = []
    for work in targets:
        hits = [index for index, paragraph in enumerate(work['paragraphs'], 1)
                if hints[0] in norm(paragraph)]
        if len(hits) != 1:
            return None
        positions.append(hits[0])
    return hints[0], positions


def compare_passages(question, evidence, targets, *, review=False, trace=None, retain=True,
                     retry_reading=False, precise=False, check_terms=False):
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
    valid = False
    numbers = None
    trace = {} if trace is None else trace
    trace.update(initial=None, reviewed=None, review_usage={}, policy='review' if review else 'direct')
    try:
        response = chat_completion([{'role': 'system', 'content': system},
                                    {'role': 'user', 'content': prompt}], 100, schema=schema)
        usage = response.get('usage') or {}
        numbers = passage_numbers(response, keys, targets)
        trace['initial'] = numbers
        if review:
            focused = '\n'.join(numbered_block(work) for work in targets)
            check_prompt = '原文证据：\n' + focused + '\n问题：' + question + '\n' + mapping
            check = chat_completion([{'role': 'system', 'content': system},
                                     {'role': 'user', 'content': check_prompt}], 100, schema=schema)
            trace['review_usage'] = check.get('usage') or {}
            trace['review_sha256'] = hashlib.sha256(check_prompt.encode()).hexdigest()
            trace['reviewed'] = passage_numbers(check, keys, targets)
            numbers = trace['reviewed']
            trace['decision'] = ('abstain' if not numbers else 'rescued' if not trace['initial']
                                 else 'confirmed' if numbers == trace['initial'] else 'revised')
            literal = explicit_evidence(question, targets) if check_terms else None
            if literal and numbers:
                text, positions = literal
                trace['literal'] = dict(phrase=text, positions=positions, corrected=numbers != positions)
                numbers = positions
        valid = numbers is not None
        if valid:
            lines = '\n'.join(f"{work['author']}《{work['title']}》 {work['paragraphs'][number - 1]}"
                              for number, work in zip(numbers, targets))
            instruction = ('只根据提供的诗句，用简洁自然的简体中文比较这些诗的景物和感受。'
                           '写一小段约八十字的解读。不要引用原句，不用任何引号，不加标题或网址，原文由系统另附。'
                           '不要推断作者生平或写作背景。')
            if precise:
                instruction = ('只根据给出的诗联回答问题，逐句区分谁在何处做了什么。'
                               '不要把另一句里的人物、地点或动作移用到这里，原文没交代的地点与进度不要猜。'
                               '以简体中文给出一段约八十字的对照，分别指出两处细节。可以说“可读作”提示推测。'
                               '不直接引语，不使用引号，不附网址、标题、编号或背景。')
            analysis = chat_completion([
                {'role': 'system', 'content': instruction},
                {'role': 'user', 'content': '原诗选段：\n' + lines + '\n问题（程序会附原诗）：' + question},
            ], 240)
            reading_usage = analysis.get('usage') or {}
            reading = analysis['choices'][0]['message']['content'].strip()
            excerpts = [work['paragraphs'][number - 1] for work, number in zip(targets, numbers)]
            valid = safe_reading(reading, excerpts) if retain else (
                0 < len(reading) <= 200 and not re.search(r"""[\[\]“”‘’「」『』"']|https?://""", reading, re.I))
            trace['initial_reading_valid'] = valid
            if retry_reading and not valid:
                trace['retry_usage'] = {}
                style = ('请用自己的话回答提问，只解释两处或多处场景的差别，不复述字词。'
                         '每首一句，总长不超过一百字。不要使用直接引语、作品编号、网址或引号。'
                         '不得编造任何额外事件、背景与人物。')
                retry = chat_completion([
                    {'role': 'system', 'content': style},
                    {'role': 'user', 'content': '待解读的原文：\n' + lines + '\n问题：' + question},
                ], 200)
                trace['retry_usage'] = retry.get('usage') or {}
                reading = retry['choices'][0]['message']['content'].strip()
                valid = safe_reading(reading, excerpts)
    except OSError:
        valid = False
        unavailable = True
    except (KeyError, TypeError, AttributeError, ValueError, IndexError):
        valid = False
    has_passages = bool(numbers and (not review or trace['reviewed']) and (valid or (retain and review)))
    trace.update(has_passages=has_passages, reading_valid=valid)
    parts, references = [], []
    for position, work in enumerate(targets):
        reference = Assistant.reference(work)
        if has_passages:
            number = numbers[position]
            reference['evidence_indices'] = [number]
            text = work['paragraphs'][number - 1]
        else:
            text = '\n'.join(work['paragraphs'])
        parts.append(f"《{work['title']}》——{work['author']} [{work['id']}]\n{text}")
        references.append(reference)
    if has_passages and not valid:
        parts.append('解读暂时不可用或未通过引文核对，以上保留选中的原句。')
    elif unavailable:
        parts.append('生成服务暂时无法完成比较，先列出各首原文。')
    else:
        parts.append('一种读法：' + reading if valid else '这次未能核对全部选段，先列出各首原文。')
    return prompt, '\n\n'.join(parts), references, usage, reading_usage, valid


def ask_long(question, *, agent=None, save=True, require_comparison=False, review=None):
    """User-callable long evidence QA; measured context, fixed source references."""
    from tokenizers import Tokenizer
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
    tokenizer=Tokenizer.from_file(str(tokenizer_file()))
    target_ids = {work['id'] for work in targets}
    top = targets + [work for work in r.search(question, 5, 'hybrid') if work['id'] not in target_ids]
    seen = {work['id'] for work in top}
    ordered=top+[d for d in r.docs if d['id'] not in seen]
    blocks=[];used=[];count=0
    for d in ordered:
        if d['id'] in target_ids:
            position = next(idx for idx, work in enumerate(targets, 1) if work['id'] == d['id'])
            block = marked_block(d, position)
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
        trace = {}
        review = require_comparison if review is None else review
        prompt, answer, references, usage, reading_usage, verified = compare_passages(
            question, '\n'.join(blocks), targets, review=review, trace=trace, retry_reading=review, precise=True,
            check_terms=review)
    else:
        system = '你是唐诗原文助教。只依据证据回答，找不到就说不确定。原句逐字复制，解释标为一种读法。年代生平等无证据事实不要猜。引用真实作品ID如 [Txxxxxxxxxxxx]，不得生成网址。'
        prompt = '原文证据：\n' + '\n'.join(blocks) + '\n用户问题：' + question
        try:
            response = chat_completion([{'role': 'system', 'content': system},
                                        {'role': 'user', 'content': prompt}], 1000)
            answer = response['choices'][0]['message']['content']
            cited = checked_citations(answer, used)
            usage = response.get('usage') or {}
        except (KeyError, TypeError, AttributeError, OSError, ValueError, IndexError):
            cited, usage = set(), {}
        verified = bool(cited)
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
        output['selection_trace'] = trace
    output['status'] = 'answered' if verified else 'uncertain'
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
