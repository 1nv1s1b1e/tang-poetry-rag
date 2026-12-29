import json,os,secrets,threading
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from .core import ROOT, STRATEGIES, Assistant
from .rerank import model_present
from .evaluation import ask_long
from .dialogue import lines
from .passages import available as passages_present
app=FastAPI(title='唐诗原文助教',docs_url='/docs')
_agent=None;_sessions={};_lock=threading.Lock()
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=3000)
    session_id:str|None=None
    selected_id:str|None=None
    strategy:str='hybrid'
    long_context: bool = False


def can_compare():
    directory = os.getenv('TANGRAG_TOKENIZER')
    return bool(directory and (Path(directory) / 'tokenizer.json').is_file())


@app.get('/health')
def health():
    try:
        metadata=json.loads((ROOT/'data/index/metadata.json').read_text(encoding='utf8'))
        ready=all((ROOT/'data/index'/f).exists() for f in ('vectors.npy','bm25.npz','vocabulary.json'))
        return {'status':'ready' if ready else 'index incomplete','corpus_documents':metadata['documents'],
                'listen_policy':'127.0.0.1 only','assistant_loaded':_agent is not None,
                'reranker_available': model_present(ROOT), 'long_context_available': can_compare(),
                'passages_available': passages_present(ROOT) and model_present(ROOT)}
    except (FileNotFoundError,KeyError):
        return {'status': 'index not ready', 'corpus_documents': None, 'listen_policy': '127.0.0.1 only',
                'long_context_available': False}
@app.get('/report')
def report():
    path=ROOT/'reports/report.html'
    if not path.exists():raise HTTPException(404,'Run evaluation first')
    return FileResponse(path)

@app.get('/comparison')
def comparison():
    return FileResponse(ROOT / 'reports/iteration4-ranking.png', media_type='image/png')

@app.post('/api/chat')
def chat(body:Question):
    global _agent
    if body.strategy not in STRATEGIES:raise HTTPException(400,'Unknown strategy')
    if body.long_context and not can_compare():
        raise HTTPException(503, '请先为长上下文比较配置生成模型的分词器。')
    if not body.long_context and body.strategy in ('rerank', 'passage') and not model_present(ROOT):
        raise HTTPException(503, '请先下载重排模型，或切换为自适应混合检索。')
    if not body.long_context and body.strategy == 'passage' and not passages_present(ROOT):
        raise HTTPException(503, '请先建立段落索引，或切换为原诗重排。')
    # One shared CPU encoder; serialize to keep memory and CPU usage bounded.
    with _lock:
        if _agent is None:_agent=Assistant()
        sid=body.session_id if body.session_id in _sessions else secrets.token_urlsafe(20)
        if sid not in _sessions and len(_sessions) >= 200:
            _sessions.pop(next(iter(_sessions)))
        session = _sessions.setdefault(sid, {'history': [], 'selected_id': None, 'position': {}})
        selected=body.selected_id or session['selected_id']
        if body.selected_id and body.selected_id not in _agent.retriever.by_id:raise HTTPException(400,'Unknown work identity')
        same_work = selected == session['selected_id']
        if body.long_context:
            out = ask_long(body.question, agent=_agent, save=False, require_comparison=True)
            out.setdefault('status', 'answered' if out.get('generation_validation_passed') else 'uncertain')
        else:
            out = _agent.ask(body.question, selected_id=selected, strategy=body.strategy,
                             history=session['history'] if same_work else [],
                             position=session['position'] if same_work else {})
        active = out.get('selected_id') if out['status'] in ('answered', 'clarify') else None
        if active != session['selected_id'] or not active:
            session['history'] = []
        if active:
            session['history'] = (session['history'] + [{'role': 'user', 'content': body.question}])[-8:]
        session['selected_id'] = active
        session['position'] = out.get('position') or {}
        if active and session['position']:
            out['reading_lines'] = [line[-1] for line in lines(_agent.retriever.by_id[active])]
        out['session_id']=sid
        return out
@app.get('/',response_class=HTMLResponse)
def home():return (ROOT/'static/index.html').read_text(encoding='utf8')
