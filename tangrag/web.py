import json,secrets,threading
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from .core import ROOT, STRATEGIES, Assistant
from .rerank import model_present
app=FastAPI(title='唐诗原文助教',docs_url='/docs')
_agent=None;_sessions={};_lock=threading.Lock()
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=3000)
    session_id:str|None=None
    selected_id:str|None=None
    strategy:str='hybrid'
@app.get('/health')
def health():
    try:
        metadata=json.loads((ROOT/'data/index/metadata.json').read_text(encoding='utf8'))
        ready=all((ROOT/'data/index'/f).exists() for f in ('vectors.npy','bm25.npz','vocabulary.json'))
        return {'status':'ready' if ready else 'index incomplete','corpus_documents':metadata['documents'],
                'listen_policy':'127.0.0.1 only','assistant_loaded':_agent is not None,
                'reranker_available': model_present(ROOT)}
    except (FileNotFoundError,KeyError):return {'status':'index not ready','corpus_documents':None,'listen_policy':'127.0.0.1 only'}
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
    if body.strategy == 'rerank' and not model_present(ROOT):
        raise HTTPException(503, '请先下载重排模型，或切换为自适应混合检索。')
    # One shared CPU encoder; serialize to keep memory and CPU usage bounded.
    with _lock:
        if _agent is None:_agent=Assistant()
        sid=body.session_id if body.session_id in _sessions else secrets.token_urlsafe(20)
        if len(_sessions)>200:_sessions.pop(next(iter(_sessions)))
        session=_sessions.setdefault(sid,{'history':[],'selected_id':None})
        selected=body.selected_id or session['selected_id']
        if body.selected_id and body.selected_id not in _agent.retriever.by_id:raise HTTPException(400,'Unknown work identity')
        out=_agent.ask(body.question,selected_id=selected,history=session['history'],strategy=body.strategy)
        session['history']=(session['history']+[{'role':'user','content':body.question}])[-8:]
        if out['status']=='answered':session['selected_id']=out.get('selected_id')
        elif out['status'] in ('clarify', 'uncertain'):session['selected_id']=None
        out['session_id']=sid
        return out
@app.get('/',response_class=HTMLResponse)
def home():return (ROOT/'static/index.html').read_text(encoding='utf8')
