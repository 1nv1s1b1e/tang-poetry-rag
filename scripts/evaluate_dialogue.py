"""Replay fixed multi-turn conversations against a local /api/chat endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from opencc import OpenCC
from tangrag.core import ROOT as DATA_ROOT

ROOT = Path(__file__).resolve().parents[1]
convert = OpenCC('t2s').convert
SUITES = {
    'cases': '363b13e3f4461e4dcc88f90ab67358597a994b73dc3554e88ec6eb77c550364c',
    'transfer': 'a7646d0ffaee3c739c87afc7cb9e640f8fa263e088565eae9b79998b26831f65',
    'audit': '1d1cebc14a55e346ce12e1d767c21a0e0c7d7f34fb4a6626692c148ea97fd0b3',
}


def norm(text):
    return re.sub(r'[\W_]', '', convert(text))


def load_cases(suite='cases'):
    raw = (ROOT / f'evaluation/dialogue-{suite}.json').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SUITES[suite]:
        raise ValueError(f'Question set changed: {suite}')
    cases = json.loads(raw.decode('utf8'))
    ids = {v[0] for v in cases['works'].values()}
    with (DATA_ROOT / 'data/documents.jsonl').open(encoding='utf8') as f:
        docs = {d['id']: d for d in map(json.loads, f) if d['id'] in ids}
    works = {}
    for title, (wid, author) in cases['works'].items():
        d = docs[wid]
        if (norm(d['title']), norm(d['author'])) != (title, author):
            raise ValueError(f'Attribution mismatch for {wid}')
        lines = [s.strip() for p in d['paragraphs']
                 for s in re.split(r'[，。！？；、,.!?;]', p) if s.strip()]
        works[title] = dict(id=wid, author=author, title=title, lines=lines)
    for turns in cases['groups'].values():
        for title, question, target, *_ in turns:
            lines = works[title]['lines']
            if isinstance(target, int):
                if not 1 <= target <= len(lines):
                    raise ValueError(question)
            elif target not in ('首句边界', '末句边界', '作者', '候选', '缺少诗句'):
                raise ValueError(target)
            for quote in re.findall('“([^”]+)”', question):
                if norm(quote) not in map(norm, lines):
                    raise ValueError(f'Unknown line in {title}: {quote}')
    return works, cases['groups']


def check(work, target, actual):
    wid = work['id']
    kind = '单句' if isinstance(target, int) else target
    status = 'clarify' if kind in ('候选', '缺少诗句') else 'answered'
    expected = dict(status=status, id=wid, title=work['title'], author=work['author'], kind=kind)
    answer = norm(actual['answer'])
    refs = set(actual['references'])
    selected = actual['selected_id']
    if kind == '候选':
        options = set(actual['options'])
        ok = len(options) >= 2 and wid in options and '选' in answer
    elif kind == '缺少诗句':
        ok = (selected in (None, wid) and bool(re.search('请|补充|指定|哪', answer))
              and bool(re.search('诗句|原句|哪一句|哪句|具体.*句', answer)))
    else:
        identity = selected == wid and refs == {wid} and f'[{wid}]' in actual['answer']
        attribution = work['title'] + work['author'] + norm(wid)
        body = answer.removeprefix(attribution).removesuffix(attribution)
        if kind == '单句':
            line = work['lines'][target - 1]
            expected.update(line=target, text=line)
            ok = body in {prefix + norm(line) for prefix in
                          ('', '首句', '末句', '下一句', '上一句', '首句是', '末句是', '下一句是', '上一句是')}
        elif kind == '作者':
            ok = work['author'] in answer
        else:
            direction = '上一句' if kind == '首句边界' else '下一句'
            ok = direction in body and bool(re.search('没有|无对应|不存在|已是|已到', body))
            ok = ok and not any(norm(s) in body for s in work['lines'])
        ok = identity and ok
    return expected, bool(ok and actual['status'] == status)


def tally(values):
    values = list(values)
    return {'passed': sum(values), 'total': len(values)}


def evaluate(post, suite='cases', strategy='hybrid'):
    works, groups = load_cases(suite)
    rows, sessions, group_pass, categories = [], {}, {}, {}
    for name, turns in groups.items():
        tokens, choices = {}, {}
        for index, (title, question, target, *slot) in enumerate(turns, 1):
            lane = slot[0] if slot else 'A'
            work = works[title]
            payload = {'question': question, 'strategy': strategy}
            if lane in tokens:
                payload['session_id'] = tokens[lane]
            if lane in choices:
                payload['selected_id'] = choices.pop(lane)
            out = post(payload)
            sid = out['session_id']
            if not sid or sid != tokens.setdefault(lane, sid) or len(set(tokens.values())) != len(tokens):
                raise ValueError(f'Invalid session continuity in {name} turn {index}')
            actual = {k: out.get(k) for k in ('status', 'answer', 'selected_id')}
            for key in ('references', 'options'):
                actual[key] = [d['id'] for d in out.get(key, [])]
            if target == '候选' and work['id'] in actual['options']:
                choices[lane] = work['id']
            expected, passed = check(work, target, actual)
            rows.append({'group': name, 'turn': index, 'lane': lane, 'question': question,
                         'choice': payload.get('selected_id'), 'expected': expected,
                         'actual': actual, 'pass': passed})
            sessions.setdefault((name, lane), []).append(passed)
            categories.setdefault(expected['kind'], []).append(passed)
            group_pass[name] = group_pass.get(name, True) and passed
    return {'suite': suite, 'sha256': SUITES[suite], 'strategy': strategy,
            'turns': tally(r['pass'] for r in rows), 'groups': tally(group_pass.values()),
            'sessions': tally(all(v) for v in sessions.values()),
            'by_kind': {k: tally(v) for k, v in categories.items()},
            'by_group': {k: tally(r['pass'] for r in rows if r['group'] == k) for k in groups},
            'details': rows}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--suite', choices=SUITES, default='cases')
    parser.add_argument('--strategy', choices=['hybrid', 'rerank', 'passage'], default='hybrid')
    parser.add_argument('--output', type=Path, default=Path('runtime/dialogue-eval.json'))
    args = parser.parse_args()
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?/?', args.base_url):
        parser.error('Use a local HTTP endpoint')
    if args.output.exists():
        parser.error('Output already exists. Choose a new file.')
    url = args.base_url.rstrip('/') + '/api/chat'
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def post(payload):
        req = Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        with opener.open(req, timeout=120) as response:
            return json.load(response)

    result = evaluate(post, args.suite, args.strategy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'details'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
