"""Paired test of free recall, in-prompt retrieval and the complete deployed policy."""
from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.compare_retrieval import save, VALIDATION_FALLBACK
from scripts.evaluate_passages import dataset, SUITE_SHA
from tangrag.core import Assistant, Retriever, chat_completion, norm
from tangrag.evidence import MAX_PARAGRAPHS


FIELDS = ('author', 'title', 'quote')
SCHEMA = {'type': 'object', 'properties': {field: {'type': 'string'} for field in FIELDS},
          'required': list(FIELDS), 'additionalProperties': False}
PROMPT = ('请根据描述找一首唐诗。只选最切合的一首。输出 JSON，其中 author 是作者，title 是完整题名，'
          'quote 是支持判断的原诗一联。不要加书名号、序号之外的说明或译文。'
          '不确定时，三个字段全部填写空字符串。')
SYSTEMS = ['no_retrieval', 'retrieval', 'verified']
MULTI_PROMPT = ('请根据描述找一首唐诗。只选最切合的一首。输出 JSON，其中 author 是作者，title 是完整题名，'
                'quote 是能支持问题中所有线索的一到四联原诗。请逐字抄录每一联，保持原来的次序，'
                '不用抄无关的诗句。不要输出序号、书名号、译文或额外说明。不确定时，三个字段全部填写空字符串。')


def candidate_text(candidates):
    """Present the same source windows and local line numbers used by select_passage."""
    works = []
    for index, doc in enumerate(candidates, 1):
        window = doc.get('passage_window')
        paragraphs = ([doc['paragraphs'][n - 1] for n in window]
                      if window else doc['paragraphs'][:MAX_PARAGRAPHS])
        lines = ' '.join(f'({pos}){line}' for pos, line in enumerate(paragraphs, 1))
        works.append(f"{index} 《{doc['title']}》{doc['author']} {lines}")
    return '\n'.join(works)


def extract_completion(question, candidates, multi=False):
    suffix = ''
    if multi and candidates:
        suffix = '\n候选：\n' + candidate_text(candidates)
    elif candidates:
        sources = '\n\n'.join(doc['text'] for doc in candidates)
        suffix = '\n下面有五首检索候选。请依据其中的原文作答，没有对应作品就不要猜。\n' + sources
    response = chat_completion([{'role': 'system', 'content': MULTI_PROMPT if multi else PROMPT},
                                {'role': 'user', 'content': '问题：' + question + suffix}],
                               240 if multi else 180, schema=SCHEMA)
    message = response['choices'][0]['message']['content']
    row = dict(raw=message, usage=response.get('usage'), candidate_ids=[doc['id'] for doc in candidates])
    try:
        choice = json.loads(message)
        if not isinstance(choice, dict) or set(choice) != set(FIELDS):
            raise ValueError('Unexpected keys')
        row.update({name: choice[name].strip() for name in FIELDS})
        row['status'] = 'answered' if any(row[name] for name in FIELDS) else 'uncertain'
    except (ValueError, TypeError, KeyError, AttributeError):
        row.update(author='', title='', quote='', status='malformed')
    return row


def resolve(agent, question):
    output = agent.ask(question, strategy='passage')
    if output.get('generation_error') not in (None, VALIDATION_FALLBACK):
        raise RuntimeError('Generator unavailable')
    author = title = quote = ''
    if output['status'] == 'answered' and len(output['references']) == 1:
        source = output['references'][0]
        author, title = source['author'], source['title']
        index = output.get('evidence_index')
        if index and source['paragraphs'][index - 1] in output['answer']:
            quote = source['paragraphs'][index - 1]
        else:
            quote = next((part for part in source['paragraphs'] if part in output['answer']), '')
    return dict(author=author, title=title, quote=quote, status=output['status'], raw=output['answer'],
                references=[work['id'] for work in output.get('references', [])], usage=output.get('usage'))


def lookup(docs):
    by_name = defaultdict(list)
    for doc in docs:
        by_name[(norm(doc['author']), norm(doc['title']))].append(doc)
    return by_name


def score(result, case, index):
    """Original single-paragraph criterion. See audit_quotes for multi-paragraph answers.

    'unsupported' also includes a different length or format. It cannot measure hallucination.
    """
    candidates = index.get((norm(result['author']), norm(result['title'])), [])
    ids = {doc['id'] for doc in candidates}
    claimed = result['status'] == 'answered'
    normalized = norm(result['quote'])
    support = {doc['id'] for doc in candidates if normalized
               and any(norm(para) == normalized for para in doc['paragraphs'])}
    if 'references' in result:
        ids &= set(result['references'])
        support &= ids
    gold = set(case['gold_ids'])
    correct_title = claimed and bool(ids & gold)
    verified = bool(claimed and support & gold)
    return dict(claimed=claimed, attribution=correct_title, verifiable=verified,
                unsupported=bool(claimed and not support), unlisted=bool(claimed and not ids),
                wrong_work_supported=bool(claimed and support and not support & gold))


def totals(rows):
    result = {}
    for system in SYSTEMS:
        items = [row[system] for row in rows]
        scores = [item['score'] for item in items]
        counts = {key: sum(record[key] for record in scores) for key in scores[0]}
        counts['n'] = len(rows)
        counts['unsupported_fraction'] = round(counts['unsupported'] / counts['claimed'], 6) if counts['claimed'] else None
        counts['median_ms'] = round(median(item['ms'] for item in items), 2)
        counts['malformed'] = sum(item['status'] == 'malformed' for item in items)
        result[system] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--multi', action='store_true', help='Allow up to four supporting paragraphs in both controls')
    args = parser.parse_args()
    interim = args.output.with_suffix('.pending')
    if args.output.exists() or interim.exists():
        parser.error('Choose a new path')
    engine = Retriever()
    agent = Assistant(engine)
    index = lookup(engine.docs)
    cases = dataset(engine, 'blind')
    if args.smoke:
        cases = cases[:2]
    engine.search('小船在湖上，远山起云', 5, 'passage')
    rows = []
    for number, case in enumerate(cases):
        question = case['question']
        row = {'question': question, 'gold_ids': case['gold_ids']}
        rotation = number % len(SYSTEMS)
        for system in SYSTEMS[rotation:] + SYSTEMS[:rotation]:
            start = perf_counter()
            if system == 'verified':
                result = resolve(agent, question)
            else:
                candidates = engine.search(question, 5, 'passage') if system == 'retrieval' else []
                result = extract_completion(question, candidates, args.multi)
            result['ms'] = round((perf_counter() - start) * 1000, 2)
            result['score'] = score(result, case, index)
            row[system] = result
        rows.append(row)
        print('paired', len(rows), '/', len(cases), flush=True)
        save(interim, dict(rows=rows))
    summary = totals(rows)
    save(args.output, dict(summary=summary, rows=rows, temperature=0,
                           model=os.getenv('TANGRAG_MODEL', 'qwen3:4b-instruct-2507-q4_K_M').split('/')[-1],
                           sha256=SUITE_SHA, smoke=args.smoke, multi=args.multi,
                           scope='Same schema for free recall and candidate-assisted generation. Final pipeline uses verified text. Unmatched attribution may be a corpus variant.'))
    interim.unlink(missing_ok=True)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
