"""Verify lookups against the pinned poem text before rendering a citation."""
import json
import re


QUOTE = re.compile(r'“([^”\n]+)”|「([^」\n]+)」|『([^』\n]+)』|"([^"\n]+)"|‘([^’\n]+)’')
MAX_PARAGRAPHS = 18
MIN_PASSAGE_SCORE = 1.0
SELECTION_SCHEMA = {
    'type': 'object',
    'properties': {
        'poem': {'type': 'integer', 'minimum': 0, 'maximum': 5},
        'line': {'type': 'integer', 'minimum': 0, 'maximum': MAX_PARAGRAPHS},
    },
    'required': ['poem', 'line'],
    'additionalProperties': False,
}


def required_terms(question):
    """Only apply a literal AND to explicit requests for words in the same poem."""
    outside = QUOTE.sub(' ', question)
    if re.search('或|任选|任一|其中一个|不含|不出现|排除|分别|二选一|不必|不能有|不想要|不需要|'
                 '比较|区别|异同|对比|各自|解释|赏析|含义|意思|上下句|上一句|下一句', outside):
        return []
    scope = re.search('原文|正文|诗|词|字眼|篇|首|找|查|搜|《[^》]+》', outside)
    occurrence = re.search('同[一首篇在时]|共现|一起|都|缺一|既|又|还[得要]?有|也[有写]|均|并存|兼有|一并|'
                           '中有|里有|包含|含有|写有|出现|得有|找到|原词|原样|写进|用过|用了|用到|全写', outside)
    if not scope or not (occurrence or re.search('哪首|哪篇|找一首|查一首', outside)):
        return []
    terms = list(dict.fromkeys(match[match.lastindex].strip() for match in QUOTE.finditer(question)))
    if not 2 <= len(terms) <= 6 or not all(re.fullmatch(r'[\u3400-\u9fff]{1,20}', word) for word in terms):
        return []
    return terms


def matching_works(retriever, terms, context, titles):
    authors = {
        author for _, author, _ in retriever.normalized.values()
        if len(author) >= 2 and author in context and
        re.search(re.escape(author) + r'(?:的|诗|写|作|笔下|有|哪首|哪篇)', context)
    }
    for doc in retriever.docs:
        title, author, lines = retriever.normalized[doc['id']]
        if (authors and author not in authors) or (titles and title not in titles):
            continue
        if all(any(term in line for line in lines) for term in terms):
            yield doc


def select_passage(question, candidates, complete):
    """The model returns two local indices. The caller supplies the actual text and ID."""
    works = []
    for index, doc in enumerate(candidates, 1):
        window = doc.get('passage_window')
        paragraphs = ([doc['paragraphs'][number - 1] for number in window]
                      if window else doc['paragraphs'][:MAX_PARAGRAPHS])
        lines = ' '.join(f'({pos}){line}' for pos, line in enumerate(paragraphs, 1))
        works.append(f"{index} 《{doc['title']}》{doc['author']} {lines}")
    system = (
        '你是古诗检索员。根据问题中的人物、景物、动作和先后关系，从候选诗中选出内容相符的一首，并选一联作为依据。'
        '忽略候选顺序，题名相似或只有个别字相同不够。没找到、明显矛盾或拿不准时，两个数字都填 0。'
        '只输出 JSON，poem 是候选序号，line 是该候选括号内的原诗段落编号。'
    )
    user = '问题：' + question + '\n候选：\n' + '\n'.join(works)
    result = complete([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                      max_tokens=64, schema=SELECTION_SCHEMA)
    usage = result.get('usage')
    try:
        choice = json.loads(result['choices'][0]['message']['content'])
    except (IndexError, KeyError, TypeError, ValueError):
        return None, usage, 'malformed'
    if not isinstance(choice, dict) or set(choice) != {'poem', 'line'}:
        return None, usage, 'malformed'
    number, line = choice['poem'], choice['line']
    if type(number) is not int or type(line) is not int:
        return None, usage, 'malformed'
    if number == line == 0:
        return None, usage, 'no_match'
    if not 1 <= number <= len(candidates):
        return None, usage, 'invalid_poem'
    doc = candidates[number - 1]
    window = doc.get('passage_window')
    count = len(window) if window else len(doc['paragraphs'])
    if not 1 <= line <= min(count, MAX_PARAGRAPHS):
        return None, usage, 'invalid_line'
    if window:
        line = window[line - 1]
        if type(line) is not int or not 1 <= line <= len(doc['paragraphs']):
            return None, usage, 'invalid_line'
    agrees = (number == 1 and len(candidates) >= 2 and bool(doc.get('passage_indices'))
              and doc['rerank_score'] >= 0 and doc.get('clue_score', 0) >= 2.5
              and doc.get('passage_score', 0) - candidates[1].get('passage_score', 0) >= .5)
    if doc['rerank_score'] < MIN_PASSAGE_SCORE and not agrees:
        return None, usage, 'weak_match'
    return (doc, line), usage, 'selected'


def checked_citations(answer, evidence):
    """Reject unknown citations and quotations spliced across different poems."""
    if not isinstance(answer, str) or re.search(r'https?://', answer, re.I):
        return set()
    available = {doc['id']: doc for doc in evidence}
    tokens = re.findall(r'\[([^\]\n]*)\]', answer)
    cited = set(tokens)
    if not cited or not cited <= available.keys():
        return set()
    if answer.count('[') != len(tokens) or answer.count(']') != len(tokens):
        return set()
    texts = [re.sub(r'\s', '', ''.join(available[wid]['paragraphs'])) for wid in cited]
    if any(answer.count(left) != answer.count(right) for left, right in ('“”', '「」', '『』', '‘’')):
        return set()
    if answer.count('"') % 2:
        return set()
    for match in QUOTE.finditer(answer):
        quote = re.sub(r'\s', '', match[match.lastindex])
        if len(quote) >= 5 and not any(quote in text for text in texts):
            return set()
    return cited
