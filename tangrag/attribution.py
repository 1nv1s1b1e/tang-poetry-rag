"""Check explicit quotations against the whole collection before semantic retrieval."""
from collections import defaultdict
import re

from .dialogue import lines, locate, movement, clarify
from .evidence import QUOTE
from .text import norm


NON_LITERAL = re.compile(
    '比较|对比|异同|赏析|解读|寓意|含义|诗意|形容|为什么|怎么理解|意思|解释|改写|意境|'
    '修辞|用典|分别|各自|还是出自|或者|二选一|任选|续写|创作背景|生平|朝代|年代|背后故事'
)
VERIFY = re.compile('是不是|是否|有没有|找不到|请问|哪里|出自|是谁|谁写|谁作|写过|作者|确实|出处|'
                    '哪首|哪一首|哪篇|核对|核实|确认|对吗|原句|原文|诗里|查一下|哪位|真有|哪部|'
                    '哪个|是由|题目|诗名|正确吗|见于|写了|诗中|有这|归属|背错|记错|原话|有吗|在吗')
UNKNOWN_AUTHOR = re.compile(
    r'(?:是不是|真是|算是|作者是|作者为|出自|署名|请问|属于|是|由)(?:唐代诗人|诗人)?([\u3400-\u9fff]{2,4}?)'
    r'(?:的(?:诗|哪|作品|一句|原句)|写的|所作|作的|所写|写过|笔下)'
)
IGNORE_NAMES = {'哪位诗人', '哪个诗人', '什么人', '什么诗', '哪首诗', '哪位', '诗人',
                '同一个人', '同一人', '同一首', '这首诗', '这句诗', '哪一位'}
AUTHOR_BEFORE_TITLE = re.compile(
    r'(?:^|属于|出自|来自|认为|写在|请问|这句是|句是|说是|记得是|是不是|真是|是|在|问|查查|，|。|？)'
    r'(?:唐代诗人|诗人)?([\u3400-\u9fff]{2,4})的《')


class QuoteIndex:
    def __init__(self, docs):
        self.sources = defaultdict(dict)
        self.authors = set()
        for work in docs:
            author = norm(work['author'])
            if len(author) >= 2:
                self.authors.add(author)
            for number, (para, _, _, line) in enumerate(lines(work), 1):
                key = norm(line)
                if len(key) >= 4:
                    self.sources[key].setdefault(work['id'], []).append((number, para))


def named_author(text, authors, marked_text=None):
    matches = [name for name in authors if name in text]
    distinct = [name for name in matches if not any(name != other and name in other for other in matches)]
    if len(distinct) > 1:
        return None
    if marked_text:
        explicit = AUTHOR_BEFORE_TITLE.search(marked_text)
        if explicit:
            name = norm(explicit[1])
            if name not in IGNORE_NAMES and not re.search('是|问|说|在|记|这|诗|句|查|写|我|读|过|里|中|的', name):
                return name
        return distinct[0] if distinct else ''
    unknown = UNKNOWN_AUTHOR.search(text)
    if unknown and unknown[1] not in IGNORE_NAMES and not re.search('谁|哪|什么|同一|这句|一首|这首|可以|确认', unknown[1]):
        if distinct and not unknown[1].startswith(distinct[0]):
            return distinct[0]
        return unknown[1]
    return distinct[0] if distinct else ''


def highlights(doc, items, index, reference):
    marked = sorted({paragraph for quote in items
                     for _, paragraph in index.sources.get(quote, {}).get(doc['id'], [])})
    return dict(reference(doc), evidence_indices=marked)


def verify_claim(question, retriever, selected_id, reference):
    spans = [match[match.lastindex] for match in QUOTE.finditer(question)]
    if not 1 <= len(spans) <= 4:
        return None
    unquoted = QUOTE.sub(' ', question)
    context = norm(re.sub('《[^》]*》', ' ', unquoted))
    marked = {norm(title) for title in re.findall('《([^》]+)》', unquoted)}
    if NON_LITERAL.search(context) or movement(context)[0] or len(marked) > 1:
        return None
    quoted = [norm(part) for text in spans for part in re.split(r'[，。！？；、,.!?;]', text) if norm(part)]
    if not quoted or not all(4 <= len(part) <= 12 for part in quoted):
        return None
    if any(len(part) not in (5, 7) for part in quoted) and not (marked or VERIFY.search(context)):
        return None
    if len(quoted) == 1 and not (marked or VERIFY.search(context) or not context
                                 or re.search('写的|所作|写过|所写|还是|吗$|的诗|名下|所著|写下|作品|哪一|诗作', context)):
        return None
    if not hasattr(retriever, '_quote_index'):
        retriever._quote_index = QuoteIndex(retriever.docs)
    index = retriever._quote_index
    author = named_author(context, index.authors, unquoted if marked else None)
    if author is None:
        return clarify('请一次指定一位作者，或只给原句查询实际出处。')
    eligible = [set(index.sources.get(part, {})) for part in quoted]
    common = set.intersection(*eligible)
    title = next(iter(marked), '')
    if not author and not title and len(quoted) == 1 and not common:
        if '谁写' in context or '作者' in context:
            return clarify('这句暂时没有查到，请核对一下原句。')
        return None
    valid = [retriever.by_id[wid] for wid in sorted(common)
             if (not author or retriever.normalized[wid][1] == author)
             and (not title or retriever.normalized[wid][0] == title)]
    if not valid:
        corrections = []
        offered = set()
        for part in quoted:
            for wid in sorted(index.sources.get(part, {})):
                if wid not in offered and len(corrections) < 5:
                    corrections.append(highlights(retriever.by_id[wid], quoted, index, reference))
                    offered.add(wid)
        if len(quoted) > 1 and not common:
            reason = '这几句没有在同一首诗中出现。'
        elif not common:
            reason = '没有找到逐字相符的原句。'
        elif author and title:
            reason = '原句和指定的作者、题名没有同时对上。'
        elif author:
            reason = f'没有在{author}的作品中找到这句原文。'
        else:
            reason = f'没有在《{title}》中找到这句原文。'
        return dict(status='refused', reason='attribution_mismatch', mode='quote-check',
                    answer='按当前诗库核对，' + reason, references=[], selected_id=None, corrections=corrections)
    if len(valid) > 1:
        chosen = next((doc for doc in valid if doc['id'] == selected_id), None)
        if chosen is None:
            return clarify('这句在多首诗中出现过，请选择要看的作品。', options=[reference(doc) for doc in valid[:30]])
    else:
        chosen = valid[0]
    proof = highlights(chosen, quoted, index, reference)
    indices = proof['evidence_indices']
    selected = range(1, len(chosen['paragraphs']) + 1) if re.search('全文|全诗|整首|完整原文', context) else indices
    text = '\n'.join(chosen['paragraphs'][number - 1] for number in selected)
    reply = dict(status='answered', mode='quote-check', selected_id=chosen['id'], references=[proof],
                 answer=f"《{chosen['title']}》——{chosen['author']} [{chosen['id']}]\n{text}")
    locations = index.sources[quoted[-1]][chosen['id']]
    if len(locations) == 1:
        reply['position'] = locate(chosen, lines(chosen), locations[0][0])
    return reply
