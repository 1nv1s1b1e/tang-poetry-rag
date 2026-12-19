"""Navigate the original text without letting a generator guess the next line."""
import re

from .evidence import QUOTE
from .text import norm


CLAUSE = re.compile(r'[^，。！？；、,.!?;]+[，。！？；、,.!?;]?')
DIRECTION_SUFFIX = (r'(?:面|边|头|方|边的|面的|头的)?(?:还(?:有|能)|紧?接着|紧挨着|跟着|紧跟着|再|的)?'
                    r'(?:找|读|数|走|移|看|来|背|念|接|退|推|翻|挪|说|一共|隔了)?'
                    r'(?:的|那|这|哪|是|是哪|还有|再|又)?(?:一|1)?句')
FORWARD = re.compile(r'(?:下|后|接下来|接下去)' + DIRECTION_SUFFIX)
BACKWARD = re.compile(r'(?:上|前|往回|回退|倒回|退回)' + DIRECTION_SUFFIX)
RESUME = re.compile(r'(?:请|那|好|就|再|然后|能否|能|可以|帮我|顺着|麻烦|能不能){0,6}'
                    r'(?:继续|接着|接下去|再来|再读|再接|再看|往下|向后|往后|下面|再背|再念|下句)'
                    r'(?:往下|向后|往后|接着|继续|再)?(?:念|来|说|背|读|接|看|朗读)?(?:一|1)?'
                    r'(?:句|句诗)?(?:呢|吧|吗|好吧|好吗|可以吗|试试|给我听){0,4}')
ORDINAL = re.compile(r'第([0-9]{1,4}|[零〇一二两三四五六七八九十百]{1,5})句')
FIRST = re.compile(r'首句|(?:起头|开篇|开头|最初|最开始)(?:的)?(?:那)?(?:一|1)?句|从头(?:开始)?(?:读|念|背|来)|第一句|第1句')
LAST = re.compile(r'末句|尾句|(?:最后|结尾|最末|收尾|末尾)(?:的)?(?:那)?(?:一|1)?句')
AUTHOR = re.compile(r'作者|谁写|谁作|何人(?:所)?写|出自谁|谁的诗|哪位诗人|哪位写')
SWITCH = re.compile(r'换一首|另一首|换首|改读|换到|换个|换一篇')
NO_ANCHOR = '请先指定哪一句，或先问某首诗的首句。'


def number(text):
    if text.isascii():
        return int(text)
    digits = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
              '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    if not re.fullmatch(r'(?:[一二两三四五六七八九]百)?(?:零|〇)?(?:[一二两三四五六七八九]?十)?[一二两三四五六七八九]?', text):
        return 0
    value = 0
    for unit, weight in [('百', 100), ('十', 10)]:
        if unit in text:
            leading, text = text.split(unit)
            value += weight * digits.get(leading, 1)
    return value + digits.get(text.lstrip('零〇'), 0)


def movement(query):
    forward = FORWARD.search(LAST.sub('', query)) or RESUME.fullmatch(query)
    backward = BACKWARD.search(query) or re.fullmatch(
        r'(?:请|再|那|继续)*(?:向前|往前|往回|回去|退回|倒回|往上|向上)(?:读|看|退|走|念|移)?(?:一句)?(?:呢|吧|吗)*', query)
    order = ORDINAL.search(query)
    first, last = FIRST.search(query), LAST.search(query)
    if (forward and backward) or (first and last) or len(ORDINAL.findall(query)) > 1:
        return 'ambiguous', 0
    if forward or backward:
        return 'relative', 1 if forward else -1
    if order:
        return 'absolute', number(order[1])
    if first or last:
        return 'absolute', 1 if first else -1
    return None, 0


def lines(work):
    parts = []
    for paragraph, original in enumerate(work['paragraphs'], 1):
        for match in CLAUSE.finditer(original):
            content = match.group().strip()
            if content and norm(content):
                start = match.start() + len(match.group()) - len(match.group().lstrip())
                parts.append((paragraph, start, start + len(content), content))
    return parts


def locate(work, parts, index):
    paragraph, start, end, _ = parts[index - 1]
    return dict(work_id=work['id'], index=index, total=len(parts),
                paragraph=paragraph, start=start, end=end)


def active_index(position, work, parts):
    if not isinstance(position, dict) or position.get('work_id') != work['id']:
        return None
    index = position.get('index')
    return index if type(index) is int and 1 <= index <= len(parts) else None


def mentions(text, parts):
    query = norm(text)
    matches = [(query.rfind(norm(item[-1])), index) for index, item in enumerate(parts, 1)
               if len(norm(item[-1])) >= 3 and norm(item[-1]) in query]
    if not matches:
        return []
    last = max(offset for offset, _ in matches)
    return [index for offset, index in matches if offset == last]


def exact_excerpt(quote, parts):
    """An explicit quote must match full clauses, including when two are pasted together."""
    result = []
    for start in range(len(parts)):
        combined = ''
        for index in range(start, len(parts)):
            combined += norm(parts[index][-1])
            if combined == quote:
                result.append(index + 1)
                break
            if not quote.startswith(combined):
                break
    return result


def extract_line(question, work, position=None, history=None):
    kind, value = movement(norm(QUOTE.sub('', question)))
    if kind is None:
        return None
    parts = lines(work)
    if not parts or kind == 'ambiguous':
        return 'clarify', '请指定要读的那一句，或只选一个方向。', None
    anchor = active_index(position, work, parts)
    if kind == 'relative':
        quoted = [norm(match[match.lastindex]) for match in QUOTE.finditer(question)]
        direct = exact_excerpt(quoted[-1], parts) if quoted else mentions(question, parts)
        if quoted and not direct:
            return 'clarify', '没有在这首诗里找到所引诗句，请核对原句。', None
        if len(direct) > 1:
            return 'clarify', '原诗中不止一处有这句，请先指定第几句。', None
        if direct:
            anchor = direct[0]
        else:
            plain = norm(QUOTE.sub('', question))
            order = ORDINAL.search(plain)
            if order:
                anchor = number(order[1])
            elif FIRST.search(plain):
                anchor = 1
            elif LAST.search(plain):
                anchor = len(parts)
            if anchor is not None and not 1 <= anchor <= len(parts):
                return 'clarify', f'这首诗共 {len(parts)} 句，请先核对起始句。', None
        if anchor is None and position is None:
            for item in reversed(history or []):
                if item.get('role') == 'user':
                    found = mentions(item.get('content', ''), parts)
                    if found:
                        anchor = found[0] if len(found) == 1 else None
                        break
        if anchor is None:
            return 'clarify', NO_ANCHOR, None
        target = anchor + value
        if not 1 <= target <= len(parts):
            message = '已到末句，没有下一句。' if value > 0 else '已到首句，没有上一句。'
            return 'verified', message, locate(work, parts, anchor)
    else:
        target = len(parts) if value == -1 else value
        if not 1 <= target <= len(parts):
            return 'clarify', f'这首诗共 {len(parts)} 句，请指定其中的一句。', None
    return 'verified', parts[target - 1][-1], locate(work, parts, target)


def clarify(message, work=None, options=None):
    response = dict(status='clarify', answer=message, references=[], selected_id=work['id'] if work else None)
    if options:
        response['options'] = options
    return response


def answer_for(work, body, reference, position=None):
    attribution = f"《{work['title']}》——{work['author']} [{work['id']}]"
    result = dict(status='answered', mode='verified-extraction', selected_id=work['id'],
                  answer=(body + '\n' if body else '') + attribution, references=[reference(work)],
                  usage=None, generation_error=None)
    if position:
        result['position'] = position
    return result


def stated_author(question, title, authors):
    """Recognize a known author immediately preceding a marked title."""
    for marked in re.finditer(r'《([^》]+)》', question):
        if norm(marked[1]) != title:
            continue
        before = norm(question[:marked.start()]).removesuffix('的')
        matches = [author for author in authors if len(author) >= 2 and before.endswith(author)]
        if matches:
            return max(matches, key=len)
    return None


def handle(question, retriever, explicit, selected, position, history, reference):
    """Return None when the normal retrieval and evidence policy should handle the question."""
    query = norm(question)
    plain = norm(QUOTE.sub('', question))
    kind, _ = movement(plain)
    source = re.search('出自|哪首|哪个作品|来源|何诗', plain)
    author = AUTHOR.search(plain) and not re.search('背景|赏析|意象|情感|表达|为什么|写作|含义|原文|全文', plain)
    switching = SWITCH.search(plain) and not explicit and not QUOTE.search(question)
    if switching and (kind or author or re.search('接着读|继续读|换一首诗?$', plain)):
        return clarify('想换到哪一首？请给出诗名或原句。')
    if kind and re.search('意思|解释|含义|赏析|意象|意境|表达|情感|为何|为什么|怎么理解', plain):
        return clarify('你想先接读诗句还是解读诗意？可以先问要读的那一句，再问这句的意思。', explicit or selected)
    if not kind and not source and not author:
        return None
    if '《' in question and not explicit:
        if kind or author:
            return clarify('没有找到指定诗名，请核对题名或补充原诗。')
        return None
    work = explicit
    quote = QUOTE.search(question)
    if not work and (quote or source or kind == 'relative' or author):
        quoted = norm(quote[quote.lastindex]) if quote else query
        if len(quoted) >= 3 and (quote or len(quoted) >= 5):
            matches = [doc for doc in retriever.docs if any(
                len(line) >= (3 if quote else 5) and line in quoted for line in retriever.normalized[doc['id']][2])]
            if quote:
                matches = [doc for doc in matches if exact_excerpt(quoted, lines(doc))]
            if matches:
                named = [doc for doc in matches if norm(doc['author']) in query]
                matches = named or matches
                if selected in matches:
                    work = selected
                elif len(matches) == 1:
                    work = matches[0]
                elif kind or quote:
                    return clarify('有几首诗都写了这句，请选择一首。', options=[reference(doc) for doc in matches[:30]])
        if quote and not work and (kind or author):
            return clarify('没有找到这句原诗，请核对所引诗句或指定诗名。')
    if not work and selected and not SWITCH.search(plain):
        contextual = re.search('这首|这句|此诗|它|刚才|上面|刚刚', plain)
        if kind or (author and (contextual or len(plain) <= 9) and not quote):
            work = selected
    if not work:
        if kind and not explicit:
            return clarify(NO_ANCHOR if kind == 'relative' else '请先指定诗名或原句。')
        return None
    if kind:
        status, body, cursor = extract_line(question, work, position, history)
        if status == 'clarify':
            return clarify(body, work)
        return answer_for(work, body, reference, cursor)
    parts = lines(work)
    found = mentions(question, parts)
    cursor = active_index(position, work, parts)
    if len(found) == 1:
        cursor = found[0]
    if author:
        return answer_for(work, '', reference, locate(work, parts, cursor) if cursor else None)
    if source and len(found) == 1:
        result = answer_for(work, '', reference, locate(work, parts, cursor))
        result['answer'] += '\n' + '\n'.join(work['paragraphs'])
        return result
    return None
