import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tangrag import web
from tangrag.core import Assistant, norm


def work(number, title, author, paragraphs):
    return dict(id=f'T{number:012x}', title=title, author=author, paragraphs=paragraphs,
                text='\n'.join(paragraphs), source_file='test.json', record_index=0, source_line=1,
                url='https://example.com/test.json#L1')


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.mountain = work(1, '山居秋暝', '王維', [
            '空山新雨後，天氣晚來秋。', '明月松間照，清泉石上流。', '竹喧歸浣女，蓮動下漁舟。'])
        self.snow = work(2, '江雪', '柳宗元', ['千山鳥飛絕，萬逕人蹤滅。', '孤舟蓑笠翁，獨釣寒江雪。'])
        self.twice = work(3, '复沓', '测试', ['春风拂槛来，人间四月天。', '春风拂槛来，山中人未归。'])
        self.duplicate = work(4, '复沓', '另一人', ['江畔来人少，渔舟独自归。'])
        docs = [self.mountain, self.snow, self.twice, self.duplicate]
        indexes = {doc['id']: (norm(doc['title']), norm(doc['author']),
                               [norm(line) for para in doc['paragraphs'] for line in para.split('，')])
                   for doc in docs}
        self.search = Mock(return_value=docs)
        self.agent = Assistant(SimpleNamespace(docs=docs, by_id={doc['id']: doc for doc in docs},
                                               normalized=indexes, search=self.search))
        self.enterContext(patch.object(web, '_agent', self.agent))
        self.enterContext(patch.object(web, '_sessions', {}))
        self.sessions = {}

    def ask(self, text, lane='a', choice=None):
        reply = web.chat(web.Question(question=text, session_id=self.sessions.get(lane), selected_id=choice))
        if lane in self.sessions:
            self.assertEqual(reply['session_id'], self.sessions[lane])
        self.sessions[lane] = reply['session_id']
        return reply

    def check(self, reply, expected, index):
        self.assertEqual(reply['status'], 'answered')
        self.assertEqual(reply['answer'].splitlines()[0], expected)
        self.assertEqual(reply['selected_id'], reply['references'][0]['id'])
        position = reply['position']
        self.assertEqual(position['index'], index)
        self.assertEqual(position['work_id'], reply['selected_id'])
        self.assertEqual(reply['reading_lines'][index - 1], expected)
        self.assertEqual(len(reply['reading_lines']), position['total'])
        paragraph = reply['references'][0]['paragraphs'][position['paragraph'] - 1]
        self.assertEqual(paragraph[position['start']:position['end']], expected)

    def test_repeated_next_and_author_detour(self):
        first = self.ask('王维《山居秋暝》里，“明月松间照”的下一句是什么？')
        second = self.ask('再下一句呢？')
        self.assertNotEqual(first['answer'], second['answer'])
        self.check(first, '清泉石上流。', 4)
        self.check(second, '竹喧歸浣女，', 5)
        author = self.ask('这首是谁写的？')
        self.assertIn('王維', author['answer'])
        self.assertEqual(author['position']['index'], 5)
        self.check(self.ask('再来一句'), '蓮動下漁舟。', 6)
        self.search.assert_not_called()

    def test_boundaries_are_stable(self):
        self.check(self.ask('柳宗元《江雪》的首句'), '千山鳥飛絕，', 1)
        self.assertIn('没有上一句', self.ask('往前读一句')['answer'])
        self.check(self.ask('接着读'), '萬逕人蹤滅。', 2)
        self.check(self.ask('最后一句'), '獨釣寒江雪。', 4)
        self.assertIn('没有下一句', self.ask('下一句呢')['answer'])
        self.check(self.ask('返回前一句'), '孤舟蓑笠翁，', 3)

    def test_session_isolation_and_work_switch(self):
        self.ask('柳宗元《江雪》的末句')
        self.ask('王维《山居秋暝》的首句', 'b')
        self.check(self.ask('往前一句'), '孤舟蓑笠翁，', 3)
        self.check(self.ask('下一句', 'b'), '天氣晚來秋。', 2)
        self.check(self.ask('改读王维《山居秋暝》的第一句'), '空山新雨後，', 1)
        self.check(self.ask('“孤舟蓑笠翁”的下一句呢？'), '獨釣寒江雪。', 4)
        self.assertNotEqual(*self.sessions.values())

    def test_unknown_or_repeated_anchor_clarifies(self):
        self.assertEqual(self.ask('下一句呢')['status'], 'clarify')
        self.ask('王维《山居秋暝》是谁写的？')
        self.assertEqual(self.ask('上一句？')['status'], 'clarify')
        self.ask('王维《山居秋暝》的首句')
        self.assertEqual(self.ask('“根本不存在”的下一句呢？')['status'], 'clarify')
        self.assertEqual(self.ask('测试《复沓》里“春风拂槛来”的下一句')['status'], 'clarify')
        self.check(self.ask('测试《复沓》第三句'), '春风拂槛来，', 3)
        self.check(self.ask('继续'), '山中人未归。', 4)

    def test_choice_and_ambiguous_direction(self):
        options = self.ask('《复沓》的首句')
        self.assertEqual(options['status'], 'clarify')
        self.check(self.ask('《复沓》的首句', choice=self.duplicate['id']), '江畔来人少，', 1)
        self.assertEqual(self.ask('上一句和下一句呢')['status'], 'clarify')
        self.assertEqual(self.ask('换一首诗接着读')['status'], 'clarify')

    def test_no_old_line_after_refusal_or_new_work(self):
        self.ask('柳宗元《江雪》第三句')
        self.assertEqual(self.ask('明天天气怎么样')['status'], 'refused')
        self.assertEqual(self.ask('接着读')['status'], 'clarify')
        self.ask('柳宗元《江雪》的首句')
        self.ask('王维《山居秋暝》的作者是谁')
        self.assertEqual(self.ask('下一句呢')['status'], 'clarify')
        self.assertEqual(self.ask('《不存在的诗》的首句')['status'], 'clarify')

    def test_quoted_source_sets_position_without_repeating_the_question(self):
        source = self.ask('“明月松间照”出自哪首诗？')
        self.assertEqual(source['position']['index'], 3)
        self.check(self.ask('下一句？'), '清泉石上流。', 4)
        self.check(self.ask('从头读'), '空山新雨後，', 1)
        self.assertEqual(self.ask('第九十九句')['status'], 'clarify')

    def test_direction_is_recognized_in_sentences(self):
        self.check(self.ask('柳宗元《江雪》里，“千山鸟飞绝”后面紧接着哪一句？'), '萬逕人蹤滅。', 2)
        for onward, back in [('顺着往下再来一句吧', '再往前找一句给我看看'),
                             ('接下来那一句呢', '前面那一句是啥'),
                             ('接着这句往下背一句', '再向前数一句'),
                             ('接下去的一句呢', '这句前头还有一句吗')]:
            with self.subTest(onward=onward, back=back):
                self.check(self.ask(onward), '孤舟蓑笠翁，', 3)
                self.check(self.ask(back), '萬逕人蹤滅。', 2)

    def test_do_not_substitute_the_old_poem_or_quoted_line(self):
        self.ask('王维《山居秋暝》的第一句')
        self.assertEqual(self.ask('“明月松间照胡编”的下一句呢？')['status'], 'clarify')
        self.assertEqual(self.ask('错写的引文“天氣晚來秋”在《江雪》里的下一句？')['status'], 'clarify')
        self.ask('柳宗元《江雪》第二句')
        self.assertEqual(self.ask('下一句的意思是什么？')['status'], 'clarify')

    def test_source_followup_can_request_first_or_last(self):
        self.ask('柳宗元《江雪》的原文')
        self.check(self.ask('读一读开头那句'), '千山鳥飛絕，', 1)
        self.check(self.ask('那结尾的那一句呢？'), '獨釣寒江雪。', 4)
        self.check(self.ask('往回读一句'), '孤舟蓑笠翁，', 3)
        self.check(self.ask('再往后看一句'), '獨釣寒江雪。', 4)

    def test_numbered_anchor_overrides_an_earlier_position(self):
        self.ask('柳宗元《江雪》的首句')
        self.check(self.ask('从第三句往下接一句'), '獨釣寒江雪。', 4)
        self.check(self.ask('从第一句往下接一句'), '萬逕人蹤滅。', 2)
        self.check(self.ask('末句的上一句'), '孤舟蓑笠翁，', 3)

    def test_mismatched_author_and_missing_title_are_not_replaced(self):
        self.ask('柳宗元《江雪》的首句')
        self.assertEqual(self.ask('王维《江雪》的末句')['status'], 'clarify')
        self.assertEqual(self.ask('请给《我没有收录的诗》的原文')['status'], 'clarify')

    def test_multiple_titles_and_out_of_range_anchors_request_clarification(self):
        self.ask('王维《山居秋暝》的首句')
        self.assertEqual(self.ask('比较《江雪》和《山居秋暝》最后一句')['status'], 'clarify')
        self.assertEqual(self.ask('柳宗元《江雪》第九句的下一句')['status'], 'clarify')

    def test_different_quoted_poem_takes_precedence_over_the_previous_work(self):
        self.ask('王维《山居秋暝》的首句')
        reply = self.ask('“孤舟蓑笠翁”这句是谁写的')
        self.assertIn('柳宗元', reply['answer'])
        self.check(self.ask('再下一句'), '獨釣寒江雪。', 4)
        self.assertEqual(self.ask('根本没见过的“假诗句”是谁写的')['status'], 'clarify')
