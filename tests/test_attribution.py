import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tangrag.core import Assistant
from tangrag.text import norm
from tangrag.attribution import verify_claim


def poem(index, author, title, paragraphs):
    return dict(id=f'T{index:012x}', author=author, title=title, paragraphs=paragraphs, url='https://example.org',
                source_file='placeholder.json', source_line=index, record_index=index-1)


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            poem(1, '柳宗元', '江雪', ['千山鳥飛絕，萬逕人蹤滅。', '孤舟蓑笠翁，獨釣寒江雪。']),
            poem(2, '王維', '山居秋暝', ['空山新雨後，天氣晚來秋。', '明月松間照，清泉石上流。']),
            poem(3, '杜甫', '春望', ['國破山河在，城春草木深。', '感時花濺淚，恨別鳥驚心。']),
            poem(4, '林滋', '春望', ['春光此日遲，屋後落花時。']),
            poem(5, '王維', '空山', ['山中獨坐久，明月松間照。']),
        ]
        lookup = {work['id']: work for work in self.docs}
        normalized = {work['id']: (norm(work['title']), norm(work['author']),
                                    [norm(line) for part in work['paragraphs'] for line in part.split('，')])
                      for work in self.docs}
        self.search = Mock(side_effect=AssertionError('should not look for a similar poem'))
        self.agent = Assistant(SimpleNamespace(docs=self.docs, by_id=lookup, normalized=normalized, search=self.search))

    def test_two_lines_must_share_one_poem(self):
        reply = self.agent.ask('帮我看看“孤舟蓑笠翁”和“清泉石上流”出自同一首诗吗？')
        self.assertEqual(reply['status'], 'refused')
        self.assertFalse(reply['references'])
        self.assertIsNone(reply['selected_id'])
        self.assertEqual([item['title'] for item in reply['corrections']], ['江雪', '山居秋暝'])
        self.assertIn('同一首', reply['answer'])
        self.assertNotIn('[T', reply['answer'])

    def test_title_disambiguated_by_quoted_line(self):
        reply = self.agent.ask('想核对一下，“國破山河在”在《春望》里吗？')
        self.assertEqual(reply['selected_id'], self.docs[2]['id'])
        self.assertEqual(reply['position']['index'], 1)
        self.assertIn('國破山河在，城春草木深。', reply['answer'])

    def test_competing_attributions_and_quoted_title(self):
        for question in ('“孤舟蓑笠翁”出自王维的哪首诗？', '杜甫写过「孤舟蓑笠翁」这句吗？',
                         '《春望》里有“清泉石上流”吗？', '“千山鸟飞绝”是李白写的吗？',
                         '我记成了王维《江雪》里的“千山鸟飞绝”，对吗？',
                         '查一下“清泉石上流”是不是出自《还未入库的诗》'):
            with self.subTest(question=question):
                reply = self.agent.ask(question)
                self.assertEqual(reply['status'], 'refused')
                self.assertEqual(reply['references'], [])
                self.assertTrue(reply['corrections'])

    def test_unknown_line_does_not_return_near_match(self):
        result = self.agent.ask('柳宗元《江雪》中有“独钓寒山雪”吗？')
        self.assertEqual(result['status'], 'refused')
        self.assertFalse(result['corrections'])
        self.assertEqual(self.agent.ask('“这是一句虚构”是谁写的？')['status'], 'clarify')

    def test_right_author_and_same_work_nonconsecutive(self):
        for question in ('请问柳宗元的哪首诗里写了“千山鸟飞绝”？',
                         '哪一首里有「千山鳥飛絕」和「孤舟蓑笠翁」？',
                         '“孤舟蓑笠翁”这句是柳宗元写的吗？'):
            with self.subTest(question=question):
                reply = self.agent.ask(question)
                self.assertEqual(reply['selected_id'], self.docs[0]['id'])
                self.assertIn('柳宗元', reply['answer'])
                self.assertIn('[' + self.docs[0]['id'] + ']', reply['answer'])
        self.assertEqual(self.agent.ask('“千山鸟飞绝”和“孤舟蓑笠翁”都在哪里？')
                         ['references'][0]['evidence_indices'], [1, 2])

    def test_shared_quote_offers_choices_and_respects_selection(self):
        question = '“明月松间照”出自哪首诗？'
        candidate = self.agent.ask(question)
        self.assertEqual(candidate['status'], 'clarify')
        self.assertEqual(len(candidate['options']), 2)
        result = self.agent.ask(question, selected_id=self.docs[4]['id'])
        self.assertEqual(result['selected_id'], self.docs[4]['id'])
        self.assertEqual(result['position']['index'], 2)

    def test_nonverification_queries_are_left_for_the_other_routes(self):
        for text in ('解释“千山鸟飞绝”的意思', '“孤舟蓑笠翁”的下一句呢？', '找原文同时写有“新雨”和“松间”的诗',
                     '比较“孤舟蓑笠翁”和“清泉石上流”各自的意象', '“千山鸟飞绝”和“清泉石上流”分别出自哪里？'):
            self.assertIsNone(verify_claim(text, self.agent.retriever, None, self.agent.reference))

    def test_similar_names_and_alternative_authors(self):
        self.agent.retriever.docs.append(poem(6, '李清', '别诗', ['秋声空入夜，山远不知归。']))
        other = self.docs[-1]
        self.agent.retriever.by_id[other['id']] = other
        self.agent.retriever.normalized[other['id']] = ('别诗', '李清', ['秋声空入夜', '山远不知归'])
        result = self.agent.ask('“千山鸟飞绝”是李清照写的吗？')
        self.assertEqual(result['status'], 'refused')
        self.assertIn('李清照', result['answer'])
        self.assertEqual(self.agent.ask('“千山鸟飞绝”是王维还是柳宗元写的？')['status'], 'clarify')
        self.assertEqual(self.agent.ask('“千山鸟飞绝”是哪个诗人写的？')['selected_id'], self.docs[0]['id'])

    def test_single_quoted_verse_and_missing_verse(self):
        self.assertEqual(self.agent.ask('“千山鳥飛絕，萬逕人蹤滅。”出自哪里？')['status'], 'answered')
        self.assertEqual(self.agent.ask('“千山鸟飞绝，万径人踪灭。”出自哪里？')['status'], 'refused')
        self.assertEqual(self.agent.ask('“孤舟蓑笠翁”在《山居秋暝》里吗？')['corrections'][0]['id'],
                         self.docs[0]['id'])

    def test_title_prepositions_are_not_people(self):
        for query in ['“千山鸟飞绝”这几个字是《江雪》里完整的一句吗？',
                      '请问「独钓寒江雪」是《江雪》中的原句吗？',
                      '我记得「独钓寒江雪」是柳宗元的《江雪》里的，是这样吗？',
                      '诗里“独钓寒江雪”始终记得，是不是《江雪》的诗句？']:
            with self.subTest(query=query):
                reply = self.agent.ask(query)
                self.assertEqual(reply['selected_id'], self.docs[0]['id'])

    def test_quoted_unknown_line_does_not_get_assigned_to_a_different_author(self):
        reply = self.agent.ask('苏轼的《江雪》里有“孤舟蓑笠翁”吗？')
        self.assertNotEqual(reply['status'], 'answered')
        self.assertFalse(reply['references'])
