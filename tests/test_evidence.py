import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tangrag.core import Assistant, norm
from tangrag.evidence import checked_citations, required_terms, select_passage
from tangrag.evaluation import ask_long
from tangrag.evaluation import comparison_targets


def sample_work(wid, name, author, lines):
    return dict(id=wid, title=name, author=author, paragraphs=lines, text='\n'.join(lines),
                source_file='fixture.json', record_index=0, source_line=1,
                url='https://example.org/fixture.json#L1', rerank_score=2.5)


def completion(choice):
    return {'usage': {'completion_tokens': 12},
            'choices': [{'message': {'content': json.dumps(choice)}}]}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.works = [
            sample_work('T000000000001', '江雪', '柳宗元', ['千山鳥飛絕，萬逕人蹤滅。', '孤舟蓑笠翁，獨釣寒江雪。']),
            sample_work('T000000000002', '山居秋暝', '王維', ['空山新雨後，天氣晚來秋。', '明月松間照，清泉石上流。']),
            sample_work('T000000000003', '夜宿山寺', '李白', ['危樓高百尺，手可摘星辰。']),
        ]
        normalized = {doc['id']: (norm(doc['title']), norm(doc['author']),
                                   [norm(line) for line in doc['paragraphs']]) for doc in self.works}
        self.agent = Assistant(SimpleNamespace(docs=self.works, normalized=normalized))

    def test_words_must_be_in_the_same_work(self):
        miss = self.agent.ask('请找原文同时有“孤舟”和“清泉”的诗。')
        self.assertEqual((miss['status'], miss['references']), ('refused', []))
        hit = self.agent.ask('哪首诗同时写到「新雨」和「清泉」？')
        self.assertEqual(hit['selected_id'], self.works[1]['id'])
        self.assertEqual(hit['references'][0]['evidence_indices'], [1, 2])
        self.assertNotIn('清泉', hit['references'][0]['paragraphs'][0])
        self.assertIn('明月松間照', hit['answer'])

    def test_literal_scope_and_wording(self):
        for query in ('李白的诗里同时有“松间”和“清泉”吗？', '《江雪》里同时有“松间”和“清泉”吗？'):
            self.assertEqual(self.agent.ask(query)['status'], 'refused')
        for query in ('包含“飞鸟”或“清泉”', '“清泉”和“孤舟”分别出自哪里？',
                      '比较“明月”和“秋水”的意象', '不要找含“日”或“夜”的诗'):
            self.assertFalse(required_terms(query))
        for query in ('除了「新雨」，我记得诗里还有「清泉」。有哪首诗的原文对得上吗？',
                      '“新雨”和“清泉”同在一首诗里。', '诗里得有“新雨”，还得有“清泉”。'):
            self.assertEqual(required_terms(query), ['新雨', '清泉'])

    def test_select_passage_checks_candidate_and_actual_line_count(self):
        for choice in ({'poem': 1, 'line': 3}, {'poem': -1, 'line': 1}, {'poem': 1, 'line': 0},
                       {'poem': 6, 'line': 2}, {'poem': True, 'line': 2}, {'poem': 1, 'line': 2, 'text': '编造'},
                       {'poem': 0, 'line': 0}, [], None):
            selected, _, _ = select_passage('找诗', self.works, Mock(return_value=completion(choice)))
            self.assertIsNone(selected)
        self.works[0]['rerank_score'] = -1.5
        selected, _, reason = select_passage('找诗', self.works,
                                             Mock(return_value=completion({'poem': 1, 'line': 2})))
        self.assertIsNone(selected)
        self.assertEqual(reason, 'weak_match')

    @patch('tangrag.core.chat_completion')
    def test_render_original_text_and_abstain_on_failure(self, chat):
        chat.return_value = completion({'poem': 2, 'line': 2})
        result = self.agent._scene_lookup('月亮照在松树间的诗', self.works)
        self.assertEqual(result['answer'], '《山居秋暝》——王維 [T000000000002]\n明月松間照，清泉石上流。')
        self.assertEqual(result['references'][0]['evidence_indices'], [2])
        chat.return_value = completion({'poem': 0, 'line': 0})
        self.assertEqual(self.agent._scene_lookup('太模糊了', self.works)['status'], 'uncertain')
        chat.side_effect = TimeoutError()
        result = self.agent._scene_lookup('超时', self.works)
        self.assertEqual(result['status'], 'uncertain')
        self.assertEqual(result['references'], [])
        self.assertEqual(len(result['candidates']), len(self.works))

    def test_check_quote_against_one_cited_poem_at_a_time(self):
        ids = '[T000000000001][T000000000002]'
        self.assertEqual(checked_citations('“明月松間照”' + ids, self.works),
                         {doc['id'] for doc in self.works[:2]})
        for bad in ['“寒江雪。空山新雨”', '"明月松间照"', '“完全不存在的句子”',
                    '“明月松間照', '‘藏在单引号里的假句’', '[T000000000099]', 'https://example.org']:
            self.assertEqual(checked_citations(bad + ids, self.works), set())

    @patch.dict('os.environ', TANGRAG_TOKENIZER='unused')
    @patch('tangrag.evaluation.write_json')
    @patch('tangrag.evaluation.chat_completion')
    @patch('tokenizers.Tokenizer.from_file')
    @patch('tangrag.evaluation.Assistant')
    @patch('tangrag.evaluation.Retriever')
    def test_long_answer_checks_passages_and_preserves_fallback(self, retriever, assistant,
                                                               tokenizer, chat, save):
        retriever.return_value.docs = self.works
        retriever.return_value.by_id = {doc['id']: doc for doc in self.works}
        retriever.return_value.search.return_value = self.works[:2]
        assistant.return_value.ask.return_value = dict(status='answered', answer='原文', references=[])
        assistant.return_value.reference.side_effect = Assistant.reference
        tokenizer.return_value.encode.return_value.ids = [1]
        chat.return_value = {'choices': [{'message': {'content': '“孤舟蓑笠翁” [T000000000001]'}}],
                             'usage': {'prompt_tokens': 35000}}
        verified = ask_long('请引用江雪中的原句')
        self.assertTrue(verified['generation_validation_passed'])
        self.assertEqual(verified['references'][0]['id'], self.works[0]['id'])
        chat.return_value['choices'][0]['message']['content'] = '“孤舟蓑笠翁” [T000000000002]'
        fallback = ask_long('请引用江雪中的原句')
        self.assertFalse(fallback['generation_validation_passed'])
        self.assertEqual(fallback['answer'], '原文')
        self.assertEqual(save.call_count, 2)
        ask_long('请引用江雪中的原句', save=False)
        self.assertEqual(save.call_count, 2)

    def test_comparison_handles_nested_titles_and_ambiguous_works(self):
        works = self.works + [
            sample_work('T000000000004', '山居', '别的作者', ['晚山孤月。']),
            sample_work('T000000000005', '江雪', '同名作者', ['湖外风雪。']),
        ]
        self.assertEqual(comparison_targets('对比王维山居秋暝和柳宗元江雪的意象', works),
                         [works[1], works[0]])
        self.assertEqual(comparison_targets('比较《江雪》和《山居秋暝》', works), [])
        self.assertEqual(comparison_targets('比较《江雪》和《不存在的诗》', self.works), [])
        self.assertEqual(comparison_targets('比较王维《江雪》和柳宗元《山居秋暝》', self.works), [])
        self.assertEqual(comparison_targets('比较柳宗元的《江雪》和王维的《山居秋暝》', works), works[:2])

    @patch.dict('os.environ', TANGRAG_TOKENIZER='unused')
    @patch('tangrag.evaluation.write_json')
    @patch('tangrag.evaluation.chat_completion')
    @patch('tokenizers.Tokenizer.from_file')
    @patch('tangrag.evaluation.Retriever')
    def test_long_comparison_requires_both_passages(self, retriever, tokenizer, chat, save):
        source = retriever.return_value
        source.docs = self.works
        source.normalized = self.agent.retriever.normalized
        source.by_id = {doc['id']: doc for doc in self.works}
        source.search.return_value = self.works[1:]
        tokenizer.return_value.encode.return_value.ids = [1]
        question = '比较柳宗元江雪和王维山居秋暝的意象'
        selected = completion({'passage_1': 2, 'passage_2': 2})
        chat.side_effect = [selected, {'choices': [{'message': {'content': '寒江与清泉各有动静。'}}]}]
        output = ask_long(question)
        self.assertTrue(output['generation_validation_passed'])
        self.assertIn('寒江与清泉各有动静', output['answer'])
        self.assertNotIn('空山新雨後', chat.call_args.args[0][-1]['content'])
        self.assertEqual([ref['evidence_indices'] for ref in output['references']], [[2], [2]])
        for work in self.works[:2]:
            self.assertIn(work['paragraphs'][1], output['answer'])
        for responses in ([completion({'passage_1': 2})],
                          [completion({'passage_1': 1, 'passage_2': 99})],
                          [selected, {'choices': [{'message': {'content': '‘并非原文的一句话’。'}}]}],
                          [selected, TimeoutError()]):
            chat.side_effect = responses
            output = ask_long(question)
            self.assertFalse(output['generation_validation_passed'])
            self.assertNotIn('并非原文', output['answer'])
            self.assertEqual(len(output['references']), 2)
            for work in self.works[:2]:
                self.assertIn(work['paragraphs'][1], output['answer'])
        self.assertEqual(ask_long('比较《江雪》和《还没有收录的诗》')['status'], 'clarify')
