import json
from unittest.mock import Mock
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tangrag import core, evaluation
from tangrag import web


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.source = core.CODE

    def test_partial_source_cannot_be_indexed(self):
        with patch.object(core, 'ROOT', self.out):
            with self.assertRaisesRegex(ValueError, '缺少'):
                core.ingest()
        self.assertFalse((self.out / 'data/documents.jsonl').exists())

    def test_explicit_offline_service_does_not_call_external_model(self):
        with patch.dict(os.environ, TANGRAG_OFFLINE='1'), patch('urllib.request.urlopen') as request:
            self.assertEqual(web.model_health()['status'], 'offline')
            self.assertFalse(web.health()['long_context_available'])
            with self.assertRaises(OSError):
                core.chat_completion([{'role': 'user', 'content': '问诗'}])
            request.assert_not_called()

    def test_offline_service_can_start_without_a_tokenizer(self):
        from scripts.project import serve
        with patch.dict(os.environ, TANGRAG_OFFLINE='1', TANGRAG_TOKENIZER=str(self.out)), \
                patch('uvicorn.run') as launch:
            serve(17860)
            launch.assert_called_once_with(web.app, host='127.0.0.1', port=17860)

    def test_long_request_rejected_with_explanation_in_explicit_offline_mode(self):
        from fastapi import HTTPException
        with patch.dict(os.environ, TANGRAG_OFFLINE='1'), patch('tangrag.web.ask_long'), \
                self.assertRaises(HTTPException) as caught:
            web.chat(web.Question(question='比较《江雪》和《山居秋暝》', long_context=True))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertIn('离线', caught.exception.detail)

    def test_report_handles_missing_generator_usage(self):
        data = json.loads((self.source / 'evaluation/iteration2-results.json').read_text(encoding='utf8'))
        data['dataset']['indexed_documents'] = 5555
        for item in data['metrics'].values():
            item['generation_enabled'] = False
        for row in data['rows']:
            row['response']['usage'] = None
        sample = dict(usage={}, question='两首诗的月色有什么不同？',
                      mode='verified-extraction-fallback', generation_validation_passed=False)
        core.write_json(self.out / 'evaluation/last_long_answer.json', sample)
        with patch.object(evaluation, 'ROOT', self.out):
            evaluation.render_report(data)
        content = (self.out / 'reports/current.md').read_text(encoding='utf8')
        self.assertIn('未返回用量', content)
        self.assertIn('未启用生成', content)
        self.assertIn('5,555', content)
        self.assertNotIn('已准备1000', content)

    def test_unreachable_generation_model_does_not_invent_a_comparison(self):
        from tangrag.evaluation import compare_passages
        works = core.load_docs()[:2]
        with patch('tangrag.evaluation.chat_completion', side_effect=TimeoutError()):
            _, output, refs, usage, reading, valid = compare_passages('比较两首诗', '', works)
        self.assertFalse(valid)
        self.assertEqual((usage, reading), ({}, {}))
        self.assertEqual([ref['id'] for ref in refs], [work['id'] for work in works])
        self.assertIn('暂时无法', output)

    def test_download_preserves_good_file_after_corrupt_response(self):
        import download
        target = self.out / 'model'
        target.write_bytes(b'known earlier data')
        with patch('download.requests.get') as method:
            method.return_value.__enter__.return_value.iter_content.return_value = [b'truncated']
            with self.assertRaises(ValueError):
                download.fetch(('https://example.org/weights', target, '0' * 64), attempts=1)
        self.assertEqual(target.read_bytes(), b'known earlier data')

    def test_assets_checked_even_if_cached_size_is_large_enough(self):
        import download
        with patch.object(download, 'ROOT', self.out):
            tasks = download.jobs(True)
        self.assertEqual(len(tasks), 66)
        self.assertTrue(all(path.is_relative_to(self.out) for _, path, _ in tasks))
        self.assertTrue(any('Qwen3-4B' in url for url, _, _ in tasks))
        self.assertEqual(len({path for _, path, _ in tasks}), len(tasks))

    def test_tokenizer_default_can_be_overridden(self):
        with patch.dict(os.environ, TANGRAG_TOKENIZER=str(self.out)):
            self.assertEqual(evaluation.tokenizer_file(), self.out / 'tokenizer.json')

    def test_candidate_review_pins_the_requested_works_and_keeps_token_budgets_separate(self):
        works = [doc for doc in core.load_docs() if len(doc['paragraphs']) >= 2][:2]
        def selection(numbers, length):
            selected = {f'passage_{idx}': value for idx, value in enumerate(numbers, 1)}
            return {'choices': [{'message': {'content': json.dumps(selected)}}], 'usage': {'prompt_tokens': length}}
        reader = {'choices': [{'message': {'content': '两首诗各有侧重。'}}], 'usage': {'prompt_tokens': 102}}
        decision = Mock(side_effect=[selection([1, 1], 35501), selection([2, 1], 330), reader])
        trace = {}
        with patch('tangrag.evaluation.chat_completion', decision):
            _, answer, refs, usage, reading_usage, valid = evaluation.compare_passages(
                '比较两首诗的景物', '不要带到复核里的旁文', works, review=True, trace=trace)
        self.assertTrue(valid)
        self.assertEqual(trace['initial'], [1, 1])
        self.assertEqual(trace['reviewed'], [2, 1])
        self.assertEqual(trace['review_usage']['prompt_tokens'], 330)
        self.assertEqual([usage['prompt_tokens'], reading_usage['prompt_tokens']], [35501, 102])
        self.assertNotIn('旁文', decision.call_args_list[1].args[0][1]['content'])
        self.assertIn(works[0]['paragraphs'][1], answer)
        self.assertEqual(refs[0]['evidence_indices'], [2])

    def test_invalid_recheck_returns_both_sources_without_generated_interpretation(self):
        works = [doc for doc in core.load_docs() if len(doc['paragraphs']) >= 2][:2]
        responses = [{'choices': [{'message': {'content': body}}], 'usage': {'prompt_tokens': tokens}}
                     for body, tokens in [('{"passage_1":1,"passage_2":1}', 35000),
                                          ('{"passage_1":0,"passage_2":9}', 311)]]
        with patch('tangrag.evaluation.chat_completion', side_effect=responses):
            _, answer, references, _, _, valid = evaluation.compare_passages(
                '比较两首诗', '原文', works, review=True)
        self.assertFalse(valid)
        self.assertEqual(len(references), 2)
        self.assertNotIn('一种读法', answer)

    def test_context_placement_is_controlled_and_does_not_duplicate_titles(self):
        docs = core.load_docs()[:9]
        for policy, expected in [('early', 0), ('middle', 3), ('late', 7), ('short', 0)]:
            result, offset = evaluation.place_targets(docs[:2], docs[2:], policy)
            self.assertEqual(offset, expected)
            self.assertEqual(result[offset:offset+2], docs[:2])
            self.assertEqual(len({doc['id'] for doc in result}), 2 if policy == 'short' else 9)
        with self.assertRaises(ValueError):
            evaluation.place_targets(docs[:2], docs[2:], 'test')

    def test_clean_quote_words_and_refuse_invented_words(self):
        excerpts = ['風急天高猨嘯哀，渚清沙白鳥飛迴。', '望鳥唯貪疾，聞猿亦罷愁。']
        self.assertTrue(evaluation.safe_reading('“風急”衬出第一首的哀愁。', excerpts))
        self.assertTrue(evaluation.safe_reading('“风急”衬出第一首的哀愁。', excerpts))
        for unsafe in ['“风雨”是第二首原句。', '第一首写“无边落木”。', '不确定“秋', '[T000000000002]', 'https://example.org']:
            self.assertFalse(evaluation.safe_reading(unsafe, excerpts))

    def test_verified_selection_survives_rejected_interpretation(self):
        works = [doc for doc in core.load_docs() if len(doc['paragraphs']) >= 2][:2]
        choice = {'choices': [{'message': {'content': '{"passage_1":1,"passage_2":2}'}}],
                  'usage': {'prompt_tokens': 35000}}
        bad = {'choices': [{'message': {'content': '一联中有“没有这句话”。'}}]}
        with patch('tangrag.evaluation.chat_completion', side_effect=[choice, choice, bad]):
            trace = {}
            _, answer, refs, _, _, valid = evaluation.compare_passages(
                '比较两首诗', '测试', works, review=True, trace=trace)
        self.assertFalse(valid)
        self.assertNotIn('没有这句话', answer)
        self.assertEqual([ref['evidence_indices'] for ref in refs], [[1], [2]])
        self.assertIn('未通过', answer)
        self.assertTrue(trace['has_passages'])
        self.assertFalse(trace['reading_valid'])

    def test_one_retry_when_the_reading_changed_an_original_character(self):
        works = [doc for doc in core.load_docs() if len(doc['paragraphs']) >= 2][:2]
        choice = {'choices': [{'message': {'content': '{"passage_1":1,"passage_2":2}'}}],
                  'usage': {'prompt_tokens': 35000}}
        wrong = {'choices': [{'message': {'content': '前者写“未见原句”。'}}], 'usage': {'prompt_tokens': 121}}
        clean = {'choices': [{'message': {'content': '两首诗的视角各有侧重。'}}], 'usage': {'prompt_tokens': 136}}
        trace = {}
        with patch('tangrag.evaluation.chat_completion', side_effect=[choice, choice, wrong, clean]) as backend:
            _, answer, _, original, reading, valid = evaluation.compare_passages(
                '比较两首诗', '候选', works, review=True, retry_reading=True, trace=trace)
        self.assertTrue(valid)
        self.assertNotIn('未见原句', answer)
        self.assertEqual((original['prompt_tokens'], reading['prompt_tokens']), (35000, 121))
        self.assertEqual(trace['retry_usage']['prompt_tokens'], 136)
        self.assertFalse(trace['initial_reading_valid'])
        self.assertEqual(backend.call_count, 4)

    def test_repeated_failure_keeps_the_two_selected_passages(self):
        works = [doc for doc in core.load_docs() if len(doc['paragraphs']) >= 2][:2]
        choice = {'choices': [{'message': {'content': '{"passage_1":1,"passage_2":2}'}}]}
        invalid = {'choices': [{'message': {'content': '“不符原文”'}}]}
        with patch('tangrag.evaluation.chat_completion', side_effect=[choice, choice, invalid, invalid]) as backend:
            _, answer, refs, _, _, valid = evaluation.compare_passages(
                '比较两首诗', '候选', works, review=True, retry_reading=True)
        self.assertFalse(valid)
        self.assertNotIn('不符原文', answer)
        self.assertEqual([ref['evidence_indices'] for ref in refs], [[1], [2]])
        self.assertEqual(backend.call_count, 4)

    @patch('tangrag.web.urllib.request.urlopen')
    def test_generator_readiness_is_separate_from_the_corpus(self, request):
        with patch.dict(os.environ, TANGRAG_MODEL='test-instruct'):
            request.side_effect = TimeoutError('private server address')
            self.assertEqual(web.model_health()['status'], 'unavailable')
            self.assertNotIn('private', str(web.model_health()))
            request.side_effect = None
            request.return_value.__enter__.return_value.read.return_value = b'{"data":[{"id":"other"}]}'
            self.assertEqual(web.model_health()['status'], 'not-listed')
            request.return_value.__enter__.return_value.read.return_value = b'{"data":[{"id":"test-instruct"}]}'
            self.assertTrue(web.model_health()['listed'])

    def test_missing_index_is_reported_as_unavailable(self):
        with patch.object(web, 'ROOT', self.out):
            self.assertEqual(web.health()['status'], 'index not ready')
            self.assertEqual(web.home(), (core.CODE / 'static/index.html').read_text(encoding='utf8'))
        with patch.object(web, '_agent', None), patch.object(web, 'Assistant', side_effect=FileNotFoundError()):
            with self.assertRaises(web.HTTPException) as error:
                web.chat(web.Question(question='江雪'))
            self.assertEqual(error.exception.status_code, 503)

    def test_empty_or_forged_sessions_do_not_reuse_an_existing_work(self):
        mock = Mock()
        mock.ask.return_value = dict(answer='请提供诗句。', status='clarify', references=[],
                                     generation_error='OSError: private host')
        with patch.object(web, '_agent', mock), patch.object(web, '_sessions', {}):
            response = web.chat(web.Question(question='下一句？', session_id='not-a-real-session'))
            self.assertNotEqual(response['session_id'], 'not-a-real-session')
            self.assertNotIn('private', str(response))
            self.assertEqual(mock.ask.call_args.kwargs['position'], {})

    def test_interpretation_is_different_from_the_word_interesting(self):
        self.assertTrue(core.is_scene_request('想找一首把花写得很有意思的诗'))
        self.assertTrue(core.is_scene_request('我读的时候觉得挺有意思，找一下这首诗'))
        self.assertFalse(core.is_scene_request('这首诗是什么意思'))
        self.assertFalse(core.is_scene_request('这首诗很有意思，请解释最后一句'))

    def test_missing_generator_is_detectable_and_does_not_change_raw_answers(self):
        works = core.load_docs()[:2]
        with patch('tangrag.core.chat_completion', side_effect=TimeoutError('private endpoint')):
            answer = core.Assistant(Mock())._scene_lookup(
                '江上的小船，树上的飞鸟', [dict(work, rerank_score=3.) for work in works])
            self.assertEqual(answer['status'], 'uncertain')
            self.assertNotIn('private', str(answer))
            self.assertEqual([item['id'] for item in answer['candidates']], [item['id'] for item in works])

    def test_only_unique_explicit_text_can_override_a_local_selection(self):
        docs = [{'paragraphs': ['晓来湖水静。', '落花满空山。']},
                {'paragraphs': ['众鸟纷飞去。', '风中有落花。']}]
        self.assertEqual(evaluation.explicit_evidence('请各引一联写落花的诗句', docs), ('落花', [2, 2]))
        self.assertEqual(evaluation.explicit_evidence('各引一联写花的诗句', docs), ('花', [2, 2]))
        self.assertIsNone(evaluation.explicit_evidence('比较景色，写成一段', docs))
        self.assertIsNone(evaluation.explicit_evidence('请各引一联写花和鸟的诗句', docs))
        docs[1]['paragraphs'].append('花在枝头。')
        self.assertIsNone(evaluation.explicit_evidence('各引写花的一联', docs))

    def test_no_marking_for_negation_or_an_unstated_theme(self):
        docs = [{'paragraphs': ['明月松间照。']}, {'paragraphs': ['月是故乡明。']}]
        for question in ['不要引用写月的诗句', '我想找不写月的一联', '一首都不写月吗', '请引写星的一联']:
            self.assertIsNone(evaluation.explicit_evidence(question, docs))
        self.assertEqual(evaluation.explicit_evidence('请各引写月的一联', docs), ('月', [1, 1]))

    def test_unavailable_evidence_cannot_force_a_model_to_answer(self):
        works = core.load_docs()[:2]
        with patch('tangrag.evaluation.chat_completion', side_effect=TimeoutError()):
            _, answer, refs, _, _, valid = evaluation.compare_passages(
                '请引用写月的一联', '', works, review=True, check_terms=True)
        self.assertFalse(valid)
        self.assertIn('暂时无法', answer)
        self.assertFalse(any('evidence_indices' in ref for ref in refs))

    def test_explicit_match_is_recorded_separately_from_review(self):
        first, second = core.load_docs()[:2]
        first['paragraphs'] = ['山高路远。', '桥外一声钟。']
        second['paragraphs'] = ['石桥夜听泉。', '秋雨过江边。']
        choice = {'choices': [{'message': {'content': '{"passage_1":1,"passage_2":2}'}}]}
        reading = {'choices': [{'message': {'content': '两首诗都写了桥，听到的声音不同。'}}]}
        trace = {}
        with patch('tangrag.evaluation.chat_completion', side_effect=[choice, choice, reading]):
            _, answer, refs, _, _, valid = evaluation.compare_passages(
                '请各引写桥的一联', '有两首诗', [first, second], review=True, check_terms=True, trace=trace)
        self.assertTrue(valid)
        self.assertEqual(trace['initial'], [1, 2])
        self.assertEqual(trace['reviewed'], [1, 2])
        self.assertEqual(trace['literal'], {'phrase': '桥', 'positions': [2, 1], 'corrected': True})
        self.assertEqual([doc['evidence_indices'] for doc in refs], [[2], [1]])
        self.assertIn('桥外一声钟', answer)

    def test_both_selection_passes_abstain_without_fabricated_sources(self):
        works = core.load_docs()[:2]
        blank = {'choices': [{'message': {'content': '{"passage_1":0,"passage_2":0}'}}]}
        with patch('tangrag.evaluation.chat_completion', side_effect=[blank, blank]) as model:
            _, text, refs, _, _, ok = evaluation.compare_passages(
                '请引用写月的一联', '诗句', works, review=True, check_terms=True)
        self.assertEqual(model.call_count, 2)
        self.assertFalse(ok)
        self.assertFalse(any('evidence_indices' in ref for ref in refs))
        self.assertIn('未能核对', text)
