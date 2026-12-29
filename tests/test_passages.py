import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from tangrag.passages import (PassageIndex, build_passages, clue_parts, combined_score, extend_pool,
                              locate_evidence, available, top_clue_scores, passage_window)
from tangrag.evidence import select_passage
from scripts.evaluate_passages import grade
from scripts.compare_retrieval import VALIDATION_FALLBACK


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {'id': 'first', 'paragraphs': ['寒水浮云。', '月明江上。']},
            {'id': 'second', 'paragraphs': ['寒水山中。', '钟声绕寺。']},
            {'id': 'last', 'paragraphs': ['明月楼头。']},
        ]
        self.embeddings = np.asarray([[1, 0], [0, 1], [1, 0], [-1, 0], [0, 1]], dtype='float32')
        self.tempdir = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.tempdir)
        (self.root / 'data').mkdir()
        self.payload = self.root / 'data/documents.jsonl'
        self.payload.write_text('\n'.join(json.dumps(doc, ensure_ascii=False)
                                          for doc in self.docs) + '\n', encoding='utf8')
        self.encoder = Mock()
        self.encoder.encode.return_value = self.embeddings

    def test_clues_exclude_query_suffix_and_bound_number(self):
        self.assertEqual(clue_parts('风吹过一片竹林，起身抬头见明月。这首诗叫什么？'),
                         ['风吹过一片竹林', '起身抬头见明月'])
        self.assertEqual(clue_parts('只记得一片竹林。'), ['只记得一片竹林。'])
        self.assertLessEqual(len(clue_parts('远方有一片松林，' * 200)), 6)

    def test_validation_failure_remains_in_denominator(self):
        case = dict(gold_ids=['first'], supporting_paragraphs=[1, 2])
        output = dict(answer='还需要确认。', generation_error=VALIDATION_FALLBACK,
                      mode='extractive', status='uncertain', references=[])
        observation = grade({'ids': ['first']}, output, case, {})
        self.assertFalse(observation['response']['answered_with_gold'])
        self.assertEqual(observation['response']['support_recall'], 0)
        with self.assertRaisesRegex(RuntimeError, 'Generation failed'):
            grade({'ids': ['first']}, dict(output, generation_error='TimeoutError'), case, {})

    def test_document_boundaries_and_weak_clue_penalty(self):
        maxima = top_clue_scores(np.eye(2) @ self.embeddings.T, np.array([0, 2, 4]))
        np.testing.assert_equal(maxima, [[1, 1, 0], [1, 0, 1]])
        expected = build_passages(self.root, self.docs, self.encoder)
        self.assertTrue(available(self.root))
        self.assertEqual(expected['passages'], 5)
        index = PassageIndex(self.root, self.docs)
        self.encoder.encode.return_value = np.eye(2, dtype='float32')
        match = index.match('风吹过一片竹林，起身抬头见明月', self.encoder, np.array([.7, .7]))
        self.assertEqual(int(np.argmax(match.coverage)), 0)
        self.assertEqual(match.support(0), [1, 2])

    def test_reject_corrupt_or_stale_passage_index(self):
        self.assertFalse(available(self.root))
        build_passages(self.root, self.docs, self.encoder)
        self.payload.write_bytes(self.payload.read_bytes() + b' ')
        with self.assertRaisesRegex(RuntimeError, '语料'):
            PassageIndex(self.root, self.docs)
        build_passages(self.root, self.docs, self.encoder)
        vectors = self.root / 'data/index/passages.npy'
        raw = vectors.read_bytes()
        vectors.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(RuntimeError, '校验'):
            PassageIndex(self.root, self.docs)

    def test_original_candidates_preserved_no_repeat(self):
        scores = np.array([0., 1., 2., 3., 4.])
        pool = extend_pool([2, 3], scores, -scores)
        self.assertEqual(pool[:2], [2, 3])
        self.assertEqual(len(pool), len(set(pool)))
        self.assertEqual(set(pool), set(range(5)))

    def test_coverage_breaks_cross_encoder_near_ties(self):
        self.assertGreater(combined_score(1.1, 2.5), combined_score(1.3, .5))
        self.assertGreater(combined_score(5.1, 0), combined_score(-1.3, 2.5))

    def test_window_covers_distant_clues_and_retains_original_ids(self):
        selected = passage_window(64, [45, 3, 35], 24)
        self.assertEqual(selected, sorted(set(selected)))
        self.assertTrue(set([3, 24, 35, 45]).issubset(selected))
        self.assertLessEqual(len(selected), 8)
        self.assertEqual(passage_window(4, [4, 3], 4), [1, 2, 3, 4])
        doc = dict(title='长诗', author='佚名', paragraphs=['第' + str(i) + '联' for i in range(1, 65)],
                   passage_window=selected, rerank_score=1.5)
        choice = json.dumps({'poem': 1, 'line': selected.index(45) + 1})
        backend = Mock(return_value={'choices': [{'message': {'content': choice}}]})
        match, _, reason = select_passage('要找后半首', [doc], backend)
        self.assertEqual(reason, 'selected')
        self.assertEqual(match[1], 45)
        self.assertIn('第45联', backend.call_args.args[0][1]['content'])
        backend.return_value = {'choices': [{'message': {'content': '{"poem":1,"line":9}'}}]}
        self.assertIsNone(select_passage('错误位置', [doc], backend)[0])

    def test_weak_selection_needs_rank_score_and_coverage_to_agree(self):
        doc = dict(title='小诗', author='佚名', paragraphs=['雨过山中静。'], rerank_score=.4,
                   clue_score=3.1, passage_score=2.72, passage_indices=[1])
        backend = Mock(return_value={'choices': [{'message': {'content': '{"poem":1,"line":1}'}}]})
        second = dict(doc, passage_score=2.05)
        self.assertTrue(select_passage('山中雨停，非常安静', [doc, second], backend)[0])
        for weak in [dict(doc, clue_score=1.5), dict(doc, rerank_score=-.1), dict(doc, passage_score=2.2),
                     dict(doc, passage_indices=[])]:
            self.assertIsNone(select_passage('只对上一个字', [weak, second], backend)[0])

    def test_display_in_original_order_and_always_keep_selected_line(self):
        self.assertEqual(locate_evidence(3, [4, 2, 1, 1], 4), [1, 2, 3, 4])
        self.assertEqual(locate_evidence(2, [0, -5, 7, 3, True], 4), [2, 3])
        self.assertEqual(locate_evidence(4, [2] * 3, 4), [2, 4])
        self.assertIn(9, locate_evidence(9, list(range(1, 11)), 10))
        self.assertLessEqual(len(locate_evidence(9, list(range(1, 11)), 10)), 4)
