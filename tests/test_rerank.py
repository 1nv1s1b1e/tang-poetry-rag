import json
import unittest
from unittest.mock import patch

import numpy as np

from tangrag.core import CODE, ROOT, Retriever
from tangrag.rerank import Reranker, candidate_indices, model_present


class RerankTests(unittest.TestCase):
    def test_pool_deduplicates_and_recovers_candidates_from_either_channel(self):
        order = np.arange(60)
        dense = np.roll(-order, 20)
        lexical = np.roll(-order, 40)
        self.assertEqual(candidate_indices(order, dense, lexical), list(range(50)))
        self.assertEqual(candidate_indices(order, -order, -order), list(range(20)))

    def test_missing_model_gives_install_instructions(self):
        with patch('tangrag.rerank.valid_file', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'download_reranker'):
                Reranker(ROOT)

    @unittest.skipUnless(model_present(ROOT), 'Optional reranker not installed')
    def test_scene_order_and_exact_title_bypass(self):
        engine = Retriever()
        title = '柳宗元《江雪》的原文'
        self.assertEqual(engine.search(title, strategy='rerank'), engine.search(title))
        self.assertIsNone(engine.reranker)
        scenes = json.loads((CODE / 'evaluation/scene-queries.json').read_text(encoding='utf8'))
        for case in scenes:
            if case['title'] not in ('南湖早春', '客至'):
                continue
            with self.subTest(title=case['title']):
                hits = engine.search(case['question'], 5, 'rerank')
                self.assertIn(hits[0]['id'], case['gold_ids'])
                self.assertEqual(len({hit['id'] for hit in hits}), 5)
                scores = [hit['rerank_score'] for hit in hits]
                self.assertEqual(scores, sorted(scores, reverse=True))
