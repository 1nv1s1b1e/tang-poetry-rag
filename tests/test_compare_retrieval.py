import unittest
from unittest.mock import Mock, call

from scripts.compare_retrieval import VALIDATION_FALLBACK, compare, score_answer


class ComparisonTests(unittest.TestCase):
    def test_ranks_and_independent_agent_calls(self):
        retriever, agent = Mock(), Mock()
        retriever.search.return_value = [{'id': str(i)} for i in range(1, 11)]
        cases = [dict(question='q' + wid, gold_ids=[wid]) for wid in ('1', '5', '10', '11')]
        agent.ask.return_value = dict(status='answered', references=[{'id': '1'}])
        result = compare(cases, retriever, agent)
        self.assertEqual([row['strategies']['vector']['gold_rank'] for row in result['rows']],
                         [1, 5, 10, None])
        self.assertEqual(result['summary']['bm25'],
                         dict(top1_hits=1, recall_at_5_hits=2, mrr_at_5=0.3))
        self.assertEqual(result['summary']['hybrid']['answered_with_gold'], 1)
        self.assertEqual(agent.ask.call_args_list, [
            call(c['question'], generate=True, strategy=s)
            for c in cases for s in ('hybrid_v2', 'hybrid')])

    def test_uncertain_reference_counts_only_for_document_f1(self):
        output = dict(status='uncertain', mode='extractive', generation_error=VALIDATION_FALLBACK,
                      references=[{'id': 'a'}, {'id': 'b'}])
        response = score_answer(output, {'a', 'alternative'})
        self.assertFalse(response['answered_with_gold'])
        self.assertAlmostEqual(response['citation_f1'], 2 / 3)
        output['generation_error'] = 'URLError: connection failed'
        with self.assertRaises(RuntimeError):
            score_answer(output, {'a'})
