import json
import unittest
from unittest.mock import patch

from scripts import evaluate_terms as runner


def answered(ids):
    return {'status': 'answered', 'answer': ''.join(f'[{wid}]' for wid in ids),
            'references': [{'id': wid} for wid in ids]}


class TermEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = runner.verified_cases()
        cls.multi = next(row for row in cls.cases if len(row['gold_ids']) > 1)

    def test_frozen_cases(self):
        sizes = sorted(len(row['gold_ids']) for row in self.cases)
        self.assertEqual(sizes, [0]*12 + [1]*8 + [2]*2 + [3]*2)

    def test_citations_must_agree(self):
        gold = self.multi['gold_ids']
        bad = 'T000000000000'
        partial = runner.score(self.multi, answered(gold[:1]))
        self.assertTrue(partial['valid_citations'])
        self.assertFalse(partial['full_coverage'])
        for reply in (answered([]), answered(gold + [bad]),
                      dict(answered(gold), answer='无引文'),
                      dict(answered(gold), answer=f'[{gold[0]}][{bad}]'),
                      dict(answered(gold), status='uncertain')):
            self.assertFalse(runner.score(self.multi, reply)['valid_citations'])

    @patch('scripts.evaluate_terms.urllib.request.urlopen')
    def test_request_contains_only_question_and_strategy(self, urlopen):
        urlopen.return_value.__enter__.return_value.read.return_value = b'{}'
        runner.ask('http://127.0.0.1:7864/', '问题')
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), 'POST')
        self.assertEqual(request.full_url, 'http://127.0.0.1:7864/api/chat')
        self.assertEqual(json.loads(request.data), {'question': '问题', 'strategy': 'rerank'})

    @patch('scripts.evaluate_terms.ask')
    def test_summary_and_privacy(self, ask):
        fallback = dict(answered(self.multi['gold_ids']), status='uncertain',
                        generation_error='private', session_id='private',
                        candidates=[{'id': 'private'}], answer='候选 private C:/Users/private')
        ask.side_effect = [fallback, {'status': 'clarify', 'answer': '哪首？', 'options': [{}]},
                           answered(self.multi['gold_ids']), TimeoutError('private')] + [
            answered(row['gold_ids']) if row['gold_ids'] else {'status': 'refused', 'answer': '没有'}
            for row in self.cases[4:]]
        with patch.object(runner, 'verified_cases', return_value=self.cases):
            result = runner.evaluate('http://localhost')
        self.assertNotIn('private', json.dumps(result))
        self.assertEqual(result['details'][0]['candidate_count'], 1)
        self.assertEqual(result['details'][1]['option_count'], 1)
        negative = result['summary']['no-source']
        self.assertEqual(negative['refused'], 8)
        for key in ('uncertain', 'clarify', 'answered_without_match', 'unverified', 'generation_errors'):
            self.assertEqual(negative[key], 1)
        positive = result['summary']['with-source']
        self.assertEqual(positive['valid_citations'], 12)
        self.assertEqual(positive['multi_full_coverage'], 4)
