"""The offline experiment views must be derived from the same public response archives."""
import json
import unittest

from tangrag import study, web


class StudyViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document = web.experiments()
        part = document.split('<script type="application/json" id="results">', 1)[1].split('</script>', 1)[0]
        cls.data = json.loads(part)
        cls.document = document

    def test_only_fixed_data_is_shown(self):
        self.assertNotIn('%%RESULTS%%', self.document)
        self.assertIs(study.render(), self.document)
        self.assertNotIn('session_id', self.document)
        self.assertNotIn('fetch(', self.document)
        self.assertTrue(all(work['url'].startswith('https://github.com/chinese-poetry/chinese-poetry/')
                            for work in self.data['sources'].values()))

    def test_poem_metadata_and_evidence(self):
        for name in ['scene', 'check']:
            self.assertEqual(len(self.data[name]), 36)
        for row in self.data['scene']:
            n = len(self.data['sources'][row['source']]['paragraphs'])
            self.assertTrue(all(1 <= i <= n for i in row['expected']))
        for row in self.data['check']:
            self.assertTrue(row['sources'])
            self.assertTrue(all(row['sources'].values()))
            self.assertTrue(row['after']['correct'])

    def test_all_positions_and_matched_counts(self):
        for name, size in [('acceptance', 8), ('checked', 8), ('fresh', 10)]:
            rows = self.data[name]
            self.assertEqual(len(rows), size)
            totals = study.read('final-long-' + name)['summary']
            for mode in ['marked', 'unmarked']:
                points = [trial for row in rows for trial in row[mode].values()]
                for row in rows:
                    self.assertEqual(set(row[mode]), {'early', 'middle', 'late'})
                self.assertEqual(sum(item['hit'] for item in points), totals[mode]['complete'])
                self.assertEqual(sum(item['initial_ok'] for item in points), totals[mode]['initial_both'])
                self.assertTrue(all(item['tokens'] > 32768 for item in points))

    def test_selector_preserves_candidate_identity(self):
        rows = self.data['selector']
        self.assertEqual(len(rows), 36)
        for row in rows:
            ids = [order['order'][order['label'] - 1] if order['label'] else None
                   for order in row['rotations']]
            self.assertEqual(len(set(ids)), 1)
            self.assertEqual(len(ids), 4)
            for view in row['rotations']:
                self.assertTrue(all(0 <= guess <= 4 for guess in view['guesses']))
