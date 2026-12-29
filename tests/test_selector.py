import random
import unittest

from scripts.evaluate_attribution import score as assess
from scripts.selector_data import example, matches, format_input
from scripts.stress_selector import rotate, omitted, literal_predictions
from scripts.train_selector import metrics


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.works = [{'id': f'T{index:012x}', 'author': name, 'title': title,
                       'paragraphs': [first, second]}
                      for index, (name, title, first, second) in enumerate([
                          ('柳宗元', '江雪', '千山鳥飛絕，萬逕人蹤滅。', '孤舟蓑笠翁，獨釣寒江雪。'),
                          ('王維', '山居秋暝', '空山新雨後，天氣晚來秋。', '明月松間照，清泉石上流。'),
                          ('杜甫', '春夜喜雨', '好雨知時節，當春乃發生。', '隨風潛入夜，潤物細無聲。'),
                          ('李商隱', '夜雨寄北', '君問歸期未有期，巴山夜雨漲秋池。', '何當共剪西窗燭，卻話巴山夜雨時。'),
                      ])]
        self.by_id = {doc['id']: doc for doc in self.works}

    def test_all_label_positions_and_no_match(self):
        for kind in ('title', 'author', 'pair'):
            for label in range(5):
                row = example(self.works, kind, label, 2, random.Random(label))
                self.assertEqual(row['label'], label)
                hits = [idx for idx, doc in enumerate(self.works, 1) if matches(row, doc)]
                self.assertEqual(hits, [label] if label else [])
                self.assertNotIn('gold', str(format_input(row['question'], self.works)))
                self.assertEqual(literal_predictions(rotate([row], 1), self.by_id)['correct'], 1)
                self.assertEqual(rotate(rotate([row], 1), 3), [row])

    def test_no_evidence_and_positional_bias(self):
        item = example(self.works, 'title', 3, 1, random.Random(7))
        dropped = omitted([item], [{'choices': ['another']}])[0]
        self.assertEqual(dropped['label'], 0)
        self.assertNotIn(item['choices'][2], dropped['choices'])
        stats = metrics([dict(kind='title', label=label, predicted=0) for label in (0, 1)])
        self.assertEqual(stats['correct'], 1)
        self.assertEqual(stats['no_match_correct'], 1)
        self.assertIsNone(stats['unsupported_fraction'])

    def test_correction_and_wrong_work_are_different(self):
        true, wrong = self.works[:2]
        case = dict(gold_ids=[], quote_ids=[true['id']], quotes=['孤舟蓑笠翁'])
        record = dict(answer=f"《江雪》 [{true['id']}]", status='answered', selected_id=true['id'],
                      references=[{'id':true['id']}], corrections=[])
        result = assess(case, record, self.by_id)
        self.assertFalse(result['strict'])
        self.assertFalse(result['unsupported_reference'])
        record.update(answer=f"第二首 [{wrong['id']}]", references=[{'id':wrong['id']}])
        self.assertTrue(assess(case, record, self.by_id)['unsupported_reference'])
        record.update(answer='不匹配', status='refused', selected_id=None, references=[],
                      corrections=[dict(id=true['id'], indices=[2])])
        result = assess(case, record, self.by_id)
        self.assertTrue(result['strict'] and result['corrected'])
        record['corrections'][0]['indices'] = [1]
        with self.assertRaises(ValueError):
            assess(case, record, self.by_id)
