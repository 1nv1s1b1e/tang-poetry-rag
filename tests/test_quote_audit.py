"""Scoring checks for free recall, supplied candidates and literal source extraction."""
import unittest
from unittest.mock import Mock, patch

from scripts.audit_quotes import audit_item, paired
from scripts.compare_grounding import extract_completion, lookup, score
from scripts.finish_demo import edit_plan, timestamp
from tangrag.evidence import select_passage


class CitationScoring(unittest.TestCase):
    def setUp(self):
        self.poem = dict(id='T001', author='王維', title='山居秋暝', passage_window=[1, 3],
                         paragraphs=['空山新雨後，天氣晚來秋。', '明月松間照，清泉石上流。', '竹喧歸浣女，蓮動下漁舟。'])
        self.case = dict(gold_ids=['T001'], supporting_paragraphs=[1, 3])
        self.index = lookup([self.poem])

    def answer(self, text):
        row = dict(status='answered', author='王维', title='山居秋暝', quote=text)
        return dict(row, score=score(row, self.case, self.index))

    def test_same_evidence_prompt(self):
        reply = {'choices': [{'message': {'content': '{"author":"王維","title":"山居秋暝","quote":"空山新雨後"}'}}]}
        query = '这幅画面出自哪一首诗？'
        with patch('scripts.compare_grounding.chat_completion', return_value=reply) as generate:
            extract_completion(query, [self.poem], multi=True)
        select = Mock(return_value={'choices': [{'message': {'content': '{"poem":0,"line":0}'}}]})
        select_passage(query, [self.poem], select)
        self.assertEqual(generate.call_args.args[0][1], select.call_args.args[0][1])
        self.assertNotIn('明月', generate.call_args.args[0][1]['content'])

    def test_noncontiguous_whole_passages_are_valid_citations(self):
        row = self.answer('空山新雨後，天氣晚來秋。竹喧歸浣女，蓮動下漁舟。')
        res = audit_item(row, self.case, self.poem, 'retrieval')
        self.assertFalse(row['score']['verifiable'])  # The older metric requires exactly one paragraph.
        self.assertTrue(res['covers_all'] and res['exact_set'] and res['every_line_exact'])

    def test_partial_lines_count_as_text_but_not_a_complete_paragraph(self):
        row = self.answer('空山新雨後。竹喧歸浣女。')
        res = audit_item(row, self.case, self.poem, 'retrieval')
        self.assertTrue(res['every_line_exact'])
        self.assertFalse(res['has_a_complete_paragraph'])
        self.assertEqual(res['missing'], [1, 3])

    def test_literal_newline_escape_is_a_separator_and_not_a_changed_character(self):
        row = self.answer(r'空山新雨後，天氣晚來秋。\n竹喧歸浣女，蓮動下漁舟。')
        res = audit_item(row, self.case, self.poem, 'retrieval')
        self.assertTrue(res['every_line_exact'] and res['exact_set'])
        changed = self.answer(r'空山新雨後，天氣晚來秋。\n竹喧歸遊子，蓮動下漁舟。')
        self.assertFalse(audit_item(changed, self.case, self.poem, 'retrieval')['every_line_exact'])

    def test_normalization_separate_from_verbatim(self):
        res = audit_item(self.answer('空山新雨后，天气晚来秋。'), self.case, self.poem, 'retrieval')
        self.assertFalse(res['every_line_exact'])
        self.assertTrue(res['every_line_normalized'])
        self.assertFalse(res['has_a_complete_paragraph'])
        same = audit_item(self.answer('空山新雨后，天气晚来秋。'), self.case, self.poem,
                          'retrieval', normalize_passages=True)
        self.assertTrue(same['has_a_complete_paragraph'])
        self.assertFalse(same['every_line_exact'])

    def test_exact_paired_test_counts_disagreements_only(self):
        def pair(a, b):
            return dict(retrieval=dict(covers_all=a), verified=dict(covers_all=b))
        self.assertEqual(paired([pair(True, True)])['exact_two_sided_p'], 1)
        self.assertEqual(paired([pair(False, True)] * 6 + [pair(True, False)] + [pair(True, True)] * 28 +
                                [pair(False, False)])['exact_two_sided_p'], 0.125)

    def test_no_credit_for_abstention_or_empty_quote(self):
        for version in [self.answer(''), dict(self.answer('竹喧歸浣女'), score={'attribution': False})]:
            res = audit_item(version, self.case, self.poem, 'retrieval')
            self.assertFalse(res['every_line_exact'] or res['covers_all'])

    def test_wrong_reference_cannot_be_hidden_by_matching_text(self):
        row = dict(self.answer('明月松間照，清泉石上流。'), references=['T999'])
        outcome = score(row, self.case, self.index)
        self.assertFalse(outcome['attribution'] or outcome['verifiable'])

    def test_complete_view_is_scored_for_the_deployed_policy(self):
        row = self.answer(self.poem['paragraphs'][0])
        row['raw'] = '《山居秋暝》——王維 [T001]\n' + '\n'.join(self.poem['paragraphs'])
        res = audit_item(row, self.case, self.poem, 'verified')
        self.assertTrue(res['covers_all'])
        self.assertEqual(res['additional'], [2])
        self.assertFalse(res['exact_set'])


class DemoEditing(unittest.TestCase):
    def test_only_idle_spans_are_cut(self):
        items = [('start', 1), ('clue-wait', 3), ('clue-done', 8), ('claim-wait', 11),
                 ('claim-done', 12), ('compare-wait', 15), ('compare-done', 32), ('stop', 36)]
        events = [dict(key=k, time=t, label=k) for k, t in items]
        clips, captions = edit_plan(events, 36)
        self.assertEqual(len(clips), 3)
        self.assertNotIn('claim-wait', [t[2] for t in captions])
        self.assertEqual(captions[0][0], 0)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(captions, captions[1:])))
        self.assertAlmostEqual(captions[-1][1], sum(b - a for a, b in clips))
        self.assertEqual(timestamp(67.13, True), '00:01:07,130')

    def test_unfinished_capture_is_rejected(self):
        with self.assertRaises(ValueError):
            edit_plan([], 20)
