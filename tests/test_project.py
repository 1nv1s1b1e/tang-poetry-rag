import json,re,unittest
from unittest.mock import patch
from tangrag.core import ROOT,COMMIT,Assistant,Retriever,norm
from tangrag.evaluation import benchmark_cases

class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=Retriever();cls.agent=Assistant(cls.r)
    def test_corpus_and_gold(self):
        self.assertEqual(len(self.r.docs),12000)
        self.assertEqual(len(self.r.docs),len(self.r.by_id))
        self.assertEqual(len(benchmark_cases(self.r.docs)),12)
    def test_original_integrity(self):
        for d in self.r.docs[::89]:
            original=json.loads((ROOT/'data/raw'/d['source_file']).read_text(encoding='utf8'))[d['record_index']]
            self.assertEqual(d['paragraphs'],original['paragraphs'])
            self.assertEqual(d['title'],original['title'])
            self.assertIn(COMMIT,d['url'])
    def test_normalization(self):self.assertEqual(norm('鳥飛絕'),norm('鸟飞绝'))
    def test_lexical(self):
        self.assertTrue(any(norm(d['title'])=='江雪' for d in self.r.search('千山鸟飞绝万径人踪灭',5,'bm25')))
    def test_real_vector_and_hybrid(self):
        a=self.r.search('柳宗元江雪',5,'vector');b=self.r.search('柳宗元江雪',5,'hybrid')
        self.assertNotEqual([x['score'] for x in a],[x['score'] for x in b])
        self.assertTrue(all(-1<=x['score']<=1 for x in a))
    def test_ambiguity(self):
        out=self.agent.ask('登鹳雀楼作者是谁',generate=False)
        self.assertEqual(out['status'],'clarify')
        chosen=next(x for x in out['options'] if norm(x['author'])=='王之涣')
        self.assertEqual(self.agent.ask('登鹳雀楼作者是谁',selected_id=chosen['id'],generate=False)['selected_id'],chosen['id'])
    def test_followup(self):
        first=self.agent.ask('柳宗元《江雪》原文',generate=False)
        second=self.agent.ask('这首诗作者是谁',selected_id=first['selected_id'],generate=False)
        self.assertEqual(first['selected_id'],second['selected_id'])
    def test_refusal(self):
        self.assertEqual(self.agent.ask('明天天气',generate=False)['status'],'refused')
        self.assertEqual(self.agent.ask('',generate=False)['status'],'refused')
    def test_citation_validation(self):
        with patch('tangrag.core.chat_completion',return_value={'choices':[{'message':{'content':'错误 [T000000000000]'}}]}):
            out=self.agent.ask('柳宗元江雪的意象如何理解')
        self.assertEqual(out['mode'],'extractive')
        self.assertNotIn('T000000000000',out['answer'])

if __name__=='__main__':unittest.main(verbosity=2)
