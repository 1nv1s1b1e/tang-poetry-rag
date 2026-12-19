import hashlib,json,re,unittest
from unittest.mock import patch
from tangrag.core import ROOT,COMMIT,Assistant,Retriever,norm
from tangrag.evaluation import benchmark_cases
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.r=Retriever();cls.agent=Assistant(cls.r)
    def test_document_count_and_unique_ids(self):
        self.assertGreaterEqual(len(self.r.docs),5000)
        self.assertEqual(len(self.r.docs),len(self.r.by_id))
    def test_original_integrity_and_pinned_citations(self):
        cache={}
        for d in self.r.docs[::89]:
            name=d['source_file']
            if name not in cache:cache[name]=json.loads((ROOT/'data/raw'/name).read_text(encoding='utf8'))
            original=cache[name][d['record_index']]
            self.assertEqual(d['paragraphs'],original['paragraphs'])
            self.assertEqual(d['title'],original['title'])
            self.assertIn(COMMIT,d['url'])
            self.assertTrue(d['url'].endswith('#L'+str(d['source_line'])))
    def test_traditional_simplified(self):self.assertEqual(norm('鳥飛絕'),norm('鸟飞绝'))
    def test_benchmark_gold_present(self):self.assertEqual(len(benchmark_cases(self.r.docs)),12)
    def test_lexical_retrieves_original_fragment(self):
        hit=self.r.search('千山鸟飞绝万径人踪灭',5,'bm25')
        self.assertTrue(any(norm(d['title'])=='江雪' for d in hit))
    def test_real_vector_and_hybrid_paths(self):
        vector=self.r.search('柳宗元江雪',5,'vector');hybrid=self.r.search('柳宗元江雪',5,'hybrid')
        self.assertTrue(all(-1<=x['score']<=1 for x in vector))
        self.assertNotEqual([x['score'] for x in vector],[x['score'] for x in hybrid])

    def test_scene_retrieval_recovers_dense_candidate_outside_bm25_pool(self):
        question = '一位老人独自在下雪的江面上钓鱼，这是哪首唐诗？'
        correct = next(doc['id'] for doc in self.r.docs
                       if norm(doc['title']) == '江雪' and norm(doc['author']) == '柳宗元')
        previous = self.r.search(question, 5, 'hybrid_v2')
        self.assertNotIn(correct, [doc['id'] for doc in previous])
        self.assertEqual(self.r.search(question, 1)[0]['id'], correct)
        answer = self.agent.ask(question, generate=False)
        self.assertEqual(answer['references'][0]['id'], correct)
        self.assertEqual(answer['status'], 'uncertain')
        self.assertIsNone(answer['selected_id'])
        self.assertEqual([item['id'] for item in answer['candidates']],
                         [item['id'] for item in self.r.search(question, 5)])
        self.assertEqual(len(answer['references']), 1)
        choice = answer['candidates'][1]
        selected = self.agent.ask('查看这首诗的原文', selected_id=choice['id'], generate=False)
        self.assertEqual(selected['selected_id'], choice['id'])
        self.assertIn(choice['preview'], selected['answer'])
        follow = self.agent.ask('这首诗的作者是谁？', selected_id=selected['selected_id'], generate=False)
        self.assertEqual(follow['references'][0]['id'], choice['id'])
        self.assertIn(choice['author'], follow['answer'])

    def test_named_title_and_quoted_line_keep_previous_ranking(self):
        for question in ('王之涣《登鹳雀楼》原文', '孤舟蓑笠翁，独钓寒山雪，这句是哪个作品？'):
            with self.subTest(question=question):
                self.assertEqual(self.r.search(question), self.r.search(question, strategy='hybrid_v2'))

    def test_close_vector_scores_keep_both_retrievers(self):
        question = '以小草被火烧后又重新生长表达生命力的诗'
        hits = self.r.search(question)
        self.assertEqual(hits, self.r.search(question, strategy='hybrid_v2'))
        self.assertEqual(norm(hits[0]['title']), '赋得古原草送别')

    def test_title_ambiguity_requires_choice(self):
        out=self.agent.ask('登鹳雀楼作者是谁',generate=False)
        self.assertEqual(out['status'],'clarify');self.assertGreater(len(out['options']),1)
    def test_selected_ambiguity_resolution(self):
        out=self.agent.ask('登鹳雀楼作者是谁',generate=False)
        option=next(o for o in out['options'] if norm(o['author'])=='王之涣')
        answer=self.agent.ask('登鹳雀楼作者是谁',selected_id=option['id'],generate=False)
        self.assertEqual(answer['selected_id'],option['id'])
    def test_three_turn_work_memory_and_real_citations(self):
        first=self.agent.ask('柳宗元《江雪》原文',generate=False)
        second=self.agent.ask('这首诗作者是谁',selected_id=first['selected_id'],generate=False)
        third=self.agent.ask('这首诗最后一句',selected_id=second['selected_id'],generate=False)
        for out in (first,second,third):
            self.assertEqual(out['selected_id'],first['selected_id'])
            self.assertEqual({r['id'] for r in out['references']},set(re.findall(r'\[(T[0-9a-f]{12})\]',out['answer'])))
    def test_out_of_domain_refusal(self):
        for q in ('明天天气','量子计算如何实现','红烧肉菜谱'):
            self.assertEqual(self.agent.ask(q,generate=False)['status'],'refused')
    def test_unknown_and_empty(self):self.assertEqual(self.agent.ask('',generate=False)['status'],'refused')
    def test_invalid_generated_citation_returns_verified_original(self):
        fake={'choices':[{'message':{'content':'这是一个答案 [T000000000000]'}}]}
        with patch('tangrag.core.chat_completion',return_value=fake):
            out=self.agent.ask('柳宗元江雪的意象如何理解')
        self.assertEqual(out['mode'],'extractive')
        self.assertNotIn('T000000000000',out['answer'])
    def test_followup_next_clause_uses_previous_explicit_anchor(self):
        work=next(d for d in self.r.docs if norm(d['title'])=='山居秋暝' and norm(d['author'])=='王维')
        mode,answer=self.agent.factual('下一句呢',work,[{'role':'user','content':'明月松间照出自哪里'}])
        self.assertEqual(mode,'verified');self.assertIn(norm('清泉石上流'),norm(answer))
    def test_exact_halfline_source_then_followup(self):
        out=self.agent.ask('明月松间照出自哪首诗？',generate=False)
        self.assertEqual(norm(out['references'][0]['title']),'山居秋暝')
        follow=self.agent.ask('下一句呢',selected_id=out['selected_id'],history=[{'role':'user','content':'明月松间照出自哪首诗？'}],generate=False)
        self.assertIn(norm('清泉石上流'),norm(follow['answer']))
    def test_source_index_shape_mismatch_is_rejected(self):
        with patch('tangrag.core.load_docs',return_value=self.r.docs[:-1]):
            with self.assertRaisesRegex(RuntimeError,'mismatch'):Retriever()
    def test_one_valid_and_one_malformed_citation_is_rejected(self):
        wid=next(d['id'] for d in self.r.docs if norm(d['title'])=='江雪' and norm(d['author'])=='柳宗元')
        fake={'choices':[{'message':{'content':f'解读 [{wid}] 错误引用 [T123456及789ab]'}}]}
        with patch('tangrag.core.chat_completion',return_value=fake):
            out=self.agent.ask('柳宗元江雪的意象如何理解')
        self.assertEqual(out['mode'],'extractive');self.assertNotIn('T123456及789ab',out['answer'])
if __name__=='__main__':unittest.main(verbosity=2)
