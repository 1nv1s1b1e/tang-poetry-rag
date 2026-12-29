import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from tangrag import web


class WebComparisonTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(web, '_agent', object()))
        self.enterContext(patch.object(web, '_sessions', {}))
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, TANGRAG_TOKENIZER=self.directory))

    def test_requires_tokenizer(self):
        with self.assertRaises(HTTPException) as raised:
            web.chat(web.Question(question='比较《江雪》和《山居秋暝》', long_context=True))
        self.assertEqual(raised.exception.status_code, 503)
        self.assertFalse(web.health()['long_context_available'])

    def test_comparison_does_not_write_session_questions_to_disk(self):
        os.environ['TANGRAG_TOKENIZER'] = self.directory
        Path(self.directory, 'tokenizer.json').write_text('{}', encoding='utf8')
        self.assertTrue(web.health()['long_context_available'])
        question = '比较《江雪》和《山居秋暝》'
        session = {'selected_id': 'example', 'position': {'index': 3}, 'history': []}
        web._sessions['user'] = session
        with patch('tangrag.web.ask_long') as compare:
            for valid in [True, False]:
                compare.return_value = {'answer': '两首诗的原文', 'references': [],
                                        'generation_validation_passed': valid}
                result = web.chat(web.Question(question=question, session_id='user', long_context=True))
                compare.assert_called_with(question, agent=web._agent, save=False, require_comparison=True)
                self.assertEqual(result['session_id'], 'user')
                self.assertEqual(result['status'], 'answered' if valid else 'uncertain')
                self.assertFalse(session['selected_id'])
                self.assertFalse(session['position'])
