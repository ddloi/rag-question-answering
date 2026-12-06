"""The single demo page and its API, without loading any model."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from ragqa import research_web, web


class DemoPageTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(web.app)
        research_web.demo_cases.cache_clear()
        self.addCleanup(research_web.demo_cases.cache_clear)

    def test_page_shows_three_models_and_the_improvement_separately(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        for system in ('generator_only', 'retrieval_only', 'rag', 'improved'):
            self.assertIn(f'id="answer-{system}"', response.text)
        self.assertLess(response.text.index('id="answer-rag"'), response.text.index('id="improvement-title"'))

    def test_old_pages_are_gone(self):
        for path in ('/research', '/legacy'):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_load_is_refused_when_models_are_missing(self):
        with patch.object(research_web, 'available', return_value=False):
            self.assertEqual(self.client.post('/api/load').status_code, 409)

    def test_execute_needs_loaded_models(self):
        with patch.dict(research_web._state, status='idle'):
            self.assertEqual(self.client.post('/api/execute', json={'query': 'Who?'}).status_code, 409)

    def test_blank_question_is_rejected(self):
        self.assertEqual(self.client.post('/api/execute', json={'query': '   '}).status_code, 422)

    def test_client_labels_never_reach_the_models(self):
        with patch.dict(research_web._state, status='ready'), patch.object(research_web, '_runtime') as runtime:
            runtime.answer.return_value = {'systems': {}}
            response = self.client.post('/api/execute', json={'query': 'Who?', 'answer': 'Injected label'})
        self.assertEqual(response.status_code, 200)
        runtime.answer.assert_called_once_with('Who?')

    def test_simultaneous_request_is_rejected(self):
        with patch.dict(research_web._state, status='ready'), patch.object(research_web, '_runtime', Mock()):
            research_web._lock.acquire()
            try:
                self.assertEqual(self.client.post('/api/execute', json={'query': 'Who?'}).status_code, 409)
            finally:
                research_web._lock.release()

    def test_info_lists_the_sample_cases(self):
        cases = self.client.get('/api/info').json()['cases']
        labels = [c['label'] for c in cases]
        self.assertEqual(labels.count('Cả ba mô hình đều đúng'), 3)
        others = [label for label in set(labels) if label != 'Cả ba mô hình đều đúng']
        self.assertTrue(others)
        for label in others:
            self.assertEqual(labels.count(label), 1)

    def test_info_still_works_without_the_cases_file(self):
        with patch.object(research_web, 'CASES_FILE', Path('missing_demo_cases.json')), self.assertLogs(level='WARNING'):
            response = self.client.get('/api/info')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['cases'], [])


if __name__ == '__main__':
    unittest.main()
