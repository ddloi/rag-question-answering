"""The single demo page and its API, without loading any model."""
import json
import tempfile
import threading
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

    def test_static_assets_and_validation_hooks_exist(self):
        js = self.client.get('/static/app.js')
        css = self.client.get('/static/style.css')
        self.assertEqual(js.status_code, 200)
        self.assertEqual(css.status_code, 200)
        self.assertIn('AbortController', js.text)
        self.assertIn('question-error', js.text)

    def test_old_pages_are_gone(self):
        for path in ('/research', '/legacy'):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_load_is_refused_when_models_are_missing(self):
        with patch.object(research_web, 'available', return_value=False):
            self.assertEqual(self.client.post('/api/load').status_code, 409)

    def test_load_is_nonblocking_and_starts_single_worker(self):
        state = {'status': 'idle', 'error': None}
        with patch.dict(research_web._state, state, clear=True), \
             patch.object(research_web, 'available', return_value=True), \
             patch('ragqa.research_web.threading.Thread') as worker:
            first = self.client.post('/api/load')
            second = self.client.post('/api/load')
        self.assertEqual(first.status_code, 202)
        self.assertEqual(first.json()['status'], 'loading')
        self.assertEqual(second.status_code, 202)
        worker.assert_called_once()
        worker.return_value.start.assert_called_once()

    def test_failed_load_sets_error_clears_runtime_and_allows_retry(self):
        state = {'status': 'idle', 'error': None}
        with patch.dict(research_web._state, state, clear=True), \
             patch.object(research_web, '_runtime', object()), \
             patch.object(research_web, 'DemoRuntime', side_effect=RuntimeError('missing checkpoint')), \
             self.assertLogs(level='ERROR'):
            research_web.load_runtime()
            self.assertIsNone(research_web._runtime)
            self.assertEqual(research_web._state['status'], 'error')
            info = self.client.get('/api/info').json()
            self.assertEqual(info['status'], 'error')
            self.assertTrue(info['error'])
            with patch.object(research_web, 'available', return_value=True), \
                 patch('ragqa.research_web.threading.Thread') as worker:
                retry = self.client.post('/api/load')
        self.assertEqual(retry.status_code, 202)
        self.assertEqual(retry.json()['status'], 'loading')
        worker.return_value.start.assert_called_once()

    def test_thread_start_failure_resets_loading_state(self):
        state = {'status': 'idle', 'error': None}
        with patch.dict(research_web._state, state, clear=True), \
             patch.object(research_web, 'available', return_value=True), \
             patch('ragqa.research_web.threading.Thread') as worker:
            worker.return_value.start.side_effect = RuntimeError('thread limit')
            response = self.client.post('/api/load')
            self.assertEqual(response.status_code, 500)
            self.assertEqual(research_web._state['status'], 'error')

    def test_execute_needs_loaded_models(self):
        for status in ('idle', 'loading', 'error'):
            with self.subTest(status=status), \
                 patch.dict(research_web._state, {'status': status, 'error': None}, clear=True), \
                 patch.object(research_web, '_runtime', Mock()) as runtime:
                self.assertEqual(self.client.post('/api/execute', json={'query': 'Who?'}).status_code, 409)
                runtime.answer.assert_not_called()

    def test_query_validation_rejects_invalid_and_accepts_stripped_bounds(self):
        for payload in ({'query': ''}, {'query': '   '}, {'query': 'x' * 2001},
                        {'query': 'Who?\x00'}, {'query': '???'}, {}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post('/api/execute', json=payload).status_code, 422)
        max_query = 'x' * 2000
        with patch.dict(research_web._state, status='ready'), patch.object(research_web, '_runtime') as runtime:
            runtime.answer.return_value = {'systems': {}}
            response = self.client.post('/api/execute', json={'query': f'  {max_query}  '})
        self.assertEqual(response.status_code, 200)
        runtime.answer.assert_called_once_with(max_query)

    def test_execute_model_error_returns_500_and_releases_lock(self):
        with patch.dict(research_web._state, status='ready'), patch.object(research_web, '_runtime') as runtime:
            runtime.answer.side_effect = [RuntimeError('CUDA OOM'), {'systems': {'ok': True}}]
            with self.assertLogs(level='ERROR'):
                failed = self.client.post('/api/execute', json={'query': 'Who?'})
            self.assertEqual(failed.status_code, 500)
            self.assertFalse(research_web._lock.locked())
            recovered = self.client.post('/api/execute', json={'query': 'Who?'})
        self.assertEqual(recovered.status_code, 200)
        self.assertEqual(recovered.json(), {'systems': {'ok': True}})

    def test_execute_timeout_returns_504_and_blocks_overlap_until_done(self):
        started = threading.Event()
        release = threading.Event()

        def slow_answer(_query):
            started.set()
            release.wait(timeout=2.0)
            return {'systems': {}}

        runtime = Mock()
        runtime.answer.side_effect = slow_answer
        with patch.dict(research_web._state, status='ready'), \
             patch.object(research_web, '_runtime', runtime), \
             patch.object(research_web, 'INFERENCE_TIMEOUT_SECONDS', 0.05):
            try:
                with self.assertLogs(level='ERROR'):
                    timed_out = self.client.post('/api/execute', json={'query': 'Who?'})
                self.assertEqual(timed_out.status_code, 504)
                self.assertTrue(started.is_set())
                concurrent = self.client.post('/api/execute', json={'query': 'Who?'})
                self.assertEqual(concurrent.status_code, 409)
            finally:
                release.set()
            # Wait briefly for worker's finally block to release the lock.
            self.assertTrue(research_web._lock.acquire(timeout=2.0))
            research_web._lock.release()
            runtime.answer.side_effect = None
            runtime.answer.return_value = {'systems': {'recovered': True}}
            ok = self.client.post('/api/execute', json={'query': 'Who?'})
        self.assertEqual(ok.status_code, 200)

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

    def test_available_and_improved_available_verify_required_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / 'data'
            models_dir = root / 'models'
            reranker_dir = root / 'reranker'
            retrieved_dir = models_dir / 'rag_retrieved'
            data_dir.mkdir()
            (data_dir / 'manifest.json').write_text(json.dumps({'status': 'complete'}), encoding='utf8')
            for filename in research_web.REQUIRED_DATA_FILES:
                (data_dir / filename).write_text('{}', encoding='utf8')
            for system in ('closed_book', 'rag', 'rag_retrieved'):
                model_dir = models_dir / system / 'model'
                model_dir.mkdir(parents=True)
                (models_dir / system / 'manifest.json').write_text(
                    json.dumps({'status': 'complete', 'pilot': False}), encoding='utf8')
                (model_dir / 'model.safetensors').write_bytes(b'weights')
                (model_dir / 'config.json').write_text('{}', encoding='utf8')
            reranker_dir.mkdir()
            (reranker_dir / 'model.safetensors').write_bytes(b'reranker')
            (reranker_dir / 'config.json').write_text('{}', encoding='utf8')

            with patch.object(research_web, 'DATA', data_dir), \
                 patch.object(research_web, 'MODELS', models_dir), \
                 patch.object(research_web, 'RETRIEVED_RAG', retrieved_dir), \
                 patch.object(research_web, 'RERANKER_DIR', reranker_dir):
                self.assertTrue(research_web.available())
                self.assertTrue(research_web.improved_available())

                (data_dir / 'faiss.index').unlink()
                self.assertFalse(research_web.available())

                (reranker_dir / 'model.safetensors').unlink()
                self.assertFalse(research_web.improved_available())

    def test_demo_runtime_answer_uses_reranker_and_attaches_dev_reference(self):
        runtime = research_web.DemoRuntime.__new__(research_web.DemoRuntime)
        runtime.config = {'retrieval': {'pool': 4, 'top_k': 3, 'context_top_n': 2}}
        runtime.data_hash = 'data-hash'
        dense = [
            {'chunk_id': 'c1', 'doc_id': 'd1', 'title': 'Title 1', 'text': 'First text', 'rank': 1, 'score': 0.9},
            {'chunk_id': 'c2', 'doc_id': 'd2', 'title': 'Title 2', 'text': 'Second text', 'rank': 2, 'score': 0.8},
            {'chunk_id': 'c3', 'doc_id': 'd3', 'title': 'Title 3', 'text': 'Third text', 'rank': 3, 'score': 0.7},
        ]
        runtime.retriever = Mock()
        runtime.retriever.dense_many.return_value = [dense]
        runtime.closed = Mock()
        runtime.closed.answer.return_value = {'answer': 'Wrong', 'latency_ms': 1.0}
        runtime.extractor = Mock()
        runtime.extractor.answer.return_value = {'answer': 'Paris', 'latency_ms': 2.0}
        runtime.rag = Mock()
        runtime.rag.answer.return_value = {'answer': 'Paris', 'latency_ms': 3.0}
        runtime.reranker = Mock()
        runtime.reranker.predict.return_value = [0.1, 0.9, 0.5]
        runtime.improved = Mock()
        runtime.improved.answer.return_value = {'answer': 'Paris', 'latency_ms': 4.0}
        runtime.references = {
            'which city?': {'id': 'qb_1', 'question': 'Which city?', 'answer': 'Paris',
                            'official_answer_aliases': ['paris']}
        }
        runtime.label_audit = {'question_id': 'qb_1', 'dataset_manifest_sha256': 'data-hash',
                               'primary_source': 'https://example.org/source'}

        output = runtime.answer('  Which city?  ')
        self.assertEqual(output['query'], 'Which city?')
        runtime.reranker.predict.assert_called_once_with(
            [('Which city?', 'Title 1\nFirst text'),
             ('Which city?', 'Title 2\nSecond text'),
             ('Which city?', 'Title 3\nThird text')],
            show_progress_bar=False,
        )
        improved_passages = runtime.improved.answer.call_args.args[1]
        self.assertEqual([p['chunk_id'] for p in improved_passages], ['c2', 'c3'])
        self.assertEqual([p['chunk_id'] for p in output['retrieval']['rerank']], ['c2', 'c3', 'c1'])
        self.assertEqual(output['systems']['rag']['scores']['official']['em'], 1)
        self.assertEqual(output['systems']['generator_only']['scores']['official']['em'], 0)
        self.assertIn('https://example.org/source', output['reference']['audit_note'])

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
