"""Unit tests for research_evaluate, research_ablation locks, and legacy evaluate_end_to_end."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from experiments import evaluate as legacy_evaluate
from experiments import research_ablation, research_evaluate
from experiments.verify_dataset import digest, write_jsonl


class EvaluateProtocolTests(unittest.TestCase):
    def _row(self, qid: str, question: str, answer: str, dense_ans: str, hybrid_ans: str) -> dict:
        record = {
            'id': qid,
            'question': question,
            'answer': answer,
            'official_answer_aliases': [answer.lower()],
            'gold_doc_ids': ['d1'],
        }
        def _scores(pred):
            from experiments.metrics import score_answer
            return {p: score_answer(pred, record, p) for p in ('official', 'canonical')}

        return {
            'record': record,
            'systems': {
                'rag_full': {
                    'answer': dense_ans,
                    'context_used': 'Source [1] | T\nctx',
                    'used_passages': [{'chunk_id': 'c1', 'doc_id': 'd1', 'text': 'ctx'}],
                    'scores': _scores(dense_ans),
                },
                'rag_hybrid': {
                    'answer': hybrid_ans,
                    'context_used': 'Source [1] | T\nctx',
                    'used_passages': [{'chunk_id': 'c2', 'doc_id': 'd1', 'text': 'ctx'}],
                    'scores': _scores(hybrid_ans),
                },
            },
        }

    def test_model_run_checks_status_dataset_hash_and_model_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            (run_dir / 'model').mkdir()
            weights = run_dir / 'model/model.safetensors'
            weights.write_bytes(b'model-bytes')
            sha = digest(weights)
            manifest = {
                'system': 'rag',
                'status': 'complete',
                'dataset_manifest_sha256': 'data-hash',
                'model_sha256': sha,
            }
            (run_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            self.assertEqual(research_evaluate.model_run(run_dir, 'data-hash', 'rag')['model_sha256'], sha)

            with self.assertRaisesRegex(ValueError, 'incompatible'):
                research_evaluate.model_run(run_dir, 'wrong-hash', 'rag')

            manifest['status'] = 'running'
            (run_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                research_evaluate.model_run(run_dir, 'data-hash', 'rag')

            manifest['status'] = 'complete'
            (run_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            weights.write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                research_evaluate.model_run(run_dir, 'data-hash', 'rag')

    def test_research_evaluate_cli_guards_and_protocol_mismatch(self):
        bad_argvs = [
            ['reval', '--split', 'test'],
            ['reval', '--split', 'test', '--final', '--samples', '5'],
            ['reval', '--split', 'test', '--final', '--allow-pilot'],
            ['reval', '--samples', '0'],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv), patch('sys.argv', argv), self.assertRaises(SystemExit) as cm:
                research_evaluate.main()
            self.assertEqual(cm.exception.code, 2)

        base_model = {
            'pilot': False, 'train_ids': ['q1'], 'base_model': {'name': 't5'},
            'config': {'version': 'v1'}, 'precision': 'bf16',
            'prompt_template': 'tmpl', 'source_sha256': {'a': '1'},
        }
        with patch('sys.argv', ['reval', '--split', 'dev']), \
             patch.object(research_evaluate, 'dataset_manifest', return_value={'config': {'version': 'v1'}}), \
             patch.object(research_evaluate, 'digest', return_value='data-hash'), \
             patch.object(research_evaluate, 'model_run', side_effect=[
                 dict(base_model),
                 {**base_model, 'train_ids': ['q2']},
             ]):
            with self.assertRaisesRegex(ValueError, 'training QA IDs'):
                research_evaluate.main()

        with patch('sys.argv', ['reval', '--split', 'dev']), \
             patch.object(research_evaluate, 'dataset_manifest', return_value={'config': {'version': 'v1'}}), \
             patch.object(research_evaluate, 'digest', return_value='data-hash'), \
             patch.object(research_evaluate, 'model_run', side_effect=[
                 {**base_model, 'pilot': True},
                 dict(base_model),
             ]):
            with self.assertRaisesRegex(ValueError, '--allow-pilot'):
                research_evaluate.main()

    def test_bootstrap_difference_is_deterministic_and_directional(self):
        rows = [
            self._row('q1', 'Q1?', 'Paris', 'London', 'Paris'),
            self._row('q2', 'Q2?', 'Rome', 'Rome', 'Rome'),
            self._row('q3', 'Q3?', 'Berlin', 'Wrong', 'Berlin'),
        ]
        first = research_evaluate.bootstrap_difference(rows, 'official', seed=42)
        second = research_evaluate.bootstrap_difference(rows, 'official', seed=42)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first['em']['hybrid_minus_dense'], 2 / 3)
        self.assertGreaterEqual(first['em']['paired_bootstrap_95_ci'][0], 0.0)

    def test_export_review_writes_blinded_csv_and_verifiable_hashes(self):
        rows = [self._row(f'q{i}', f'Question {i}?', 'Paris', 'Paris', 'London') for i in range(4)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            research_evaluate.export_review(rows, out, size=2, seed=42)
            with (out / 'human_review_blinded.csv').open('r', encoding='utf-8-sig', newline='') as stream:
                csv_rows = list(csv.DictReader(stream))
            key = json.loads((out / 'review_key.json').read_text(encoding='utf8'))
        self.assertEqual(len(csv_rows), 4)
        self.assertEqual(len(key['selected_question_ids']), 2)
        for item, mapping in zip(csv_rows, key['mapping']):
            self.assertEqual(item['review_id'], mapping['review_id'])
            self.assertEqual(item['faithfulness'], '')
            self.assertEqual(item['citation_labels_json'], '')
            immutable = {f: item[f] for f in ('question', 'prediction', 'context_used', 'source_chunk_ids')}
            expected_sha = hashlib.sha256(json.dumps(immutable, sort_keys=True, ensure_ascii=False).encode('utf8')).hexdigest()
            self.assertEqual(mapping['payload_sha256'], expected_sha)

    def test_research_ablation_test_lock_rejects_missing_or_tampered_inputs(self):
        from experiments import research_pipeline
        for argv in (['ablation', '--split', 'test'], ['ablation', '--split', 'test', '--lock', 'lock.json', '--samples', '5']):
            with patch('sys.argv', argv), \
                 patch.object(research_pipeline, 'dataset_manifest', return_value={'config': {'version': 'v1'}}), \
                 patch.object(research_ablation, 'digest', return_value='data-hash'), \
                 patch.object(research_evaluate, 'model_run', return_value={'pilot': False, 'model_sha256': 'rag-sha'}), \
                 self.assertRaises(SystemExit):
                research_ablation.main()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reranker = root / 'reranker'
            reranker.mkdir()
            (reranker / 'model.safetensors').write_bytes(b'rr')
            src_file = root / 'experiments_file.py'
            src_file.write_text('print(1)', encoding='utf8')
            lock_path = root / 'lock.json'
            lock = {
                'dataset_manifest_sha256': 'data-hash',
                'reranker_sha256': digest(reranker / 'model.safetensors'),
                'runs': [{'rag_model_sha256': 'rag-sha', 'configs': ['dense_top2_512', 'rerank_top2_512']}],
                'source_sha256': {'experiments_file.py': 'wrong-sha'},
            }
            lock_path.write_text(json.dumps(lock), encoding='utf8')
            with patch('sys.argv', ['ablation', '--split', 'test', '--lock', str(lock_path),
                                    '--reranker', str(reranker), '--configs', 'dense_top2_512,rerank_top2_512']), \
                 patch.object(research_ablation, 'PROJECT_ROOT', root), \
                 patch.object(research_pipeline, 'dataset_manifest', return_value={'config': {'version': 'v1'}}), \
                 patch.object(research_ablation, 'digest', side_effect=lambda p: 'data-hash' if p.name == 'manifest.json' else digest(p)), \
                 patch.object(research_evaluate, 'model_run', return_value={'pilot': False, 'model_sha256': 'rag-sha'}):
                with self.assertRaisesRegex(ValueError, 'changed after the test lock'):
                    research_ablation.main()

    def test_legacy_evaluate_end_to_end_aggregates_metrics_and_writes_jsonl(self):
        rag = Mock()
        rag.metadata = [
            {'chunk_id': 0, 'doc_id': 'gold', 'text': 'The capital of France is Paris.'},
            {'chunk_id': 1, 'doc_id': 'other', 'text': 'Berlin is in Germany.'},
        ]
        rag.retrieve.return_value = [{'chunk_id': 0, 'doc_id': 'gold', 'text': 'The capital of France is Paris.', 'score': 0.9}]
        rag.generate_with_evidence.return_value = {
            'answer': 'Paris',
            'context_used': 'The capital of France is Paris.',
            'used_passages': [rag.metadata[0]],
            'input_tokens': 12,
        }
        rag.answer_retrieval_only.return_value = {
            'answer': 'Paris',
            'context_used': 'The capital of France is Paris.',
            'used_passages': [rag.metadata[0]],
        }
        rag.answer_generator_only.return_value = 'Lyon'
        records = [
            {'question': 'Capital of France?', 'answer': 'Paris', 'answer_aliases': ['City of Light'], 'gold_doc_id': 'gold'},
        ]
        with tempfile.TemporaryDirectory() as folder:
            out_path = Path(folder) / 'predictions.jsonl'
            with out_path.open('w', encoding='utf8') as writer, patch('builtins.print'):
                rows, summary = legacy_evaluate.evaluate_end_to_end(rag, records, writer=writer, top_k=1)
            written = [json.loads(line) for line in out_path.read_text(encoding='utf8').splitlines() if line.strip()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(written), 1)
        self.assertEqual(summary['n'], 1)
        self.assertEqual(summary['qa']['rag_full']['em'], 1.0)
        self.assertEqual(summary['qa']['retrieval_only']['em'], 1.0)
        self.assertEqual(summary['qa']['generator_only']['em'], 0.0)
        self.assertEqual(summary['error_breakdown'], {'correct': 1})


if __name__ == '__main__':
    unittest.main()
