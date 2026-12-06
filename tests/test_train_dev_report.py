import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.report_train_dev_research import Evidence, average_scores, checked_rows, compare, coverage_groups, latency_summary, load_run, paired


def row(qid, refs, answer, prediction):
    from experiments.metrics import score_answer
    record = {'id': qid, 'question': qid + '?', 'answer': answer,
              'official_answer_aliases': [answer], 'gold_doc_ids': refs}
    return {'record': record, 'systems': {'a': {'answer': prediction,
        'scores': {policy: score_answer(prediction, record, policy) for policy in ('official', 'canonical')}}}}


class TrainDevReportTests(unittest.TestCase):
    def test_subgroup_arithmetic_preserves_all_questions(self):
        rows = [row('1', ['x'], 'yes', 'yes'), row('2', ['x', 'y'], 'yes', 'no'), row('3', ['z'], 'yes', 'no')]
        groups = coverage_groups(rows, {'x'})
        self.assertEqual(groups['all']['n'], 3)
        self.assertAlmostEqual(groups['all']['qa']['a']['official']['em'], 1 / 3)
        self.assertEqual(groups['any_source']['qa']['a']['official']['em'], .5)
        self.assertEqual(groups['all_sources']['n'], 1)
        self.assertEqual(groups['partial_sources']['n'], 1)
        self.assertEqual(groups['no_source']['n'], 1)

    def test_constant_paired_difference_has_exact_interval(self):
        stats = paired([1, 1, 1], [0, 0, 0])
        self.assertEqual(stats['delta'], 1)
        self.assertEqual(stats['ci95'], [1, 1])
        self.assertEqual(stats['wins'], 3)
        self.assertEqual(stats['ties'], 0)

    def test_pairing_aligns_question_ids_not_row_order(self):
        first = [row('1', [], 'yes', 'yes'), row('2', [], 'no', 'no')]
        second = list(reversed(first))
        self.assertEqual(compare(first, 'a', second, 'a')['official']['em']['ci95'], [0, 0])

    def test_pairing_rejects_different_reference_labels(self):
        with self.assertRaisesRegex(ValueError, 'different question/reference'):
            compare([row('1', [], 'yes', 'yes')], 'a', [row('1', [], 'no', 'no')], 'a')

    def test_rescoring_rejects_inflated_saved_scores(self):
        data = row('1', [], 'yes', 'no')
        data['systems']['a']['scores']['official']['em'] = 1
        with self.assertRaisesRegex(ValueError, 'score mismatch'):
            checked_rows([data], {'1': data['record']})

    def test_empty_groups_do_not_invent_zero_scores(self):
        self.assertEqual(average_scores([]), {})
        with self.assertRaises(ValueError):
            paired([], [])

    def fixture(self, root, data):
        relative = 'results/fixture'
        path = root / relative
        path.mkdir(parents=True)
        prediction = gzip.compress((json.dumps(data) + '\n').encode())
        (path / 'predictions.jsonl.gz').write_bytes(prediction)
        (path / 'manifest.json').write_text(json.dumps({'status': 'complete', 'split': 'test',
            'dataset_sha256': 'dataset', 'n': 1, 'predictions_sha256': hashlib.sha256(prediction).hexdigest()}))
        (path / 'metrics.json').write_text(json.dumps({'n': 1, 'qa': average_scores([data])}))
        return relative

    def test_complete_run_validates_hash_and_recomputes_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = row('1', ['a'], 'yes', 'yes')
            relative = self.fixture(root, data)
            result, rows = load_run(Evidence(root), relative, {'1': data['record']}, {'a'}, 'dataset', 'test')
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['qa']['a']['official']['em'], 1)
            self.assertEqual(result['coverage_groups']['all_sources']['n'], 1)
            self.assertEqual(len(rows), 1)
            self.assertTrue(all(result['validation'].values()))

    def test_changed_prediction_file_fails_integrity_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = row('1', ['a'], 'yes', 'yes')
            relative = self.fixture(root, data)
            changed = {**data, 'extra': 'tampered'}
            (root / relative / 'predictions.jsonl.gz').write_bytes(gzip.compress((json.dumps(changed) + '\n').encode()))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_run(Evidence(root), relative, {'1': data['record']}, {'a'}, 'dataset', 'test')

    def test_missing_run_remains_pending_without_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            result, rows = load_run(Evidence(Path(folder)), 'missing', {}, set(), 'dataset', 'test')
            self.assertEqual(result['status'], 'pending')
            self.assertNotIn('qa', result)
            self.assertEqual(rows, [])

    def test_latency_arithmetic_and_scope_exclude_retrieval(self):
        rows = [row(str(i), [], 'yes', 'yes') for i in range(4)]
        for data, duration in zip(rows, [10, 20, 30, 100]):
            data['systems']['a']['latency_ms'] = duration
        result = latency_summary(rows)
        arm = result['systems']['a']
        self.assertEqual(arm['n'], 4)
        self.assertEqual(arm['mean_ms'], 40)
        self.assertEqual(arm['median_ms'], 25)
        self.assertAlmostEqual(arm['p95_ms'], 89.5)
        self.assertEqual(arm['status'], 'complete')
        self.assertFalse(result['includes_retrieval'])
        self.assertFalse(result['includes_reranking'])

    def test_missing_and_invalid_latency_are_not_zero_imputed(self):
        rows = [row(str(i), [], 'yes', 'yes') for i in range(5)]
        for data, duration in zip(rows, [None, float('nan'), -2, True, 10]):
            data['systems']['a']['latency_ms'] = duration
        arm = latency_summary(rows)['systems']['a']
        self.assertEqual((arm['n'], arm['missing_n'], arm['invalid_n']), (1, 1, 3))
        self.assertEqual(arm['mean_ms'], 10)
        self.assertEqual(arm['status'], 'partial')
        absent = latency_summary([row('none', [], 'yes', 'yes')])['systems']['a']
        self.assertEqual(absent['status'], 'missing')
        self.assertIsNone(absent['mean_ms'])
        self.assertIsNone(absent['median_ms'])
        self.assertIsNone(absent['p95_ms'])


if __name__ == '__main__':
    unittest.main()
