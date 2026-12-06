"""Restricted-corpus evaluation must retain questions and isolate their labels."""
import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments import research_evaluate as evaluation
from experiments.research_ablation import corpus_support_fn
from experiments.metrics import normalize_answer


class MissingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.record = {'id': 'q1', 'question': 'Which city?', 'answer': 'Paris',
                       'official_answer_aliases': ['paris'], 'gold_doc_ids': ['removed']}
        self.passage = {'chunk_id': 'c1', 'doc_id': 'retained',
                        'source_doc_ids': ['retained'], 'title': 'Cities', 'text': 'Paris is in France.'}

    def test_missing_gold_document_can_have_evidence_in_another_document(self):
        documents = {'retained': normalize_answer(self.passage['text'])}
        coverage = evaluation.reference_coverage(self.record, set(documents))
        self.assertFalse(coverage['any_reference_available'])
        self.assertEqual(coverage['missing_doc_ids'], ['removed'])
        self.assertTrue(evaluation.corpus_has_answer_string(
            self.record, 'canonical', documents, '\n'.join(documents.values())))

    def test_missing_gold_document_without_answer_returns_false(self):
        documents = {'retained': normalize_answer('London is in England.')}
        self.assertFalse(evaluation.corpus_has_answer_string(
            self.record, 'official', documents, '\n'.join(documents.values())))

    def test_ablation_support_handles_missing_gold_and_scans_retained_corpus(self):
        support = corpus_support_fn([{'doc_id': 'retained', 'text': self.passage['text']}])
        self.assertTrue(support(self.record, 'canonical'))
        self.assertFalse(support({**self.record, 'answer': 'London'}, 'canonical'))

    def test_literal_prefilter_preserves_regex_boundaries_and_unicode(self):
        cases = [('Paris', 'parish', False), ('Paris', 'Paris.', True),
                 ('Paris', 'éparis', False), ('York', 'New Yorkshire', False),
                 ('York', 'New York', True), ('Đà Nẵng', 'Đà Nẵng city', True),
                 ('C++', 'C++ programming', True), ('the', 'the city', False),
                 ('Nowhere', 'London', False)]
        for answer, text, expected in cases:
            for gold in (['retained'], ['missing']):
                with self.subTest(answer=answer, text=text, gold=gold):
                    record = {**self.record, 'answer': answer, 'gold_doc_ids': gold}
                    normalized = {'retained': normalize_answer(text)}
                    needle = normalize_answer(answer)
                    direct = bool(needle and re.search(
                        r'(?<!\w)' + re.escape(needle) + r'(?!\w)', normalized['retained']))
                    self.assertEqual(direct, expected)
                    self.assertEqual(evaluation.corpus_has_answer_string(
                        record, 'canonical', normalized, normalized['retained']), direct)
                    support = corpus_support_fn([{'doc_id': 'retained', 'text': text}])
                    self.assertEqual(support(record, 'canonical'), direct)

    def test_absent_literal_does_not_scan_corpus_with_regex(self):
        pattern = Mock()
        pattern.search.side_effect = AssertionError('Absent literal should skip regex search')
        normalized = {'retained': 'london'}
        support = corpus_support_fn([{'doc_id': 'retained', 'text': 'London'}])
        with patch.object(evaluation.re, 'compile', return_value=pattern):
            self.assertFalse(evaluation.corpus_has_answer_string(
                self.record, 'canonical', normalized, 'london'))
            self.assertFalse(support(self.record, 'canonical'))
        pattern.search.assert_not_called()

    def test_missing_references_remain_in_recall_denominator(self):
        record = {**self.record, 'gold_doc_ids': ['retained', 'removed']}
        row = {'record': record, 'retrieval': {m: [self.passage] for m in ('dense', 'bm25', 'hybrid')}}
        metrics = evaluation.retrieval_metrics([row], [1])['dense']
        self.assertEqual(metrics['doc_hit_rate@1'], 1)
        self.assertEqual(metrics['doc_recall@1'], 0.5)
        self.assertEqual(metrics['canonical_answer_recall@1'], 1)

    def test_coverage_reports_partial_and_missing_sources_separately(self):
        records = [self.record, {**self.record, 'gold_doc_ids': ['retained', 'removed']},
                   {**self.record, 'gold_doc_ids': ['retained']}]
        rows = [{'source_document_coverage': evaluation.reference_coverage(r, {'retained'})} for r in records]
        metrics = evaluation.reference_coverage_metrics(rows)
        self.assertEqual(metrics['n'], 3)
        self.assertEqual(metrics['questions_with_any_reference'], 2)
        self.assertEqual(metrics['questions_with_all_references'], 1)
        self.assertEqual(metrics['questions_without_available_reference'], 1)
        self.assertEqual(metrics['reference_links'], 4)
        self.assertEqual(metrics['available_reference_links'], 2)

    def run_fixture(self, record, run_dir):
        calls = []
        passage = self.passage
        config = {'version': 'fixture', 'seed': 42, 'generation': {},
                  'retrieval': {'top_k': 5, 'context_top_n': 2},
                  'evaluation': {'policies': ['official', 'canonical'], 'retrieval_k': [1], 'review_sample': 1}}
        model = {'pilot': False, 'train_ids': ['train1'], 'base_model': {'name': 'fixture'},
                 'config': config, 'precision': 'fp32', 'prompt_template': 'fixture',
                 'source_sha256': {}, 'model_sha256': 'fixture'}

        class Retriever:
            def __init__(self, *args):
                pass

            def all_rankings(self, question):
                calls.append(('retrieve', question))
                return {m: [passage] for m in ('dense', 'bm25', 'hybrid')}

        class Answerer:
            def __init__(self, *args):
                pass

            def answer(self, question, passages=()):
                calls.append(('answer', question, tuple(p['chunk_id'] for p in passages)))
                return {'answer': 'Paris', 'context_used': '\n'.join(p['text'] for p in passages),
                        'used_passages': list(passages), 'latency_ms': 0}

        def read_rows(path):
            if path.name == 'test_qa.jsonl':
                return [record]
            if path.name == 'documents.jsonl':
                return [{'doc_id': passage['doc_id'], 'text': passage['text']}]
            raise AssertionError(f'Unexpected data access: {path}')

        modules = {'torch': SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)),
                   'transformers': SimpleNamespace(set_seed=lambda seed: None)}
        with patch.dict('sys.modules', modules), patch('sys.argv', [
            'research_evaluate', '--split', 'test', '--final', '--run-dir', str(run_dir)]), \
                patch.object(evaluation, 'dataset_manifest', return_value={'config': config, 'models': {'extractive': {}}}), \
                patch.object(evaluation, 'model_run', return_value=model), \
                patch.object(evaluation, 'digest', return_value='fixture'), \
                patch.object(evaluation, 'source_snapshot', return_value='fixture'), \
                patch.object(evaluation.importlib.metadata, 'version', return_value='fixture'), \
                patch.object(evaluation, 'read_jsonl', side_effect=read_rows), \
                patch.object(evaluation, 'ResearchRetriever', Retriever), \
                patch.object(evaluation, 'ResearchGenerator', Answerer), \
                patch.object(evaluation, 'ResearchExtractor', Answerer), \
                patch.object(evaluation, 'bootstrap_difference', return_value={}), \
                patch.object(evaluation, 'export_review'), patch('builtins.print'):
            evaluation.main()
        with gzip.open(run_dir / 'predictions.jsonl.gz', 'rt', encoding='utf8') as stream:
            rows = [json.loads(line) for line in stream]
        return calls, rows, json.loads((run_dir / 'metrics.json').read_text(encoding='utf8'))

    def test_test_labels_never_change_inference_and_missing_sources_do_not_drop_questions(self):
        with tempfile.TemporaryDirectory() as folder:
            first = self.run_fixture(self.record, Path(folder) / 'first')
            changed = {**self.record, 'answer': 'London', 'official_answer_aliases': ['london'],
                       'gold_doc_ids': ['retained']}
            second = self.run_fixture(changed, Path(folder) / 'second')
        self.assertEqual(first[0], second[0])
        self.assertEqual(len(first[1]), 1)
        self.assertEqual(first[2]['n'], 1)
        self.assertEqual(first[2]['source_document_coverage']['questions_without_available_reference'], 1)
        self.assertEqual(first[2]['qa']['rag_full']['canonical']['em'], 1)
        self.assertEqual(second[2]['qa']['rag_full']['canonical']['em'], 0)


if __name__ == '__main__':
    unittest.main()
