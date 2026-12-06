"""Unit tests for research retrieval, RRF fusion, reranker, and retrieved training contexts."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments import evaluate as legacy_evaluate
from experiments import research_ablation, research_pipeline, research_train_retrieved
from experiments.verify_dataset import digest, write_jsonl


class _Offsets:
    def __init__(self, end):
        self.end = end

    def __getitem__(self, index):
        return self

    def tolist(self):
        return [[0, self.end], [0, 0]]


class _OffsetTokenizer:
    def __call__(self, text, **options):
        return {'offset_mapping': _Offsets(min(options['max_length'], len(text))), 'input_ids': [1, 2]}


class RetrievalAndRerankerTests(unittest.TestCase):
    def _write_frozen_dataset(self, root: Path) -> dict:
        chunks = [
            {'chunk_id': 'c0', 'doc_id': 'd0', 'title': 'Alpha', 'text': 'Quark physics particle.'},
            {'chunk_id': 'c1', 'doc_id': 'd1', 'title': 'Beta', 'text': 'Alpha particle decay.'},
            {'chunk_id': 'c2', 'doc_id': 'd2', 'title': 'Gamma', 'text': 'Classical mechanics motion.'},
        ]
        files = {
            'chunk_metadata.jsonl': chunks,
            'documents.jsonl': [{'doc_id': f'd{i}', 'text': c['text']} for i, c in enumerate(chunks)],
            'train_qa.jsonl': [],
            'dev_qa.jsonl': [],
            'test_qa.jsonl': [],
            'training_accepted.jsonl': [],
            'training_rejected.jsonl': [],
        }
        for name, rows in files.items():
            write_jsonl(root / name, rows)
        (root / 'faiss.index').write_bytes(b'fake-faiss')
        manifest = {
            'status': 'complete',
            'config': {'retrieval': {'pool': 3, 'rrf_constant': 60, 'top_k': 3, 'context_top_n': 2}},
            'models': {'embedding': {'name': 'fake-minilm', 'revision': 'rev1'}},
            'embedding_max_tokens': 256,
            'output_sha256': {p.name: digest(p) for p in root.iterdir() if p.is_file()},
        }
        (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
        return manifest

    def test_dataset_manifest_rejects_incomplete_or_tampered_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self._write_frozen_dataset(root)
            self.assertEqual(research_pipeline.dataset_manifest(root)['status'], 'complete')

            (root / 'chunk_metadata.jsonl').write_text('{"chunk_id":"tampered"}\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                research_pipeline.dataset_manifest(root)

            manifest['status'] = 'building'
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'not complete'):
                research_pipeline.dataset_manifest(root)

    def test_research_retriever_init_validates_index_metric_dim_and_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_frozen_dataset(root)

            fake_faiss = SimpleNamespace(
                METRIC_INNER_PRODUCT=1,
                read_index=lambda _path: SimpleNamespace(ntotal=3, d=384, metric_type=1),
            )
            fake_encoder = Mock()
            fake_encoder.get_embedding_dimension.return_value = 384
            fake_encoder.max_seq_length = 256
            fake_st = SimpleNamespace(SentenceTransformer=Mock(return_value=fake_encoder))
            with patch.dict('sys.modules', {'faiss': fake_faiss, 'sentence_transformers': fake_st}):
                retriever = research_pipeline.ResearchRetriever(root, with_sparse=False)
                self.assertEqual(len(retriever.metadata), 3)
                self.assertIsNone(retriever.bm25)

                fake_faiss.read_index = lambda _p: SimpleNamespace(ntotal=3, d=384, metric_type=0)
                with self.assertRaisesRegex(ValueError, 'inner-product'):
                    research_pipeline.ResearchRetriever(root, with_sparse=False)

                fake_faiss.read_index = lambda _p: SimpleNamespace(ntotal=2, d=384, metric_type=1)
                with self.assertRaisesRegex(ValueError, 'Index/metadata/encoder mismatch'):
                    research_pipeline.ResearchRetriever(root, with_sparse=False)

                fake_faiss.read_index = lambda _p: SimpleNamespace(ntotal=3, d=384, metric_type=1)
                fake_encoder.max_seq_length = 128
                with self.assertRaisesRegex(ValueError, 'token budget'):
                    research_pipeline.ResearchRetriever(root, with_sparse=False)

    def test_dense_many_filters_negative_indices_and_preserves_ranks(self):
        retriever = research_pipeline.ResearchRetriever.__new__(research_pipeline.ResearchRetriever)
        retriever.metadata = [
            {'chunk_id': 'c0', 'doc_id': 'd0', 'text': 'Zero'},
            {'chunk_id': 'c1', 'doc_id': 'd1', 'text': 'One'},
        ]
        retriever.encoder = Mock()
        retriever.encoder.encode.return_value = np.array([[1.0, 0.0]], dtype='float32')
        retriever.index = Mock()
        retriever.index.search.return_value = (
            np.array([[0.91, -1.0]], dtype='float32'),
            np.array([[1, -1]], dtype='int64'),
        )
        rows = retriever.dense_many(['What?'], 2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]), 1)
        self.assertEqual(rows[0][0]['chunk_id'], 'c1')
        self.assertEqual(rows[0][0]['rank'], 1)
        self.assertAlmostEqual(rows[0][0]['score'], 0.91, places=5)

    def test_all_rankings_computes_rrf_and_requires_bm25(self):
        retriever = research_pipeline.ResearchRetriever.__new__(research_pipeline.ResearchRetriever)
        retriever.config = {'retrieval': {'pool': 2, 'rrf_constant': 60}}
        retriever.metadata = [
            {'chunk_id': 'c0', 'doc_id': 'd0', 'text': 'Alpha general'},
            {'chunk_id': 'c1', 'doc_id': 'd1', 'text': 'Beta overlap'},
            {'chunk_id': 'c2', 'doc_id': 'd2', 'text': 'Gamma overlap'},
        ]
        retriever.bm25 = None
        with patch.object(retriever, 'dense_many', return_value=[[
            {**retriever.metadata[0], 'rank': 1, 'score': 0.9},
            {**retriever.metadata[1], 'rank': 2, 'score': 0.8},
        ]]):
            with self.assertRaisesRegex(ValueError, 'Sparse ranking'):
                retriever.all_rankings('overlap')

            retriever.bm25 = Mock()
            retriever.bm25.get_scores.return_value = np.array([0.0, 2.5, 3.0])
            rankings = retriever.all_rankings('overlap', pool=2)

        self.assertEqual([r['chunk_id'] for r in rankings['bm25']], ['c2', 'c1'])
        # c1 wins (1/62 + 1/62); c0 and c2 tie at 1/61 so lexical chunk_id tie-break puts c0 before c2.
        self.assertEqual([r['chunk_id'] for r in rankings['hybrid']], ['c1', 'c0'])
        self.assertAlmostEqual(rankings['hybrid'][0]['score'], 1 / 62 + 1 / 62)
        self.assertAlmostEqual(rankings['hybrid'][1]['score'], 1 / 61)

    def test_legacy_retrieve_all_fuses_dense_and_bm25_with_tie_break(self):
        rag = Mock()
        rag.metadata = [
            {'chunk_id': 'a', 'doc_id': 'd1', 'text': 'first text'},
            {'chunk_id': 'b', 'doc_id': 'd2', 'text': 'second text'},
            {'chunk_id': 'c', 'doc_id': 'd3', 'text': 'third text'},
        ]
        rag.retrieve.return_value = [{**rag.metadata[0], 'score': 0.9}, {**rag.metadata[1], 'score': 0.8}]
        bm25 = Mock()
        bm25.get_scores.return_value = np.array([0.0, 5.0, 4.0])
        res = legacy_evaluate.retrieve_all(rag, bm25, 'second', pool=2)
        self.assertEqual([p['chunk_id'] for p in res['bm25']], ['b', 'c'])
        self.assertEqual(res['hybrid_rrf'][0]['chunk_id'], 'b')

    def test_rerank_edge_cases_and_passage_text(self):
        self.assertEqual(research_ablation.rerank([], []), [])
        self.assertEqual(research_ablation.passage_text({'title': 'T', 'text': 'Body'}), 'T\nBody')
        ranking = [
            {'chunk_id': 'a', 'rank': 1, 'score': 0.9},
            {'chunk_id': 'b', 'rank': 2, 'score': 0.8},
            {'chunk_id': 'c', 'rank': 3, 'score': 0.7},
        ]
        reranked = research_ablation.rerank(ranking, [-1.5, -0.2, -0.2])
        self.assertEqual([p['chunk_id'] for p in reranked], ['b', 'c', 'a'])
        self.assertEqual([p['dense_rank'] for p in reranked], [2, 3, 1])
        self.assertEqual([p['dense_score'] for p in reranked], [0.8, 0.7, 0.9])
        self.assertTrue(all(isinstance(p['score'], float) for p in reranked))

    def test_build_training_context_covers_retrieved_fallback_and_rejected(self):
        tokenizer = _OffsetTokenizer()
        row = {'question': 'Capital?', 'answer': 'Paris'}
        gold = {'chunk_id': 'gold', 'title': 'France', 'text': 'Paris is the capital.'}
        d1 = {'chunk_id': 'd1', 'title': 'Other1', 'text': 'London is in England.'}
        d2 = {'chunk_id': 'd2', 'title': 'Other2', 'text': 'Berlin is in Germany.'}

        # 1. Retrieved top-2 already shows answer.
        passages, kind = research_train_retrieved.build_training_context(
            tokenizer, row, [gold, d1], gold, 512, random.Random(42), top_n=2
        )
        self.assertEqual(kind, 'retrieved')
        self.assertEqual([p['chunk_id'] for p in passages], ['gold', 'd1'])

        # 2. Retrieved misses answer -> falls back to gold + best non-gold distractor.
        passages, kind = research_train_retrieved.build_training_context(
            tokenizer, row, [d1, d2, gold], gold, 512, random.Random(42), top_n=2
        )
        self.assertEqual(kind, 'gold_plus_distractor')
        self.assertEqual({p['chunk_id'] for p in passages}, {'gold', 'd1'})

        # 3. Token budget too tight -> rejected.
        passages, kind = research_train_retrieved.build_training_context(
            tokenizer, row, [d1, d2], gold, 10, random.Random(42), top_n=2
        )
        self.assertIsNone(passages)
        self.assertEqual(kind, 'rejected')


if __name__ == '__main__':
    unittest.main()
