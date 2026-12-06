import copy
import unittest

from experiments.research_data import build_records, stable_id
from scripts.build_train_dev_corpus import copy_vectors, reference_coverage
from tests.test_research_data import source


class TrainDevCorpusTests(unittest.TestCase):
    def sources(self):
        return {'train': [source('a', 'Capital of France?', 'Paris', ['Paris is in France.'])],
                'dev': [source('b', 'Capital of England?', 'London', ['London is in England.'])],
                'test': [source('c', 'Capital of Germany?', 'Berlin', ['Berlin is in Germany.', 'Paris is in France.'])]}

    def test_test_references_survive_without_adding_their_pages(self):
        docs, chunks, splits, accepted, rejected = build_records(self.sources(), 20, 4, 100, ('train', 'dev'))
        self.assertEqual(len(docs), 2)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(splits['test']), 1)
        absent = stable_id('doc_', 'Berlin is in Germany.')
        self.assertIn(absent, splits['test'][0]['gold_doc_ids'])
        self.assertNotIn(absent, {d['doc_id'] for d in docs})
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected, [])

    def test_test_question_labels_and_pages_cannot_change_corpus(self):
        original = self.sources()
        modified = copy.deepcopy(original)
        modified['test'] = [source('new', 'Different test question?', 'Different answer', ['Unrelated held-out page.'])]
        before = build_records(original, 20, 4, 100, ('train', 'dev'))
        after = build_records(modified, 20, 4, 100, ('train', 'dev'))
        self.assertEqual(before[:2], after[:2])
        self.assertEqual(before[3:], after[3:])

    def test_shared_chunk_keeps_only_allowed_document_provenance(self):
        rows = self.sources()
        rows['train'][0]['entity_pages']['wiki_context'] = ['Paris France alpha beta']
        rows['test'][0]['entity_pages']['wiki_context'] = ['Paris France gamma delta']
        docs, chunks, _, _, _ = build_records(rows, 2, 0, 100, ('train', 'dev'))
        allowed = {d['doc_id'] for d in docs}
        self.assertTrue(all(set(c['source_doc_ids']) <= allowed for c in chunks))

    def test_legacy_default_still_includes_all_source_pages(self):
        docs, _, _, _, _ = build_records(self.sources(), 20, 4, 100)
        self.assertEqual(len(docs), 3)

    def test_invalid_corpus_split_rejected(self):
        with self.assertRaisesRegex(ValueError, 'corpus_splits'):
            build_records(self.sources(), 20, 4, 100, ('unknown',))

    def test_coverage_counts_missing_references_without_dropping_questions(self):
        records = [{'gold_doc_ids': ['a', 'b']}, {'gold_doc_ids': ['b']}, {'gold_doc_ids': ['c']}]
        self.assertEqual(reference_coverage(records, {'a', 'b'}), {
            'questions': 3, 'any_source_document_present': 2,
            'all_source_documents_present': 2, 'no_source_document_present': 1})

    def test_vectors_follow_new_metadata_order_exactly(self):
        import faiss
        import numpy as np
        vectors = np.array([[1, 0], [0, 1], [.6, .8]], dtype='float32')
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        old = [{'chunk_id': str(i), 'text': f'passage {i}'} for i in range(3)]
        rebuilt = copy_vectors(index, old, [old[2], old[0]])
        np.testing.assert_array_equal(rebuilt.reconstruct_n(0, 2), vectors[[2, 0]])
        _, positions = rebuilt.search(vectors[[0]], 1)
        self.assertEqual(positions[0, 0], 1)

    def test_changed_passage_cannot_reuse_an_old_vector(self):
        import faiss
        import numpy as np
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0]], dtype='float32'))
        old = [{'chunk_id': 'id', 'text': 'original'}]
        with self.assertRaisesRegex(ValueError, 'Chunk text changed'):
            copy_vectors(index, old, [{'chunk_id': 'id', 'text': 'modified'}])


if __name__ == '__main__':
    unittest.main()
