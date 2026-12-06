"""Rebuild a train/dev-only corpus from frozen sources without changing held-out QA.

python -m scripts.build_train_dev_corpus

Passage vectors are copied by immutable chunk ID from the original flat index.
MiniLM is frozen, so unchanged passage text has the same encoded representation.
No answer, alias, or source-document association from test selects corpus pages.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from experiments.research_artifacts import records_sha256, source_snapshot
from experiments.research_data import build_records, json_write
from experiments.verify_dataset import digest, read_jsonl, write_jsonl
from ragqa.paths import DATA_DIR, PROJECT_ROOT, resolve_project_path


QA_FILES = ('train_qa.jsonl', 'dev_qa.jsonl', 'test_qa.jsonl',
            'training_accepted.jsonl', 'training_rejected.jsonl')


def source_splits(source_dir, config):
    validation = read_jsonl(source_dir / 'source_validation.jsonl')
    validation.sort(key=lambda row: hashlib.sha256(
        f"{config['seed']}:{row['question_id']}".encode()).hexdigest())
    count = config['dataset']['dev']
    return {'train': read_jsonl(source_dir / 'source_train.jsonl'),
            'dev': validation[:count], 'test': validation[count:]}


def reference_coverage(records, document_ids):
    counts = [len(set(row['gold_doc_ids']) & document_ids) for row in records]
    return {'questions': len(records), 'any_source_document_present': sum(n > 0 for n in counts),
            'all_source_documents_present': sum(
                bool(row['gold_doc_ids']) and n == len(set(row['gold_doc_ids']))
                for row, n in zip(records, counts)),
            'no_source_document_present': sum(n == 0 for n in counts)}


def copy_vectors(source_index, old_chunks, new_chunks):
    import faiss
    import numpy as np
    if source_index.ntotal != len(old_chunks) or source_index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError('Source index and metadata are incompatible')
    old_positions = {row['chunk_id']: i for i, row in enumerate(old_chunks)}
    if len(old_positions) != len(old_chunks):
        raise ValueError('Duplicate source chunk IDs')
    positions = [old_positions[row['chunk_id']] for row in new_chunks]
    if any(old_chunks[i]['text'] != row['text'] for row, i in zip(new_chunks, positions)):
        raise ValueError('Chunk text changed; vectors cannot be reused')
    all_vectors = source_index.reconstruct_n(0, source_index.ntotal)
    vectors = np.ascontiguousarray(all_vectors[positions], dtype='float32')
    rebuilt = faiss.IndexFlatIP(source_index.d)
    rebuilt.add(vectors)
    if not np.array_equal(rebuilt.reconstruct_n(0, rebuilt.ntotal), vectors):
        raise ValueError('Rebuilt vectors differ from source vectors')
    return rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DATA_DIR / 'research_v1')
    parser.add_argument('--output', type=Path, default=DATA_DIR / 'research_train_dev_v2')
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs/research_train_dev_v2.json')
    parser.add_argument('--audit', type=Path, default=PROJECT_ROOT / 'results/research_train_dev_corpus_audit.json')
    args = parser.parse_args()
    source_dir, out = resolve_project_path(args.source), resolve_project_path(args.output)
    config_path, audit_path = resolve_project_path(args.config), resolve_project_path(args.audit)
    if out.exists() or audit_path.exists():
        raise FileExistsError('Preserving existing dataset/audit; choose new output paths')
    original_path = source_dir / 'manifest.json'
    original = json.loads(original_path.read_text(encoding='utf8'))
    if original['status'] != 'complete':
        raise ValueError('Source dataset is not complete')
    for name, expected in original['output_sha256'].items():
        if digest(source_dir / name) != expected:
            raise ValueError(f'Frozen source checksum mismatch: {name}')
    config = json.loads(config_path.read_text(encoding='utf8'))
    comparison = deepcopy(config)
    comparison['version'] = original['config']['version']
    if comparison['dataset'].pop('corpus_splits') != ['train', 'dev']:
        raise ValueError('This builder requires corpus_splits=[train, dev]')
    if comparison != original['config']:
        raise ValueError('Only version and corpus_splits may differ from the frozen source')
    data = config['dataset']
    sources = source_splits(source_dir, config)
    docs, chunks, splits, accepted, rejected = build_records(
        sources, data['chunk_words'], data['overlap_words'], data['max_chunks'], data['corpus_splits'])
    records = {f'{name}_qa.jsonl': rows for name, rows in splits.items()}
    records.update({'training_accepted.jsonl': accepted, 'training_rejected.jsonl': rejected})
    for name, rows in records.items():
        if rows != read_jsonl(source_dir / name):
            raise ValueError(f'Corpus change unexpectedly changed QA or train positives: {name}')
    doc_ids = {doc['doc_id'] for doc in docs}
    allowed = {doc_id for split in ('train', 'dev') for row in splits[split] for doc_id in row['gold_doc_ids']}
    if doc_ids != allowed or any(not set(c['source_doc_ids']) <= allowed for c in chunks):
        raise ValueError('Corpus contains invalid document provenance')
    old_chunks = read_jsonl(source_dir / 'chunk_metadata.jsonl')
    import faiss
    index = copy_vectors(faiss.read_index(str(source_dir / 'faiss.index')), old_chunks, chunks)
    out.mkdir(parents=True)
    manifest = {'status': 'building', 'created_at': datetime.now(timezone.utc).isoformat(),
        'version': config['version'], 'config': config, 'config_sha256': digest(config_path),
        'selection': original['selection'],
        'corpus_policy': 'Only supplied entity pages associated with train and dev QA; no test pages added. All test QA and references retained for evaluation.',
        'models': original['models'], 'training_positive_rule': original['training_positive_rule'],
        'exact_question_overlap': 0, 'embedding_dimension': index.d,
        'embedding_max_tokens': original['embedding_max_tokens'],
        'provenance': {'source_version': original['version'], 'source_manifest_sha256': digest(original_path),
            'source_output_sha256': original['output_sha256'],
            'raw_sources': 'Frozen source_train.jsonl and source_validation.jsonl from source dataset',
            'vector_reuse': 'Exact frozen MiniLM vectors copied by unchanged chunk ID/text into a new IndexFlatIP; no embedding training.',
            'test_status': 'Reevaluation of an already inspected test split, not a fresh held-out benchmark.'},
        'builder_sha256': digest(Path(__file__)),
        'record_builder_sha256': digest(PROJECT_ROOT / 'experiments/research_data.py')}
    json_write(out / 'manifest.json', manifest)
    try:
        write_jsonl(out / 'documents.jsonl', docs)
        write_jsonl(out / 'chunk_metadata.jsonl', chunks)
        for name in QA_FILES:
            shutil.copyfile(source_dir / name, out / name)
        faiss.write_index(index, str(out / 'faiss.index'))
        audit = {'status': 'pass', 'version': config['version'],
            'source_manifest_sha256': digest(original_path),
            'counts': {'documents_before': original['counts']['documents'], 'documents_after': len(docs),
                'documents_removed': original['counts']['documents'] - len(docs),
                'chunks_before': len(old_chunks), 'chunks_after': len(chunks), 'chunks_removed': len(old_chunks) - len(chunks),
                'train': len(splits['train']), 'dev': len(splits['dev']), 'test': len(splits['test']),
                'training_accepted': len(accepted), 'training_rejected': len(rejected)},
            'checks': {'all_qa_and_train_positives_unchanged': True, 'only_train_dev_corpus_provenance': True,
                'all_index_vectors_identical_to_frozen_source': True, 'test_questions_not_dropped': True},
            'source_document_coverage': {name: reference_coverage(rows, doc_ids) for name, rows in splits.items()},
            'coverage_interpretation': 'Source-document coverage only. Missing reference pages do not prove the answer absent from other corpus pages; lexical occurrence does not establish semantic support.',
            'source_qa_sha256_unchanged': {name: digest(out / name) == original['output_sha256'][name] for name in QA_FILES}}
        json_write(out / 'corpus_audit.json', audit)
        manifest.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat(),
            counts={'documents': len(docs), 'chunks': len(chunks), **{k: len(v) for k, v in splits.items()},
                    'training_accepted': len(accepted), 'training_rejected': len(rejected)},
            source_snapshot_sha256=source_snapshot(out / 'source_snapshot.zip'))
        manifest['output_sha256'] = {p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != 'manifest.json'}
        manifest['records_sha256'] = {name: records_sha256(rows) for name, rows in
            {**records, 'documents.jsonl': docs, 'chunk_metadata.jsonl': chunks}.items()}
        json_write(out / 'manifest.json', manifest)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        json_write(audit_path, {**audit, 'dataset_manifest_sha256': digest(out / 'manifest.json')})
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        json_write(out / 'manifest.json', manifest)
        raise


if __name__ == '__main__':
    main()
