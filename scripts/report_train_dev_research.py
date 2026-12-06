"""Build a checked, chart-ready analysis snapshot for the train/dev-only protocol.

python -m scripts.report_train_dev_research --refresh

Scores are fractions, not percentages. Incomplete runs remain explicitly pending.
No inference, training, label annotation, or modification of source runs occurs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.metrics import score_answer
from ragqa.paths import PROJECT_ROOT


POLICIES = ('official', 'canonical')
METRICS = ('em', 'f1')
VERSION = 'research_train_dev_v2'
RUN_PATHS = {'dev': f'results/{VERSION}_dev', 'test': f'results/{VERSION}_test',
             'improvements_rag': f'results/{VERSION}_improvements_test_rag',
             'improvements_rag_retrieved': f'results/{VERSION}_improvements_test_rag_retrieved'}


class Evidence:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def read(self, path, lines=False):
        content = path.read_bytes()
        self.hashes[path.relative_to(self.root).as_posix()] = hashlib.sha256(content).hexdigest()
        if path.suffix == '.gz':
            content = gzip.decompress(content)
        text = content.decode('utf8')
        return [json.loads(line) for line in text.splitlines() if line.strip()] if lines else json.loads(text)


def average_scores(rows):
    if not rows:
        return {}
    names = set(rows[0]['systems'])
    if any(set(row['systems']) != names for row in rows):
        raise ValueError('Prediction rows have different system arms')
    return {arm: {policy: {metric: sum(row['systems'][arm]['scores'][policy][metric]
        for row in rows) / len(rows) for metric in METRICS} for policy in POLICIES} for arm in sorted(names)}


def coverage_groups(rows, documents):
    groups = {name: [] for name in ('all', 'any_source', 'all_sources', 'no_source', 'partial_sources')}
    for row in rows:
        refs = set(row['record']['gold_doc_ids'])
        present = refs & documents
        groups['all'].append(row)
        groups['any_source' if present else 'no_source'].append(row)
        if refs and present == refs:
            groups['all_sources'].append(row)
        elif present:
            groups['partial_sources'].append(row)
    return {name: {'n': len(values), 'qa': average_scores(values)} for name, values in groups.items()}


def latency_summary(rows):
    systems = {}
    names = sorted({name for row in rows for name in row['systems']})
    for name in names:
        values, missing, invalid = [], 0, 0
        for row in rows:
            value = row['systems'].get(name, {}).get('latency_ms')
            if value is None:
                missing += 1
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                invalid += 1
            else:
                values.append(value)
        systems[name] = {'status': ('complete' if len(values) == len(rows) else 'partial') if values else 'missing',
            'n': len(values), 'n_total': len(rows), 'missing_n': missing, 'invalid_n': invalid,
            'mean_ms': float(np.mean(values)) if values else None,
            'median_ms': float(np.median(values)) if values else None,
            'p95_ms': float(np.quantile(values, .95, method='linear')) if values else None,
            'scope': ('ResearchExtractor.answer: visible-passage preprocessing, QA tokenization, DistilBERT forward passes and span selection.'
                      if name == 'retrieval_only' else
                      'ResearchGenerator.answer: context assembly/tokenization, input device transfer, T5 generation and answer decoding.')}
    return {'unit': 'milliseconds', 'source_field': 'systems/arms.<name>.latency_ms',
        'includes_retrieval': False, 'includes_reranking': False, 'includes_model_loading': False,
        'timing_method': 'Saved time.perf_counter wall-clock duration of answer wrapper, rounded to0.01ms; p95 uses linear interpolation.',
        'scope_source': 'experiments/research_pipeline.py ResearchGenerator.answer and ResearchExtractor.answer; evaluator computes retrieval/reranking before calling answer.',
        'limitations': 'Answer-stage timing only, not end-to-end latency. No warm-up samples removed; execution order and cold-start effects may influence times. Not a separately controlled latency benchmark.',
        'systems': systems}


def paired(candidate, baseline, seed=42, resamples=2000):
    candidate, baseline = np.asarray(candidate, dtype=float), np.asarray(baseline, dtype=float)
    if candidate.ndim != 1 or candidate.shape != baseline.shape or not candidate.size:
        raise ValueError('Paired scores require equal nonempty one-dimensional arrays')
    difference = candidate - baseline
    if not np.isfinite(difference).all():
        raise ValueError('Nonfinite paired score')
    rng = np.random.default_rng(seed)
    samples = difference[rng.integers(0, len(difference), size=(resamples, len(difference)))].mean(axis=1)
    return {'n': len(difference), 'candidate': float(candidate.mean()), 'baseline': float(baseline.mean()),
            'delta': float(difference.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'wins': int((difference > 0).sum()), 'losses': int((difference < 0).sum()),
            'ties': int((difference == 0).sum()), 'seed': seed, 'resamples': resamples, 'unit': 'question'}


def compare(rows_a, arm_a, rows_b, arm_b):
    a = {r['record']['id']: r for r in rows_a}
    b = {r['record']['id']: r for r in rows_b}
    if not a or a.keys() != b.keys() or len(a) != len(rows_a) or len(b) != len(rows_b):
        raise ValueError('Comparison requires exactly the same unique question IDs')
    ids = sorted(a)
    if any(a[key]['record'] != b[key]['record'] for key in ids):
        raise ValueError('Compared runs have different question/reference records')
    return {policy: {metric: paired(
        [a[key]['systems'][arm_a]['scores'][policy][metric] for key in ids],
        [b[key]['systems'][arm_b]['scores'][policy][metric] for key in ids])
        for metric in METRICS} for policy in POLICIES}


def checked_rows(raw, references):
    rows = []
    for row in raw:
        record = row.get('record', references.get(row.get('id')))
        if record is None or record != references.get(record['id']):
            raise ValueError('Prediction question or labels differ from frozen QA')
        systems = row.get('systems', row.get('arms'))
        if not systems:
            raise ValueError('Prediction has no system output')
        for arm, result in systems.items():
            for policy in POLICIES:
                actual = score_answer(result['answer'], record, policy)
                for metric in METRICS:
                    if not math.isclose(actual[metric], result['scores'][policy][metric], abs_tol=1e-12, rel_tol=0):
                        raise ValueError(f'Prediction score mismatch: {record["id"]}/{arm}/{policy}/{metric}')
        rows.append({**row, 'record': record, 'systems': systems})
    if len({r['record']['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate prediction question IDs')
    return rows


def load_run(evidence, relative, references, documents, dataset_hash, expected_split):
    path = evidence.root / relative
    if not (path / 'manifest.json').exists():
        return {'status': 'pending', 'path': relative, 'reason': 'Run manifest not available'}, []
    manifest = evidence.read(path / 'manifest.json')
    result = {'status': manifest['status'], 'path': relative, 'split': manifest.get('split')}
    if manifest['status'] != 'complete':
        return {**result, 'reason': manifest.get('error', 'Run not complete; no partial metrics reported')}, []
    if manifest.get('dataset_sha256') != dataset_hash or manifest.get('split') != expected_split:
        raise ValueError(f'Run dataset/split mismatch: {relative}')
    metrics = evidence.read(path / 'metrics.json')
    raw = evidence.read(path / 'predictions.jsonl.gz', lines=True)
    if evidence.hashes[f'{relative}/predictions.jsonl.gz'] != manifest.get('predictions_sha256'):
        raise ValueError(f'Prediction checksum mismatch: {relative}')
    rows = checked_rows(raw, references)
    if len(rows) != manifest['n'] or len(rows) != metrics['n'] or {r['record']['id'] for r in rows} != references.keys():
        raise ValueError(f'Incomplete or unexpected QA coverage: {relative}')
    qa = average_scores(rows)
    if qa.keys() != metrics['qa'].keys():
        raise ValueError(f'Aggregate system mismatch: {relative}')
    for arm in qa:
        for policy in POLICIES:
            for metric in METRICS:
                if not math.isclose(qa[arm][policy][metric], metrics['qa'][arm][policy][metric], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f'Aggregate score mismatch: {relative}/{arm}/{policy}/{metric}')
    return {**result, 'n': len(rows), 'qa': qa, 'retrieval': metrics.get('retrieval', {}),
            'errors': metrics.get('error_breakdown', {}), 'context': metrics.get('context', {}),
            'latency': latency_summary(rows),
            'coverage_groups': coverage_groups(rows, documents),
            'validation': {'prediction_hash': True, 'all_answers_rescored': True, 'aggregate_qa_matches': True,
                           'all_frozen_qa_present': True},
            'model_hashes': {k: v for k, v in manifest.items() if k.endswith('model_sha256')}}, rows


def training_run(evidence, system, dataset_hash):
    relative = f'checkpoints/{VERSION}/{system}'
    path = evidence.root / relative
    if not (path / 'manifest.json').exists():
        return {'status': 'pending', 'path': relative}
    manifest = evidence.read(path / 'manifest.json')
    if manifest['dataset_manifest_sha256'] != dataset_hash:
        raise ValueError(f'Training dataset mismatch: {system}')
    result = {'status': manifest['status'], 'path': relative, 'train_n': len(manifest['train_ids']),
              'dev_n': len(manifest['dev_ids']), 'token_budget_rejected_ids': manifest.get('token_budget_rejected_ids', []),
              'precision': manifest.get('precision'), 'device': manifest.get('device'),
              'hyperparameters': manifest['config']['training']}
    if manifest['status'] != 'complete':
        return result
    state = evidence.read(path / 'trainer_state.json')
    logs = state['log_history']
    dev = [{k: row[k] for k in ('epoch', 'step', 'eval_loss') if k in row} for row in logs if 'eval_loss' in row]
    train = [{k: row[k] for k in ('epoch', 'step', 'loss', 'learning_rate') if k in row} for row in logs if 'loss' in row]
    best = min(dev, key=lambda row: row['eval_loss']) if dev else {}
    if not dev or not math.isclose(best['eval_loss'], manifest['best_validation_loss'], abs_tol=1e-10):
        raise ValueError(f'Best dev checkpoint evidence mismatch: {system}')
    return {**result, 'dev_loss_curve': dev, 'training_loss_curve': train,
            'best_epoch': best.get('epoch'), 'best_step': best.get('step'),
            **{k: manifest.get(k) for k in ('best_validation_loss', 'optimizer_steps', 'elapsed_seconds',
                                            'model_sha256', 'training_metrics', 'peak_gpu_allocated_bytes')}}


def representative_cases(rows, documents, per_category=2):
    selected, counts = [], Counter()
    for row in rows:
        record, systems = row['record'], row['systems']
        dense = systems['rag_full']
        categories = [row.get('errors', {}).get('rag_full', {}).get('official', 'unclassified')]
        if dense['scores']['official']['em'] != dense['scores']['canonical']['em']:
            categories.append('official_canonical_disagreement')
        if 'rag_hybrid' in systems:
            delta = systems['rag_hybrid']['scores']['official']['em'] - dense['scores']['official']['em']
            if delta:
                categories.append('hybrid_rescue' if delta > 0 else 'hybrid_regression')
        for category in categories:
            if counts[category] >= per_category:
                continue
            counts[category] += 1
            selected.append({'category': category, 'id': record['id'], 'question': record['question'],
                'canonical_answer': record['answer'], 'official_aliases': record['official_answer_aliases'],
                'source_reference_present': bool(set(record['gold_doc_ids']) & documents),
                'answers': {k: v['answer'] for k, v in systems.items()},
                'scores': {k: v['scores'] for k, v in systems.items()},
                'dense_context_used': dense.get('context_used', ''),
                'dense_used_passages': dense.get('used_passages', [])})
    return {'selection': 'First two per available lexical error class / disagreement / Hybrid direction in frozen QA order; illustrative, not a random sample.',
            'interpretation': 'Error classes are lexical proxies, not human semantic judgments.', 'cases': selected}


def build_analysis(root):
    evidence = Evidence(root)
    dataset_path = root / f'data/{VERSION}/manifest.json'
    dataset = evidence.read(dataset_path)
    if dataset['status'] != 'complete':
        raise ValueError('Dataset is not complete')
    dataset_hash = evidence.hashes[f'data/{VERSION}/manifest.json']
    audit = evidence.read(root / f'data/{VERSION}/corpus_audit.json')
    docs = evidence.read(root / f'data/{VERSION}/documents.jsonl', lines=True)
    documents = {d['doc_id'] for d in docs}
    qa = {split: {r['id']: r for r in evidence.read(root / f'data/{VERSION}/{split}_qa.jsonl', lines=True)}
          for split in ('dev', 'test')}
    for name in ('corpus_audit.json', 'documents.jsonl', 'dev_qa.jsonl', 'test_qa.jsonl'):
        if evidence.hashes[f'data/{VERSION}/{name}'] != dataset['output_sha256'][name]:
            raise ValueError(f'Dataset evidence checksum mismatch: {name}')
    runs, rows = {}, {}
    for name, path in RUN_PATHS.items():
        split = 'dev' if name == 'dev' else 'test'
        runs[name], rows[name] = load_run(evidence, path, qa[split], documents, dataset_hash, split)
    training = {system: training_run(evidence, system, dataset_hash) for system in ('closed_book', 'rag', 'rag_retrieved')}
    comparisons = {'dense_minus_extractive': {'status': 'pending'}, 'improvement_arms': {'status': 'pending'},
                   'historical_vs_current': {'status': 'pending'}}
    if rows['test']:
        comparisons['dense_minus_extractive'] = {'status': 'complete',
            'scores': compare(rows['test'], 'rag_full', rows['test'], 'retrieval_only')}
    if rows['improvements_rag'] and rows['improvements_rag_retrieved']:
        arm_spec = {'dense_original_t5': ('improvements_rag', 'dense_top2_512'),
                    'rerank_original_t5': ('improvements_rag', 'rerank_top2_512'),
                    'dense_retrieved_t5': ('improvements_rag_retrieved', 'dense_top2_512'),
                    'rerank_retrieved_t5': ('improvements_rag_retrieved', 'rerank_top2_512')}
        comparisons['improvement_arms'] = {'status': 'complete', 'arms': {
            label: {'run': run, 'arm': arm, 'qa': runs[run]['qa'][arm],
                    'latency': runs[run]['latency']['systems'][arm],
                    'versus_dense_original': compare(rows[run], arm, rows['improvements_rag'], 'dense_top2_512')}
            for label, (run, arm) in arm_spec.items()}}
    old_path = root / 'data/research_v1/manifest.json'
    if rows['test'] and old_path.exists():
        old = evidence.read(old_path)
        old_refs = {r['id']: r for r in evidence.read(root / 'data/research_v1/test_qa.jsonl', lines=True)}
        old_docs = {d['doc_id'] for d in evidence.read(root / 'data/research_v1/documents.jsonl', lines=True)}
        history, old_rows = load_run(evidence, 'results/research_v1_test', old_refs, old_docs,
                                     evidence.hashes['data/research_v1/manifest.json'], 'test')
        if old_rows:
            if old_refs != qa['test']:
                raise ValueError('Historical and current test question/reference records differ')
            comparisons['historical_vs_current'] = {'status': 'complete',
                'interpretation': 'Different corpus protocols and potentially different selected checkpoints. Descriptive comparison, not a controlled model-improvement estimate. Test questions were previously inspected.',
                'historical_counts': old['counts'], 'historical_qa': history['qa'], 'current_qa': runs['test']['qa'],
                'delta_current_minus_historical': {arm: {p: {m: runs['test']['qa'][arm][p][m] - history['qa'][arm][p][m]
                    for m in METRICS} for p in POLICIES} for arm in runs['test']['qa']}}
    complete = all(r['status'] == 'complete' for r in [*runs.values(), *training.values()])
    return {'status': 'complete' if complete else 'partial', 'generated_at': datetime.now(timezone.utc).isoformat(),
        'version': VERSION, 'units': {'scores': 'fraction [0,1]; multiply by100 for percent',
            'differences': 'fraction; multiply by100 for percentage points', 'loss': 'cross entropy'},
        'dataset': {'manifest_sha256': dataset_hash, 'counts': dataset['counts'], 'corpus_policy': dataset['corpus_policy'],
                    'source_document_coverage': audit['source_document_coverage'], 'corpus_change': audit['counts']},
        'training': training, 'runs': runs, 'comparisons': comparisons,
        'representative_cases': representative_cases(rows['test'], documents) if rows['test'] else {'status': 'pending', 'cases': []},
        'limitations': ['Existing inspected test reused; no claim of a fresh blind test.',
            'Source-document coverage is not semantic answerability; coverage subgroups are descriptive and overlap.',
            'Bootstrap covers question sampling, not variation across training seeds.',
            'No new faithfulness/citation annotations computed by this analyzer; old annotations do not transfer to changed outputs.',
            'Answer metrics recomputed from predictions; retrieval/error summaries copied from the checked run and remain lexical/provenance proxies.'],
        'provenance': {'input_sha256': evidence.hashes, 'analysis_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / f'results/{VERSION}_analysis.json')
    parser.add_argument('--refresh', action='store_true', help='Replace only the derived analysis snapshot')
    args = parser.parse_args()
    if args.output.exists() and not args.refresh:
        raise FileExistsError('Analysis exists; pass --refresh to regenerate this derived snapshot')
    result = build_analysis(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    temporary.replace(args.output)
    print(json.dumps({'status': result['status'], 'output': str(args.output),
        'runs': {k: v['status'] for k, v in result['runs'].items()},
        'training': {k: v['status'] for k, v in result['training'].items()}}, indent=2))


if __name__ == '__main__':
    main()
