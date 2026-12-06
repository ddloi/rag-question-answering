"""Measure online (per-question) latency of each component on the test questions.

Times are wall-clock per question on the local GPU, batch size 1, after one warm-up question, so they
reflect the interactive demo setting rather than throughput.

    python -m scripts.benchmark_latency --samples 100 --output results/research_v1_latency.json
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from experiments.research_ablation import RERANKER, passage_text, rerank
from experiments.research_data import json_write
from experiments.research_pipeline import ResearchExtractor, ResearchGenerator, ResearchRetriever, dataset_manifest
from experiments.verify_dataset import read_jsonl
from ragqa.paths import DATA_DIR, PROJECT_ROOT


def timed(fn, *args):
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - start)


def summary(values):
    values = sorted(values)
    return {'mean_ms': statistics.fmean(values), 'median_ms': statistics.median(values),
            'p90_ms': values[int(.9 * (len(values) - 1))], 'n': len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    from sentence_transformers import CrossEncoder
    data = DATA_DIR / 'research_v1'
    config = dataset_manifest(data)['config']
    models = PROJECT_ROOT / 'checkpoints' / 'research_v1'
    retriever = ResearchRetriever(data, device='cuda' if torch.cuda.is_available() else 'cpu')
    reranker = CrossEncoder(str(PROJECT_ROOT / RERANKER['local_dir']), device=retriever.encoder.device, max_length=512)
    closed = ResearchGenerator(models / 'closed_book/model', config['generation'])
    rag_v1 = ResearchGenerator(models / 'rag/model', config['generation'])
    rag_new = ResearchGenerator(models / 'rag_retrieved/model', config['generation'])
    extractor = ResearchExtractor(dataset_manifest(data)['models']['extractive'])
    pool, top_n = config['retrieval']['pool'], config['retrieval']['context_top_n']
    questions = [r['question'] for r in read_jsonl(data / 'test_qa.jsonl')][:args.samples + 1]
    t = {k: [] for k in ('dense_retrieval', 'bm25_and_rrf', 'rerank_30', 't5_closed_book', 'distilbert_top3',
                         't5_rag_v1_top2', 't5_rag_new_top2')}
    for i, q in enumerate(questions):
        dense, ms_dense = timed(lambda: retriever.dense_many([q], pool)[0])
        rankings, ms_all = timed(retriever.all_rankings, q)          # dense + BM25 + RRF
        scored, ms_rr = timed(lambda: reranker.predict([(q, passage_text(p)) for p in dense], show_progress_bar=False))
        reranked = rerank(dense, [float(x) for x in scored])
        _, ms_cb = timed(closed.answer, q)
        _, ms_ex = timed(extractor.answer, q, dense[:config['retrieval']['top_k']])
        _, ms_v1 = timed(rag_v1.answer, q, dense[:top_n])
        _, ms_new = timed(rag_new.answer, q, reranked[:top_n])
        if i == 0:
            continue  # warm-up
        for key, ms in zip(t, (ms_dense, max(0.0, ms_all - ms_dense), ms_rr, ms_cb, ms_ex, ms_v1, ms_new)):
            t[key].append(ms)
    comp = {k: summary(v) for k, v in t.items()}
    mean = {k: v['mean_ms'] for k, v in comp.items()}
    systems = {
        'baseline_1_closed_book': mean['t5_closed_book'],
        'baseline_2_dense_distilbert': mean['dense_retrieval'] + mean['distilbert_top3'],
        'paper_dense_rag_t5': mean['dense_retrieval'] + mean['t5_rag_v1_top2'],
        'hybrid_rrf_t5': mean['dense_retrieval'] + mean['bm25_and_rrf'] + mean['t5_rag_v1_top2'],
        'proposed_rerank_t5_new': mean['dense_retrieval'] + mean['rerank_30'] + mean['t5_rag_new_top2'],
    }
    result = {'n_questions': args.samples, 'split': 'test', 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
              'python': platform.python_version(), 'torch': torch.__version__, 'components': comp,
              'systems_mean_ms': systems,
              'note': 'Batch size 1, one warm-up question excluded. BM25+RRF time is all_rankings minus dense retrieval.'}
    json_write(args.output, result)
    print(json.dumps({'components_mean_ms': mean, 'systems_mean_ms': systems}, indent=1))


if __name__ == '__main__':
    main()
