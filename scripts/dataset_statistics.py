"""Describe the research_v1 data and preprocessing outcome for the report (no model inference).

    python -m scripts.dataset_statistics --output results/research_v1_dataset_statistics.json
"""
import argparse
import gzip
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from experiments.research_data import json_write
from experiments.verify_dataset import digest, read_jsonl
from ragqa.paths import DATA_DIR, PROJECT_ROOT, RESULTS_DIR

WH = ('which', 'what', 'who', 'where', 'when', 'how', 'why', 'whose', 'whom')


def describe(values):
    values = sorted(values)
    q = lambda p: values[min(len(values) - 1, int(p * len(values)))]
    return {'n': len(values), 'mean': statistics.fmean(values), 'median': statistics.median(values),
            'p10': q(.10), 'p90': q(.90), 'min': values[0], 'max': values[-1]}


def question_type(question):
    """First wh-word anywhere (TriviaQA often asks 'The X is in which country?'); else imperative/other."""
    words = re.findall(r"[a-z']+", question.lower())
    for word in words:
        if word in WH:
            return word
    return 'no_wh_word'


def answer_kind(answer):
    if re.fullmatch(r'[\d\s,.\-–/]+(st|nd|rd|th|s)?', answer.strip().lower()):
        return 'number_or_year'
    words = answer.split()
    if all(w[:1].isupper() or not w[:1].isalpha() for w in words):
        return 'proper_name'
    return 'common_phrase'


def qa_stats(rows):
    q_words = [len(r['question'].split()) for r in rows]
    a_words = [len(r['answer'].split()) for r in rows]
    return {'n': len(rows), 'question_words': describe(q_words), 'answer_words': describe(a_words),
            'answer_single_word_fraction': sum(n == 1 for n in a_words) / len(rows),
            'answer_at_most_3_words_fraction': sum(n <= 3 for n in a_words) / len(rows),
            'official_aliases': describe([len(r['official_answer_aliases']) for r in rows]),
            'gold_docs_per_question': describe([len(r['gold_doc_ids']) for r in rows]),
            'question_type': dict(Counter(question_type(r['question']) for r in rows).most_common()),
            'answer_kind': dict(Counter(answer_kind(r['answer']) for r in rows).most_common())}


def context_visibility(run_dir, arm='rag_full', method='dense', top_n=2):
    """How much of the selected passages survived T5's 512-token budget in a frozen run."""
    first, second, tokens = [], [], []
    with gzip.open(run_dir / 'predictions.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in filter(str.strip, stream):
            row = json.loads(line)
            selected = row['retrieval'][method][:top_n]
            used = {p['chunk_id']: len(p['text']) for p in row['systems'][arm]['used_passages']}
            fractions = [used.get(p['chunk_id'], 0) / len(p['text']) if p['text'] else 0 for p in selected]
            first.append(fractions[0]); second.append(fractions[1] if len(fractions) > 1 else 0)
            tokens.append(row['systems'][arm]['input_tokens'])
    return {'n': len(first), 'passage_1_fully_visible': sum(f >= .999 for f in first) / len(first),
            'passage_2_fully_visible': sum(f >= .999 for f in second) / len(second),
            'passage_2_visible_fraction': describe(second),
            'input_at_512_budget_fraction': sum(t >= 512 for t in tokens) / len(tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR / 'research_v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from transformers import AutoTokenizer
    data = args.data_dir
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    rag_manifest = json.loads((PROJECT_ROOT / 'checkpoints/research_v1/rag/manifest.json').read_text(encoding='utf8'))
    used_ids = set(rag_manifest['train_ids'])
    train = [r for r in read_jsonl(data / 'training_accepted.jsonl') if r['id'] in used_ids]
    splits = {'train_used': train, 'dev': read_jsonl(data / 'dev_qa.jsonl'), 'test': read_jsonl(data / 'test_qa.jsonl')}
    documents = read_jsonl(data / 'documents.jsonl')
    chunks = read_jsonl(data / 'chunk_metadata.jsonl')
    print('Tokenizing chunks...', flush=True)
    minilm = AutoTokenizer.from_pretrained(manifest['models']['embedding']['name'],
                                           revision=manifest['models']['embedding']['revision'])
    t5 = AutoTokenizer.from_pretrained(PROJECT_ROOT / 'checkpoints/research_v1/rag/model', local_files_only=True)
    texts = [c['text'] for c in chunks]
    minilm_len = [len(ids) for ids in minilm(texts, add_special_tokens=True)['input_ids']]
    t5_len = [len(ids) for ids in t5(texts, add_special_tokens=False)['input_ids']]
    per_doc = Counter(c['doc_id'] for c in chunks)
    rejected = read_jsonl(data / 'training_rejected.jsonl')
    support = {}
    for split in ('dev', 'test'):
        with gzip.open(RESULTS_DIR / f'research_v1_{split}' / 'predictions.jsonl.gz', 'rt', encoding='utf8') as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        support[split] = {p: sum(r['corpus_answer_support'][p] for r in rows) / len(rows) for p in ('official', 'canonical')}
    result = {
        'dataset_manifest_sha256': digest(data / 'manifest.json'),
        'pipeline_counts': {**manifest['counts'], 'train_used_after_token_budget': len(train),
                            'training_rejected_reasons': dict(Counter(r.get('reason', 'unknown') for r in rejected))},
        'qa': {name: qa_stats(rows) for name, rows in splits.items()},
        'documents': {'n': len(documents), 'words': describe([len(d['text'].split()) for d in documents]),
                      'chunks_per_document': describe(list(per_doc.values()))},
        'chunks': {'n': len(chunks), 'words': describe([len(t.split()) for t in texts]),
                   'minilm_tokens': describe(minilm_len),
                   'minilm_truncated_fraction': sum(n > manifest['embedding_max_tokens'] for n in minilm_len) / len(chunks),
                   't5_tokens': describe(t5_len),
                   'source_docs_per_chunk_gt1_fraction': sum(len(c.get('source_doc_ids', [])) > 1 for c in chunks) / len(chunks)},
        'corpus_answer_support': support,
        'test_context_visibility_dense_top2': context_visibility(RESULTS_DIR / 'research_v1_test'),
        'histograms': {'question_words': {k: [len(r['question'].split()) for r in v] for k, v in splits.items()},
                       'answer_words': {k: [len(r['answer'].split()) for r in v] for k, v in splits.items()},
                       'chunk_minilm_tokens': minilm_len, 'chunk_t5_tokens': t5_len},
    }
    json_write(args.output, result)
    summary = {k: v for k, v in result.items() if k != 'histograms'}
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:6000])


if __name__ == '__main__':
    main()
