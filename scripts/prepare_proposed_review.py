"""Blinded faithfulness/citation sheet for the proposed model on the same 50 test QA as research_v1.

Each sampled question gets two rows in seeded random order: the paper-style Dense RAG answer (rag_full)
and the proposed model answer (rerank + retrieved-context T5). The key maps rows to systems with payload
hashes, exactly like experiments.research_evaluate.export_review, so scripts.summarize_research_review
and scripts.merge_review_labels work unchanged.

    python -m scripts.prepare_proposed_review
"""
import csv
import gzip
import hashlib
import json
import random
from pathlib import Path

from experiments.research_data import json_write
from ragqa.paths import RESULTS_DIR

OUT = RESULTS_DIR / 'research_v1_improvements_test_rag_retrieved' / 'review'
FIELDS = ('review_id', 'question', 'prediction', 'context_used', 'source_chunk_ids', 'faithfulness',
          'citation_labels_json', 'rationale', 'reviewer_id', 'reviewer_kind')


def rows_by_id(path, pick):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        rows = map(json.loads, filter(str.strip, stream))
        return {(r['id'] if 'id' in r else r['record']['id']): pick(r) for r in rows}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    key_v1 = json.loads((RESULTS_DIR / 'research_v1_test' / 'review_key.json').read_text(encoding='utf8'))
    ids, seed = key_v1['selected_question_ids'], key_v1['seed']
    dense = rows_by_id(RESULTS_DIR / 'research_v1_test' / 'predictions.jsonl.gz',
                       lambda r: {'question': r['record']['question'], **r['systems']['rag_full']})
    proposed = rows_by_id(RESULTS_DIR / 'research_v1_improvements_test_rag_retrieved' / 'predictions.jsonl.gz',
                          lambda r: {'question': r['question'], **r['arms']['rerank_top2_512']})
    randomizer = random.Random(seed + 2)
    items, mapping = [], []
    for qid in ids:
        arms = [('rag_full', dense[qid]), ('proposed', proposed[qid])]
        assert arms[0][1]['question'] == arms[1][1]['question']
        randomizer.shuffle(arms)
        for system, output in arms:
            review_id = f'review_{len(items) + 1:03d}'
            item = {'review_id': review_id, 'question': output['question'], 'prediction': output['answer'],
                    'context_used': output['context_used'],
                    'source_chunk_ids': ';'.join(p['chunk_id'] for p in output['used_passages']),
                    'faithfulness': '', 'citation_labels_json': '', 'rationale': '', 'reviewer_id': '', 'reviewer_kind': ''}
            items.append(item)
            immutable = {f: item[f] for f in ('question', 'prediction', 'context_used', 'source_chunk_ids')}
            mapping.append({'review_id': review_id, 'question_id': qid, 'system': system,
                            'payload_sha256': hashlib.sha256(json.dumps(immutable, sort_keys=True, ensure_ascii=False).encode('utf8')).hexdigest()})
    OUT.mkdir(parents=True)
    for name, fill in (('human_review_blinded.csv', {}), ('human_review_author.csv', {'reviewer_id': 'author_1', 'reviewer_kind': 'human_author'})):
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader()
            writer.writerows({**i, **fill} for i in items)
    json_write(OUT / 'review_key.json', {'seed': seed, 'order_seed': seed + 2, 'selected_question_ids': ids, 'mapping': mapping,
                                         'source': 'Same 50 QA as results/research_v1_test/review_key.json'})
    print(f'{len(items)} rows -> {OUT}')


if __name__ == '__main__':
    main()
