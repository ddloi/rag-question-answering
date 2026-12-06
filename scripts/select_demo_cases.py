"""Pick the sample questions shown on the demo page and check each one against the saved dev run.

Three questions where all three models are right, then one question for each other case.
Every case is verified on the stored dev predictions (official EM), so the label shown on the page
matches what the frozen models produced. Writes ragqa/demo_cases.json.

    python -m scripts.select_demo_cases
"""
import gzip
import json

from ragqa.paths import PROJECT_ROOT, RESULTS_DIR

DEV_RUN = RESULTS_DIR / 'research_v1_dev' / 'predictions.jsonl.gz'
IMPROVED_RUN = RESULTS_DIR / 'research_v1_ablation_dev_rag_retrieved' / 'predictions.jsonl.gz'
OUT = PROJECT_ROOT / 'ragqa' / 'demo_cases.json'

# (question id, case key, label, rule on (model 1, model 2, model 3, improved) official EM, extra rule on the error type)
CASES = [
    ('qb_8111', 'all_correct', 'Cả ba mô hình đều đúng', lambda m: m[:3] == (1, 1, 1), None),
    ('qb_4391', 'all_correct', 'Cả ba mô hình đều đúng', lambda m: m[:3] == (1, 1, 1), None),
    ('qb_5157', 'all_correct', 'Cả ba mô hình đều đúng', lambda m: m[:3] == (1, 1, 1), None),
    ('qb_4281', 'only_rag', 'Chỉ RAG đúng', lambda m: m[:3] == (0, 0, 1), None),
    ('qb_9568', 'extractive_beats_rag', 'Retrieval-only đúng, RAG sai', lambda m: m[:3] == (0, 1, 0), None),
    ('qb_6762', 'only_generator', 'Chỉ generator không retrieval đúng', lambda m: m[:3] == (1, 0, 0), None),
    ('qb_9451', 'all_wrong', 'Cả ba sai: truy hồi trượt', lambda m: m[:3] == (0, 0, 0), 'retrieval_answer_string_missing'),
    ('qb_4219', 'generation_error', 'RAG sinh sai dù context có đáp án', lambda m: m[2] == 0,
     'generation_wrong_with_answer_string_in_context'),
    ('qb_7781', 'improved_fixes', 'Cải tiến sửa đúng câu RAG sai', lambda m: m[2:] == (0, 1), None),
    ('qb_6515', 'improved_breaks', 'Cải tiến làm sai câu RAG đúng', lambda m: m[2:] == (1, 0), None),
]


def main():
    frozen = {r['record']['id']: r for r in map(json.loads, gzip.open(DEV_RUN, 'rt', encoding='utf8'))}
    improved = {r['id']: r for r in map(json.loads, gzip.open(IMPROVED_RUN, 'rt', encoding='utf8'))}
    cases = []
    for qid, key, label, rule, error in CASES:
        row, arm = frozen[qid], improved[qid]['arms']['rerank_top2_512']
        systems = {name: row['systems'][source] for name, source in
                   (('generator_only', 'generator_only'), ('retrieval_only', 'retrieval_only'), ('rag', 'rag_full'))}
        systems['improved'] = arm
        correct = tuple(systems[k]['scores']['official']['em'] for k in ('generator_only', 'retrieval_only', 'rag', 'improved'))
        if not rule(correct):
            raise ValueError(f'{qid} no longer fits case {key}: {correct}')
        if error and row['errors']['rag_full']['official'] != error:
            raise ValueError(f'{qid} error type changed: {row["errors"]["rag_full"]["official"]}')
        cases.append({'id': qid, 'case': key, 'label': label, 'question': row['record']['question'],
                      'answer': row['record']['answer'],
                      'saved': {k: {'answer': v['answer'], 'correct': bool(v['scores']['official']['em'])}
                                for k, v in systems.items()}})
    OUT.write_text(json.dumps({'source': 'Lần chạy đánh giá trên tập dev (official EM)', 'cases': cases},
                              ensure_ascii=False, indent=1) + '\n', encoding='utf8')
    print(f'wrote {len(cases)} cases to {OUT}')


if __name__ == '__main__':
    main()
