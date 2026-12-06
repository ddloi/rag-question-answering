"""Figures for the revised report (docs/BaoCao/figures), drawn from saved statistics and metrics only.

    python -m scripts.report_figures
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from ragqa.paths import PROJECT_ROOT, RESULTS_DIR

OUT = PROJECT_ROOT / 'docs' / 'BaoCao' / 'figures'
NAVY, TEAL, GREY, LIGHT, ORANGE = '#264D70', '#177E7D', '#9AA5B1', '#F0F4F9', '#C46A21'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def vn(x, digits=2):
    return f'{x:.{digits}f}'.replace('.', ',')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def data_lengths(stats):
    hist = stats['histograms']
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = range(4, 33, 2)
    for name, color, label in (('train_used', NAVY, 'Train 1.865'), ('dev', TEAL, 'Dev 200'), ('test', ORANGE, 'Test 300')):
        values = hist['question_words'][name]
        a.hist(values, bins=bins, weights=[100 / len(values)] * len(values), histtype='step', linewidth=2,
               color=color, label=label)
    a.set_xlabel('Số từ của câu hỏi (nhóm 2 từ)'); a.set_ylabel('Tỷ lệ câu hỏi (%)'); a.legend(frameon=False)
    a.set_title('(a) Độ dài câu hỏi', loc='left', fontsize=11)
    lengths = range(1, 7)
    width = .27
    for k, (name, color, label) in enumerate((('train_used', NAVY, 'Train'), ('dev', TEAL, 'Dev'), ('test', ORANGE, 'Test'))):
        values = hist['answer_words'][name]
        share = [100 * sum(min(v, 6) == n for v in values) / len(values) for n in lengths]
        b.bar([n + (k - 1) * width for n in lengths], share, width=width, color=color, label=label)
    b.set_xticks(list(lengths), ['1', '2', '3', '4', '5', '≥6'])
    b.set_xlabel('Số từ của đáp án chuẩn'); b.set_ylabel('Tỷ lệ câu hỏi (%)'); b.legend(frameon=False)
    b.set_title('(b) Độ dài đáp án', loc='left', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'fig_data_lengths.png'); plt.close(fig)


def question_types(stats):
    labels = {'which': 'Which', 'what': 'What', 'who': 'Who', 'how': 'How', 'where': 'Where', 'when': 'When'}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    keys = list(labels)
    width = .27
    for k, (name, color, label) in enumerate((('train_used', NAVY, 'Train'), ('dev', TEAL, 'Dev'), ('test', ORANGE, 'Test'))):
        qt = stats['qa'][name]['question_type']; n = stats['qa'][name]['n']
        share = [100 * qt.get(key, 0) / n for key in keys] + [100 * sum(v for kk, v in qt.items() if kk not in keys) / n]
        ax.bar([i + (k - 1) * width for i in range(len(keys) + 1)], share, width=width, color=color, label=label)
    ax.set_xticks(range(len(keys) + 1), [labels[k] for k in keys] + ['Khác'])
    ax.set_ylabel('Tỷ lệ câu hỏi (%)'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'fig_question_types.png'); plt.close(fig)


def chunk_tokens(stats):
    hist = stats['histograms']
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = range(150, 460, 8)
    ax.hist([min(v, 450) for v in hist['chunk_minilm_tokens']], bins=bins, color=NAVY, alpha=.75, label='Token MiniLM (embedding)')
    ax.hist([min(v, 450) for v in hist['chunk_t5_tokens']], bins=bins, color=TEAL, alpha=.6, label='Token T5 (generator)')
    ax.axvline(256, color=ORANGE, linestyle='--', linewidth=2)
    ax.annotate('Giới hạn MiniLM 256 token\n= một nửa ngân sách 512 của T5', xy=(256, ax.get_ylim()[1] * .55),
                xytext=(330, ax.get_ylim()[1] * .55), color=ORANGE, fontsize=9.5, va='center',
                arrowprops=dict(arrowstyle='->', color=ORANGE))
    ax.set_xlabel('Số token của một chunk 200 từ (cắt hiển thị ở 450)'); ax.set_ylabel('Số chunk')
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout(); fig.savefig(OUT / 'fig_chunk_tokens.png'); plt.close(fig)


def box(ax, x, y, w, h, text, fill=LIGHT, edge=NAVY, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                linewidth=1.4, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, weight='bold' if bold else 'normal')


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=NAVY, linewidth=1.4))


def offline_online():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(.14, 1); ax.axis('off')
    ax.text(.005, .975, 'OFFLINE = HUẤN LUYỆN  (chuẩn bị dữ liệu, lập chỉ mục, huấn luyện mô hình)', fontsize=11, weight='bold', color=NAVY, va='top')
    ax.text(.005, .585, 'ONLINE = KIỂM THỬ  (người dùng đặt câu hỏi hoặc chạy tập test)', fontsize=11, weight='bold', color=TEAL, va='top')
    ax.plot([0, 1], [.6, .6], color=GREY, linewidth=1, linestyle=':')
    # Offline lane: shared index + training of each generator.
    y, h = .80, .11
    steps = ['TriviaQA\nrc.wikipedia', 'Làm sạch, loại trùng\n3.157 tài liệu', 'Chunking 200 từ\noverlap 40 → 90.667',
             'MiniLM 384 chiều\nFAISS IndexFlatIP', 'BM25 trên chunk\n(cho Hybrid)']
    xs = [.005, .205, .405, .605, .805]
    for x, text in zip(xs, steps):
        box(ax, x, y, .17, h, text)
    for x in xs[:-2]:
        arrow(ax, x + .172, y + h / 2, x + .203, y + h / 2)
    train = [('Mô hình 1: fine-tune\nT5 closed book\n(chỉ câu hỏi)', .005), ('Mô hình 2: DistilBERT\nSQuAD (dùng sẵn,\nkhông train)', .34),
             ('Mô hình 3: fine-tune\nT5 RAG\n(1 passage gold)', .675)]
    ax.text(.005, .775, 'Huấn luyện từng mô hình:', fontsize=9.5, color=NAVY, va='center')
    for text, x in train:
        box(ax, x, .635, .31, .12, text, fill='#FFFFFF')
    # Online lane: one row per model.
    rows = [('Mô hình 1:\nGenerator\nkhông retrieval', ['Câu hỏi', 'T5 closed book', 'Câu trả lời\n(không nguồn)']),
            ('Mô hình 2:\nRetrieval-only\n(extractive)', ['Câu hỏi → MiniLM', 'FAISS top 3', 'DistilBERT trích span']),
            ('Mô hình 3:\nRAG (Dense + T5)', ['Câu hỏi → MiniLM', 'FAISS top 2', 'T5 RAG sinh câu trả lời'])]
    for k, (label, stages) in enumerate(rows):
        y = .44 - k * .13
        box(ax, .005, y, .19, .105, label, fill='#FFFFFF', edge=TEAL if k == 3 else NAVY, size=9, bold=k == 3)
        for j, text in enumerate(stages):
            x = .235 + j * .26
            box(ax, x, y, .22, .105, text, fill='#E8F4F3' if k == 3 else LIGHT, edge=TEAL if k == 3 else NAVY)
            arrow(ax, x - .038 if j else .197, y + .0525, x - .002, y + .0525)
    fig.savefig(OUT / 'fig_offline_online.png'); plt.close(fig)


def results_test():
    frozen = load(RESULTS_DIR / 'research_v1_test' / 'metrics.json')['qa']
    v1 = load(RESULTS_DIR / 'research_v1_improvements_test_rag_v1' / 'metrics.json')['qa']
    new = load(RESULTS_DIR / 'research_v1_improvements_test_rag_retrieved' / 'metrics.json')['qa']
    rows = [('Mô hình 3: RAG (Dense + T5)', frozen['rag_full']),
            ('Ablation 1: Reranker + T5 RAG', v1['rerank_top2_512']), ('Ablation 2: Dense + T5 cải tiến', new['dense_top2_512']),
            ('Mô hình 3 cải tiến', new['rerank_top2_512'])]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ys = range(len(rows))[::-1]
    for y, (label, m) in zip(ys, rows):
        em, f1 = 100 * m['official']['em'], 100 * m['official']['f1']
        ax.barh(y + .2, em, height=.38, color=NAVY if label != 'Mô hình 3 cải tiến' else ORANGE)
        ax.barh(y - .2, f1, height=.38, color=TEAL)
        ax.text(em + .8, y + .2, vn(em), va='center', fontsize=9); ax.text(f1 + .8, y - .2, vn(f1), va='center', fontsize=9)
    ax.set_yticks(list(ys), [r[0] for r in rows]); ax.set_xlim(0, 80); ax.set_xlabel('Điểm official trên 300 câu test (%)')
    ax.legend(handles=[Patch(color=NAVY, label='EM'), Patch(color=TEAL, label='F1'),
                       Patch(color=ORANGE, label='EM Mô hình 3 cải tiến')],
              frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.45, 1.0))
    fig.tight_layout(); fig.savefig(OUT / 'fig_results_test.png'); plt.close(fig)


def error_shift():
    v1 = load(RESULTS_DIR / 'research_v1_improvements_test_rag_v1' / 'metrics.json')['error_breakdown']
    new = load(RESULTS_DIR / 'research_v1_improvements_test_rag_retrieved' / 'metrics.json')['error_breakdown']
    systems = [('Mô hình 3:\nRAG (Dense + T5)', v1['dense_top2_512']['official']),
               ('Mô hình 3 + Reranker', v1['rerank_top2_512']['official']),
               ('Mô hình 3 cải tiến', new['rerank_top2_512']['official'])]
    cats = [('correct', 'Đúng (official EM)', TEAL), ('generation_wrong_with_answer_string_in_context', 'Sinh sai dù context có đáp án', NAVY),
            ('context_selection_or_truncation', 'Context thiếu / bị cắt', GREY),
            ('retrieval_answer_string_missing', 'Truy hồi trượt (top 5)', ORANGE), ('corpus_answer_string_missing', 'Corpus thiếu đáp án', '#555555')]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (label, counts) in enumerate(systems):
        left = 0
        for key, name, color in cats:
            v = counts.get(key, 0)
            ax.barh(i, v, left=left, color=color, label=name if i == 0 else None, height=.6)
            if v >= 12:
                ax.text(left + v / 2, i, str(v), ha='center', va='center', color='white', fontsize=9)
            left += v
    ax.set_yticks(range(len(systems)), [s[0] for s in systems]); ax.invert_yaxis()
    ax.set_xlim(0, 300); ax.set_xlabel('Số câu test (n = 300)')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.22), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_error_shift.png'); plt.close(fig)


FROZEN_ROWS = [('Mô hình 1: Generator không retrieval', 'generator_only'), ('Mô hình 2: Retrieval-only (extractive)', 'retrieval_only'),
               ('Mô hình 3: RAG (Dense + T5)', 'rag_full'), ('Mô hình 3, truy hồi Hybrid', 'rag_hybrid'),
               ('Mô hình 3 bỏ context', 'rag_checkpoint_no_context')]


def paired_bars(series, colors, legend, xlabel, name):
    """Horizontal paired bars for the five configurations of the first test run."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ys = range(len(FROZEN_ROWS))[::-1]
    for y, values in zip(ys, series):
        for off, v, color in zip((.2, -.2), values, colors):
            ax.barh(y + off, v, height=.38, color=color)
            ax.text(v + .8, y + off, vn(v), va='center', fontsize=9)
    ax.set_yticks(list(ys), [r[0] for r in FROZEN_ROWS]); ax.set_xlim(0, 100); ax.set_xlabel(xlabel)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, legend)], frameon=False, ncol=2,
              loc='lower center', bbox_to_anchor=(.45, 1.0))
    fig.tight_layout(); fig.savefig(OUT / name); plt.close(fig)


def frozen_scores():
    frozen = load(RESULTS_DIR / 'research_v1_test' / 'metrics.json')['qa']
    paired_bars([(100 * frozen[k]['official']['em'], 100 * frozen[k]['official']['f1']) for _, k in FROZEN_ROWS],
                (NAVY, TEAL), ('EM', 'F1'), 'Điểm official trên 300 câu test (%)', 'fig_frozen_scores.png')
    paired_bars([(100 * frozen[k]['official']['em'], 100 * frozen[k]['canonical']['em']) for _, k in FROZEN_ROWS],
                (NAVY, GREY), ('Official', 'Canonical'), 'EM trên 300 câu test (%)', 'fig_policy.png')


def overall_pipeline():
    """Whole-project workflow (the "model" of the project as the lecturer defines it)."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    w, h = .215, .26
    top = [('1. Bộ dữ liệu\nTriviaQA (rc.wikipedia)', .005), ('2. Kiểm tra và tiền xử lý\nlọc QA, chia tập,\nlàm sạch, chunking', .26),
           ('3. OFFLINE – Huấn luyện\nlập chỉ mục FAISS, BM25\nhuấn luyện các mô hình', .515), ('4. ONLINE – Kiểm thử\ncâu hỏi người dùng\nhoặc 300 câu test', .77)]
    bottom = [('5. Đánh giá\nEM, F1, Recall@k,\nfaithfulness', .77), ('6. Phân tích lỗi\ntruy hồi, chọn context,\nsinh câu trả lời', .515),
              ('7. Cải tiến mô hình 3\nreranker, T5 huấn luyện\nvới context truy hồi', .26)]
    for text, x in top:
        box(ax, x, .64, w, h, text, size=10)
    for text, x in bottom:
        box(ax, x, .1, w, h, text, fill='#E8F4F3' if x == .26 else LIGHT, edge=TEAL if x == .26 else NAVY, size=10)
    for x in (.005, .26, .515):
        arrow(ax, x + w + .003, .64 + h / 2, x + .252, .64 + h / 2)
    arrow(ax, .77 + w / 2, .64, .77 + w / 2, .1 + h)
    for x in (.77, .515):
        arrow(ax, x - .003, .1 + h / 2, x - .04 + .003, .1 + h / 2)
    ax.annotate('', xy=(.515 + w / 2, .64), xytext=(.26 + w / 2, .1 + h),
                arrowprops=dict(arrowstyle='->', color=TEAL, linewidth=1.4, linestyle='--', connectionstyle='arc3,rad=-0.25'))
    ax.text(.405, .47, 'huấn luyện lại', color=TEAL, fontsize=9.5, ha='right')
    fig.savefig(OUT / 'fig_overall_pipeline.png'); plt.close(fig)


def three_models():
    """Each of the three models (plus the improved model 3) as a chain of steps."""
    rows = [('Mô hình 1\nGenerator không\nretrieval', ['T5 closed book\n(fine-tune trên câu hỏi)'], 'Câu trả lời'),
            ('Mô hình 2\nRetrieval-only\n(extractive)', ['Truy hồi Dense\nMiniLM + FAISS, top 3', 'DistilBERT\ntrích span'], 'Câu trả lời'),
            ('Mô hình 3\nRAG (Dense + T5)', ['Truy hồi Dense\nMiniLM + FAISS, top 2', 'T5 RAG\nsinh câu trả lời'], 'Câu trả lời\n+ nguồn'),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(.25, 1); ax.axis('off')
    h = .17
    for k, (label, steps, output) in enumerate(rows):
        y = .79 - k * .245
        improved = k == 3
        edge, fill = (TEAL, '#E8F4F3') if improved else (NAVY, LIGHT)
        ax.text(.005, y + h / 2, label, fontsize=9.5, weight='bold', va='center', color=edge)
        box(ax, .215, y, .11, h, 'Dữ liệu\nđã xử lý', fill='#FFFFFF', edge=edge)
        start, end = .36, .82
        gap = .03
        width = (end - start - gap * (len(steps) - 1)) / len(steps)
        prev = .325
        for j, text in enumerate(steps):
            x = start + j * (width + gap)
            arrow(ax, prev + .003, y + h / 2, x - .003, y + h / 2)
            box(ax, x, y, width, h, text, fill=fill, edge=edge)
            prev = x + width
        arrow(ax, prev + .003, y + h / 2, .857, y + h / 2)
        box(ax, .86, y, .135, h, output, fill='#FFFFFF', edge=edge)
    fig.savefig(OUT / 'fig_three_models.png'); plt.close(fig)


def pipelines():
    """Four-stage pipeline (chunking -> embedding/index -> retrieval -> generation) of every model; unused stages greyed."""
    stages = ['1. Chunking', '2. Embedding / Index', '3. Retrieval', '4. Generation', 'Đầu ra']
    chunk, index = '200 từ, chồng 40\n90.667 đoạn', 'MiniLM 384 chiều\nFAISS IndexFlatIP'
    rows = [('Mô hình 1\nGenerator không\nretrieval', [None, None, None, 'T5 closed book\nsinh từ câu hỏi', 'Câu trả lời\n(không nguồn)']),
            ('Mô hình 2\nRetrieval-only\n(extractive)', [chunk, index, 'Dense\nlấy 3 đoạn', 'DistilBERT\ntrích span', 'Span hoặc rỗng\n+ 3 đoạn']),
            ('Mô hình 3\nRAG (Dense + T5)', [chunk, index, 'Dense\nlấy 2 đoạn', 'T5 RAG sinh\n(≤ 512 token)', 'Câu trả lời\n+ nguồn']),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(.25, 1); ax.axis('off')
    x0, w, gap, h = .178, .148, .016, .16
    for j, name in enumerate(stages):
        ax.text(x0 + j * (w + gap) + w / 2, .95, name, ha='center', va='center', fontsize=10, weight='bold', color=NAVY)
    for k, (label, cells_) in enumerate(rows):
        y = .72 - k * .215
        improved = k == 3
        edge, fill = (TEAL, '#E8F4F3') if improved else (NAVY, LIGHT)
        ax.text(.005, y + h / 2, label, fontsize=9.5, weight='bold', va='center', color=edge)
        for j, text in enumerate(cells_):
            x = x0 + j * (w + gap)
            if text is None:
                box(ax, x, y, w, h, 'không dùng', fill='#F2F2F2', edge=GREY)
            else:
                box(ax, x, y, w, h, text, fill='#FFFFFF' if j == 4 else fill, edge=edge)
            if j:
                arrow(ax, x - gap + .002, y + h / 2, x - .002, y + h / 2)
    fig.savefig(OUT / 'fig_pipelines.png'); plt.close(fig)


NAMES = {'generator_only': 'Generator không retrieval', 'retrieval_only': 'Retrieval-only (extractive)', 'rag_full': 'RAG (Dense + T5)'}


def comparison_charts():
    """Evidence charts for the three-model comparison and the error analysis (official EM, 300 test questions)."""
    import gzip
    rows = [json.loads(line) for line in gzip.open(RESULTS_DIR / 'research_v1_test' / 'predictions.jsonl.gz', 'rt', encoding='utf8')]
    an = load(RESULTS_DIR / 'research_v1_model_comparison_analysis.json')
    em = {k: [r['systems'][k]['scores']['official']['em'] for r in rows] for k in ('generator_only', 'retrieval_only', 'rag_full', 'rag_checkpoint_no_context')}

    # Per-question transitions between pairs of models.
    pairs = [('generator_only', 'retrieval_only'), ('generator_only', 'rag_full'), ('retrieval_only', 'rag_full')]
    segs = [('Cả hai đúng', TEAL), ('Chỉ mô hình trước đúng', ORANGE), ('Chỉ mô hình sau đúng', NAVY), ('Cả hai sai', GREY)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, (a, b) in enumerate(pairs):
        x, y = em[a], em[b]
        counts = [sum(p and q for p, q in zip(x, y)), sum(p and not q for p, q in zip(x, y)),
                  sum(q and not p for p, q in zip(x, y)), sum(not p and not q for p, q in zip(x, y))]
        left = 0
        for (name, color), v in zip(segs, counts):
            ax.barh(i, v, left=left, color=color, height=.6, label=name if i == 0 else None)
            if v >= 12:
                ax.text(left + v / 2, i, str(v), ha='center', va='center', color='white', fontsize=9.5)
            left += v
    ax.set_yticks(range(3), [f'{NAMES[a]}\n→ {NAMES[b]}' for a, b in pairs], fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 300); ax.set_xlabel('Số câu test (n = 300)')
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(.45, -.2), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_pairwise.png'); plt.close(fig)

    # Effect of the retrieved context on the same T5 family.
    bars = [('Generator không retrieval\n(T5 closed book)', 100 * sum(em['generator_only']) / 300, GREY),
            ('RAG bỏ context\n(cùng checkpoint RAG)', 100 * sum(em['rag_checkpoint_no_context']) / 300, GREY),
            ('RAG (Dense + T5)\ncó 2 đoạn truy hồi', 100 * sum(em['rag_full']) / 300, NAVY)]
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, (name, v, color) in enumerate(bars):
        ax.barh(i, v, color=color, height=.55)
        ax.text(v + .8, i, f'{vn(v)}%', va='center', fontsize=10)
    ax.set_yticks(range(3), [b[0] for b in bars], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 70); ax.set_xlabel('Official EM trên 300 câu test (%)')
    fig.tight_layout(); fig.savefig(OUT / 'fig_context.png'); plt.close(fig)

    # How each reader uses the evidence it receives.
    in2, in3 = an['answer_in_context']['retrieval_only'], an['answer_in_context']['rag_full']
    hit2, hit3 = an['em_given_answer_in_context']['retrieval_only'], an['em_given_answer_in_context']['rag_full']
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'width_ratios': [1, 1.4]})
    vals = [100 * hit2 / in2, 100 * hit3 / in3]
    a.bar([0, 1], vals, color=[ORANGE, NAVY], width=.55)
    for i, v in enumerate(vals):
        a.text(i, v + 1.5, f'{vn(v)}%', ha='center', fontsize=10)
    a.set_xticks([0, 1], ['Retrieval-only\n(DistilBERT)', 'RAG\n(T5)']); a.set_ylim(0, 90)
    a.set_ylabel('% câu trả lời đúng'); a.set_title('(a) Khi context có chuỗi đáp án', loc='left', fontsize=10.5)
    kinds = ['Trả rỗng', 'Đúng một phần\n(lệch biên)']
    v2 = [an['extractive_empty'], an['partial_match']['retrieval_only']]
    v3 = [0, an['partial_match']['rag_full']]
    xs = range(len(kinds))
    b.bar([x - .18 for x in xs], v2, width=.36, color=ORANGE, label='Retrieval-only (DistilBERT)')
    b.bar([x + .18 for x in xs], v3, width=.36, color=NAVY, label='RAG (T5)')
    for x, p, q in zip(xs, v2, v3):
        b.text(x - .18, p + .8, str(p), ha='center', fontsize=10); b.text(x + .18, q + .8, str(q), ha='center', fontsize=10)
    b.set_xticks(list(xs), kinds); b.set_ylabel('Số câu (trên 300)'); b.set_ylim(0, 50)
    b.set_title('(b) Lỗi định dạng câu trả lời', loc='left', fontsize=10.5); b.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_reader.png'); plt.close(fig)

    # Official EM by topic for the three models.
    per = an['per_topic']
    order = sorted(per, key=lambda k: -per[k]['n'])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = .27
    for j, (key, color) in enumerate((('generator_only', GREY), ('retrieval_only', ORANGE), ('rag_full', NAVY))):
        ax.bar([i + (j - 1) * width for i in range(len(order))], [100 * per[t][key] / per[t]['n'] for t in order],
               width=width, color=color, label=NAMES[key])
    ax.set_xticks(range(len(order)), [t.replace(', ', ',\n') for t in order], fontsize=8.5)
    ax.set_ylabel('Official EM (%)'); ax.set_ylim(0, 90); ax.legend(frameon=False, ncol=3, fontsize=9, loc='upper right')
    fig.tight_layout(); fig.savefig(OUT / 'fig_topic3.png'); plt.close(fig)

    # Where the errors come from: no evidence in what the model read vs. wrong despite the evidence.
    no_ev2, no_ev3 = 300 - in2 - (sum(em['retrieval_only']) - hit2), 300 - in3 - (sum(em['rag_full']) - hit3)
    groups = [('Generator không retrieval', [sum(em['generator_only']), 300 - sum(em['generator_only']), 0]),
              ('Retrieval-only (extractive)', [sum(em['retrieval_only']), no_ev2, in2 - hit2]),
              ('RAG (Dense + T5)', [sum(em['rag_full']), no_ev3, in3 - hit3])]
    segs = [('Đúng', TEAL), ('Sai: phần đọc không có bằng chứng', GREY), ('Sai dù đã có bằng chứng (lỗi đọc/sinh)', ORANGE)]
    fig, ax = plt.subplots(figsize=(10, 3))
    for i, (name, counts) in enumerate(groups):
        left = 0
        for (seg, color), v in zip(segs, counts):
            ax.barh(i, v, left=left, color=color, height=.6, label=seg if i == 0 else None)
            if v >= 12:
                ax.text(left + v / 2, i, str(v), ha='center', va='center', color='white', fontsize=9.5)
            left += v
    ax.set_yticks(range(3), [g[0] for g in groups]); ax.invert_yaxis(); ax.set_xlim(0, 300)
    ax.set_xlabel('Số câu test (n = 300)')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.42, -.25), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_error_types.png'); plt.close(fig)

    # Error categories of RAG.
    breakdown = load(RESULTS_DIR / 'research_v1_test' / 'metrics.json')['error_breakdown']['rag_full']['official']
    cats = [('correct', 'Đúng', TEAL), ('generation_wrong_with_answer_string_in_context', 'Sinh sai dù context có đáp án', ORANGE),
            ('context_selection_or_truncation', 'Chọn / cắt context', NAVY),
            ('retrieval_answer_string_missing', 'Truy hồi trượt (top 5)', GREY), ('corpus_answer_string_missing', 'Kho thiếu đáp án', '#555555')]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for i, (key, name, color) in enumerate(cats):
        v = breakdown.get(key, 0)
        ax.barh(i, v, color=color, height=.6)
        ax.text(v + 2, i, str(v), va='center', fontsize=10)
    ax.set_yticks(range(len(cats)), [c[1] for c in cats]); ax.invert_yaxis()
    ax.set_xlim(0, 200); ax.set_xlabel('Số câu test của RAG (n = 300, official)')
    fig.tight_layout(); fig.savefig(OUT / 'fig_rag_errors.png'); plt.close(fig)

    # Inference time per question and accuracy side by side.
    lat = load(RESULTS_DIR / 'research_v1_latency.json')['systems_mean_ms']
    systems = [('Generator không retrieval', lat['baseline_1_closed_book'], 'generator_only', GREY),
               ('Retrieval-only (extractive)', lat['baseline_2_dense_distilbert'], 'retrieval_only', ORANGE),
               ('RAG (Dense + T5)', lat['paper_dense_rag_t5'], 'rag_full', NAVY)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    for i, (name, ms, key, color) in enumerate(systems):
        a.barh(i, ms, color=color, height=.55); a.text(ms + 3, i, f'{vn(ms, 1)} ms', va='center', fontsize=9.5)
        acc = 100 * sum(em[key]) / 300
        b.barh(i, acc, color=color, height=.55); b.text(acc + 1, i, f'{vn(acc)}%', va='center', fontsize=9.5)
    a.set_yticks(range(3), [s[0] for s in systems]); a.invert_yaxis()
    a.set_xlim(0, 190); a.set_xlabel('Thời gian trung bình mỗi câu (ms)')
    b.set_xlim(0, 75); b.set_xlabel('Official EM (%)')
    a.set_title('(a) Thời gian suy luận', loc='left', fontsize=10.5); b.set_title('(b) Độ chính xác', loc='left', fontsize=10.5)
    fig.tight_layout(); fig.savefig(OUT / 'fig_latency.png'); plt.close(fig)


def topics():
    data = load(RESULTS_DIR / 'research_v1_topic_labels.json')
    counts, names = data['counts']['all'], data['categories']
    total = sum(counts.values())
    order = sorted(counts, key=lambda k: counts[k])
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ys = range(len(order))
    vals = [100 * counts[k] / total for k in order]
    ax.barh(list(ys), vals, color=NAVY, height=.62)
    for y, k, v in zip(ys, order, vals):
        ax.text(v + .4, y, f'{vn(v, 1)}% ({counts[k]} câu)', va='center', fontsize=9)
    ax.set_yticks(list(ys), [names[k] for k in order]); ax.set_xlim(0, 24)
    ax.set_xlabel(f'Tỷ lệ câu hỏi (%), n = {total} câu đã gán chủ đề')
    fig.tight_layout(); fig.savefig(OUT / 'fig_topics.png'); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load(RESULTS_DIR / 'research_v1_dataset_statistics.json')
    data_lengths(stats); question_types(stats); chunk_tokens(stats)
    offline_online(); results_test(); error_shift(); frozen_scores(); overall_pipeline(); three_models(); topics(); pipelines(); comparison_charts()
    print('\n'.join(sorted(p.name for p in OUT.glob('*.png'))))


if __name__ == '__main__':
    main()
