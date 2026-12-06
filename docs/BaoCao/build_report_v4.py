"""Build report v4 from the group's edited report, following the lecturer's second round of comments.

- Chương 1: dataset from the original TriviaQA to the group's subset (with topic domains), data processing,
  the overall model of the project (Dataset -> preprocessing -> offline training -> online testing ->
  evaluation -> error analysis -> improvement) and the three models as step chains.
- Chương 3: shorter; old 3.1-3.4 merged into one data section; no comparison with the original paper, no hash table.
- Chương 4: names follow "Mô hình 1/2/3"; the comparison explains why one model beats another.
- The internal evidence list [E1]-[E10] and every [E..] marker are removed.

Cover pages and the acknowledgement written by the group are left untouched.

    python docs/BaoCao/build_report_v4.py
    powershell -File docs/BaoCao/update_fields.ps1 reports/Nhom04_Rag-question-answering_v4.docx
"""
import copy
import gzip
import json
import re
import sys
from pathlib import Path

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.shared import Emu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research_ablation import paired_bootstrap  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = ROOT / 'reports' / 'Nhom04_Rag-question-answering.docx'
DST = ROOT / 'reports' / (sys.argv[1] if len(sys.argv) > 1 else 'Nhom04_Rag-question-answering_v4.docx')
FIG = HERE / 'figures'
RES = ROOT / 'results'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def vn(x, digits=2):
    return f'{x:,.{digits}f}'.replace(',', '§').replace('.', ',').replace('§', '.')


def pct(x, digits=2):
    return vn(100 * x, digits)


def signed(x, digits=2):
    return ('+' if x >= 0 else '−') + vn(abs(x), digits)


def ci(c, digits=2):
    return f"[{signed(100 * c['ci95'][0], digits)}; {signed(100 * c['ci95'][1], digits)}]"


# ---------------------------------------------------------------- evidence
FROZEN = load(RES / 'research_v1_test' / 'metrics.json')['qa']
NEW = load(RES / 'research_v1_improvements_test_rag_retrieved' / 'metrics.json')
CMP_MAIN = load(RES / 'research_v1_improvements_test_rag_retrieved' / 'comparison_proposed_vs_dense_v1.json')['comparison']
MAIN = CMP_MAIN['rerank_top2_512 vs dense_top2_512']['official']
TOPIC = load(RES / 'research_v1_topic_labels.json')
AN = load(RES / 'research_v1_model_comparison_analysis.json')

frozen_rows = [json.loads(line) for line in gzip.open(RES / 'research_v1_test' / 'predictions.jsonl.gz', 'rt', encoding='utf8')]
new_rows = {r['id']: r for r in map(json.loads, gzip.open(RES / 'research_v1_improvements_test_rag_retrieved' / 'predictions.jsonl.gz', 'rt', encoding='utf8'))}
EM = {k: [r['systems'][k]['scores']['official']['em'] for r in frozen_rows] for k in ('generator_only', 'retrieval_only', 'rag_full')}
EM['improved'] = [new_rows[r['record']['id']]['arms']['rerank_top2_512']['scores']['official']['em'] for r in frozen_rows]
assert [sum(EM[k]) for k in ('generator_only', 'retrieval_only', 'rag_full', 'improved')] == [25, 160, 173, 190]


def pair(a, b):
    x, y = EM[a], EM[b]
    counts = (sum(p and q for p, q in zip(x, y)), sum(p and not q for p, q in zip(x, y)),
              sum(q and not p for p, q in zip(x, y)), sum(not p and not q for p, q in zip(x, y)))
    return counts, paired_bootstrap(y, x, seed=42)


P13, B13 = pair('generator_only', 'rag_full')
P23, B23 = pair('retrieval_only', 'rag_full')
P34, _ = pair('rag_full', 'improved')
P24, B24 = pair('retrieval_only', 'improved')
P12, B12 = pair('generator_only', 'retrieval_only')
B34 = MAIN['em']  # the locked comparison file (same as reported since the first test run)
assert P13 == (22, 3, 151, 124) and P23 == (130, 30, 43, 97) and P34 == (152, 21, 38, 89), (P13, P23, P34)

m1, m2, m3 = (FROZEN[k]['official'] for k in ('generator_only', 'retrieval_only', 'rag_full'))
m4 = NEW['qa']['rerank_top2_512']['official']
in_ctx2, in_ctx3 = AN['answer_in_context']['retrieval_only'], AN['answer_in_context']['rag_full']
hit2, hit3 = AN['em_given_answer_in_context']['retrieval_only'], AN['em_given_answer_in_context']['rag_full']

# ---------------------------------------------------------------- document helpers
d = docx.Document(SRC)
body = d.element.body
P, R, T, TBL, TR, TC = qn('w:p'), qn('w:r'), qn('w:t'), qn('w:tbl'), qn('w:tr'), qn('w:tc')


def text(el):
    return ''.join(t.text or '' for t in el.iter(T))


def is_index(el):
    style = el.find(qn('w:pPr') + '/' + qn('w:pStyle'))
    return style is not None and style.get(qn('w:val')).lower().replace(' ', '').startswith(('toc', 'tableoffigures'))


def find(prefix, tag=P):
    hits = [el for el in body.iterchildren(tag) if not is_index(el) and text(el).strip().startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits))
    return hits[0]


def cap_of(title):
    hits = [el for el in body.iterchildren(P) if not is_index(el) and title in text(el)
            and el.find('.//' + qn('w:instrText')) is not None]
    assert len(hits) == 1, (title, len(hits))
    return hits[0]


def is_blank(el):
    return el.tag == P and not text(el).strip() and el.find('.//' + qn('w:drawing')) is None and el.find('.//' + qn('m:oMath')) is None


def tbl_parts(title):
    """[caption, table, source] of a table; blank spacer paragraphs are left behind (and removed with the old chapter)."""
    cap = cap_of(title)
    tbl = cap.getnext()
    assert tbl.tag == TBL, title
    src = tbl.getnext()
    while is_blank(src):
        src = src.getnext()
    assert text(src).startswith('Nguồn'), (title, text(src))
    return [cap, tbl, src]


def fig_parts(title):
    cap = cap_of(title)
    img, src = cap.getprevious(), cap.getnext()
    assert img.find('.//' + qn('w:drawing')) is not None and text(src).startswith('Nguồn'), title
    return [img, cap, src]


def strip(el):
    for tag in ('w:bookmarkStart', 'w:bookmarkEnd', 'w:lastRenderedPageBreak', 'w:proofErr'):
        for node in el.findall('.//' + qn(tag)):
            node.getparent().remove(node)
    return el


def set_runs(p, segments):
    """Replace all runs of paragraph p; segments: str or list of str / (str, {'b': True})."""
    runs = [r for r in p if r.tag in (R, qn('w:hyperlink'))]
    template = next((r for r in p.iter(R) if r.find(qn('w:rPr')) is None or r.find(qn('w:rPr')).find(qn('w:b')) is None), None)
    template = template if template is not None else next((r for r in p.iter(R)), None)
    rpr = copy.deepcopy(template.find(qn('w:rPr'))) if template is not None and template.find(qn('w:rPr')) is not None else None
    for r in runs:
        p.remove(r)
    if isinstance(segments, str):
        segments = [segments]
    for seg in segments:
        content, fmt = (seg, {}) if isinstance(seg, str) else seg
        r = p.makeelement(R, {})
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        if fmt:
            props = r.find(qn('w:rPr'))
            if props is None:
                props = r.makeelement(qn('w:rPr'), {})
                r.insert(0, props)
            for key in ('b', 'i'):
                if fmt.get(key) and props.find(qn('w:' + key)) is None:
                    props.insert(0, props.makeelement(qn('w:' + key), {}))
        t = r.makeelement(T, {qn('xml:space'): 'preserve'})
        t.text = content
        r.append(t)
        p.append(r)
    return p


def safe_to_rewrite(p):
    return all(p.find('.//' + qn(tag)) is None for tag in ('w:fldChar', 'm:oMath', 'w:drawing', 'w:hyperlink', 'w:instrText'))


def replace_in(p, old, new):
    if isinstance(p, str):
        p = find(p)
    for t in p.iter(T):
        if t.text and old in t.text:
            t.text = t.text.replace(old, new)
            return p
    full = text(p)
    assert old in full and safe_to_rewrite(p), (full[:60], old)
    return set_runs(p, full.replace(old, new))


def set_caption(cap, title):
    last = [r for r in cap.iter(R) if r.find(T) is not None][-1]
    last.find(T).text = ' ' + title
    return cap


TPL = {
    'h2': strip(copy.deepcopy(find('1.1 Bối cảnh'))),
    'h3': strip(copy.deepcopy(find('4.3.1 Kết quả truy hồi'))),
    'body': strip(copy.deepcopy(find('Hỏi đáp dựa trên tài liệu'))),
    'cap_t': strip(copy.deepcopy(cap_of('Input và output của hệ thống'))),
    'cap_f': strip(copy.deepcopy(cap_of('Luồng lọc QA'))),
    'src': strip(copy.deepcopy(find('Nguồn: Cài đặt và định dạng dữ liệu'))),
    'img_ppr': copy.deepcopy(cap_of('Luồng lọc QA').getprevious().find(qn('w:pPr'))),
    'tbl': copy.deepcopy(cap_of('Input và output của hệ thống').getnext()),
    'ref': strip(copy.deepcopy(find('[1] Lewis'))),
}


def heading(level, title):
    return set_runs(copy.deepcopy(TPL['h%d' % level]), title)


def para(segments):
    return set_runs(copy.deepcopy(TPL['body']), segments)


def source(content):
    return set_runs(copy.deepcopy(TPL['src']), content)


def caption(kind, title):
    return set_caption(copy.deepcopy(TPL['cap_t' if kind == 'table' else 'cap_f']), title)


def set_cell(tc, content, center=False):
    ps = tc.findall(P)
    for extra in ps[1:]:
        tc.remove(extra)
    set_runs(ps[0], content)
    ppr = ps[0].find(qn('w:pPr'))
    if ppr is None:
        ppr = ps[0].makeelement(qn('w:pPr'), {})
        ps[0].insert(0, ppr)
    jc = ppr.find(qn('w:jc'))
    if center and jc is None:
        ppr.append(ppr.makeelement(qn('w:jc'), {qn('w:val'): 'center'}))
    elif not center and jc is not None and tc.getparent().find(qn('w:trPr') + '/' + qn('w:tblHeader')) is None:
        ppr.remove(jc)


def table(header, rows, widths, center_cols=()):
    assert abs(sum(widths) - 9355) <= 5, sum(widths)
    tbl = copy.deepcopy(TPL['tbl'])
    head_tr, body_tr = tbl.findall(TR)[:2]
    for tr in tbl.findall(TR):
        tbl.remove(tr)
    grid = tbl.find(qn('w:tblGrid'))
    for g in list(grid):
        grid.remove(g)
    for w in widths:
        grid.append(grid.makeelement(qn('w:gridCol'), {qn('w:w'): str(w)}))

    def row(template, cells, is_head):
        tr = copy.deepcopy(template)
        tcs = tr.findall(TC)
        for extra in tcs[1:]:
            tr.remove(extra)
        proto = tcs[0]
        tr.remove(proto)
        for k, (content, w) in enumerate(zip(cells, widths)):
            tc = copy.deepcopy(proto)
            tc.find(qn('w:tcPr')).find(qn('w:tcW')).set(qn('w:w'), str(w))
            set_cell(tc, content, center=is_head or k in center_cols)
            tr.append(tc)
        return tr
    tbl.append(row(head_tr, header, True))
    for cells in rows:
        tbl.append(row(body_tr, cells, False))
    return tbl


def cells(tbl):
    return [tr.findall(TC) for tr in tbl.findall(TR)]


def set_col(tbl, col, values, start=0):
    """Overwrite column `col` row by row (None keeps a cell), keeping each cell's alignment."""
    for tcs, value in zip(cells(tbl)[start:], values):
        if value is not None:
            center = tcs[col].find('.//' + qn('w:jc')) is not None
            set_cell(tcs[col], value, center=center)


def add_row(tbl, values, like=-1):
    tr = copy.deepcopy(tbl.findall(TR)[like])
    for tc, value in zip(tr.findall(TC), values):
        set_cell(tc, value, center=tc.find('.//' + qn('w:jc')) is not None)
    tbl.append(tr)


def image(name, width=5832000):
    p = d.add_paragraph()
    p.add_run().add_picture(str(FIG / name), width=Emu(width))
    el = p._p
    if el.find(qn('w:pPr')) is not None:
        el.remove(el.find(qn('w:pPr')))
    el.insert(0, copy.deepcopy(TPL['img_ppr']))
    return el


def figure(name, title, src, width=5832000):
    return [image(name, width), caption('figure', title), source(src)]


def ref(content, url):
    p = copy.deepcopy(TPL['ref'])
    p.find(R).find(T).text = content
    rid = d.part.relate_to(url, RT.HYPERLINK, is_external=True)
    p.find(qn('w:hyperlink')).set(qn('r:id'), rid)
    return p


def after(anchor, *elements):
    for el in elements:
        anchor.addnext(el)
        anchor = el
    return anchor


def between(a, b):
    out, el = [], a.getnext()
    while el is not b:
        out.append(el)
        el = el.getnext()
    return out


def flat(items):
    out = []
    for it in items:
        out.extend(flat(it) if isinstance(it, list) else [it])
    return out


def bold_lead(lead, rest):
    return para([(lead, {'b': True}), ' ' + rest])


# Paragraphs that existed before this script: only these receive the global renames at the end.
ORIGINAL = [el for el in body.iter(P)]
ORIGINAL_IDS = {id(el) for el in ORIGINAL}

# ================================================================ front matter
set_runs(find('Đồ án giải bài toán'), [
    'Đồ án xây dựng hệ thống hỏi đáp miền mở có truy hồi trên bộ dữ liệu TriviaQA: đầu vào là một câu hỏi kiến thức '
    'tiếng Anh thuộc nhiều lĩnh vực (lịch sử, khoa học, địa lý, văn học, nghệ thuật, điện ảnh, thể thao, đời sống), đầu ra '
    'là câu trả lời ngắn kèm các đoạn văn làm bằng chứng lấy từ một kho 3.157 trang Wikipedia. Quy trình thực hiện gồm: '
    'bộ dữ liệu → kiểm tra và tiền xử lý → huấn luyện (offline) → kiểm thử (online) → đánh giá → phân tích lỗi → cải tiến. '
    'Nhóm so sánh ba mô hình: Mô hình 1 là T5 Closed Book (không truy hồi), Mô hình 2 là truy hồi Dense kết hợp DistilBERT '
    'trích xuất, Mô hình 3 là RAG gồm truy hồi Dense và T5 sinh câu trả lời [1], [2]. Từ kết quả phân tích lỗi, Mô hình 3 '
    'được cải tiến bằng cross-encoder reranker và T5 huấn luyện trên context truy hồi.'])
set_runs(find('Tập dữ liệu thực nghiệm có'), [
    f'Trên 300 câu test, official EM/F1 của Mô hình 1, 2, 3 lần lượt là {pct(m1["em"])}%/{pct(m1["f1"])}%, '
    f'{pct(m2["em"])}%/{pct(m2["f1"])}% và {pct(m3["em"])}%/{pct(m3["f1"])}%. Mô hình 3 tốt hơn Mô hình 1 vì câu trả lời '
    'dựa vào đoạn văn truy hồi thay vì kiến thức nhớ trong tham số, và tốt hơn Mô hình 2 vì T5 dùng bằng chứng hiệu quả hơn '
    f'bộ trích xuất: khi đáp án có trong context, T5 trả lời đúng {pct(hit3 / in_ctx3)}% so với {pct(hit2 / in_ctx2)}%. '
    f'Mô hình 3 cải tiến đạt {pct(m4["em"])}%/{pct(m4["f1"])}%, cao hơn Mô hình 3 {vn(100 * B34["delta"])} điểm EM với '
    f'CI 95% {ci(B34)}; reranker là thành phần đóng góp chính.'])
set_runs(find('Replay inference trên Colab'), [
    'Suy luận chạy lại trên Google Colab khớp toàn bộ 2.500 đáp án với máy cục bộ. Đánh giá tự động mức hỗ trợ của nguồn '
    'trên 50 câu test cho thấy tỷ lệ đáp án được context hỗ trợ tăng từ 52,00% (Mô hình 3) lên 70,00% (Mô hình 3 cải tiến); '
    'đánh giá thủ công chưa hoàn tất.'])
scope_head = find('Phạm vi bằng chứng')
scope_head.getparent().remove(scope_head.getnext())
scope_head.getparent().remove(scope_head)

terms = cap_of('Thuật ngữ sử dụng trong báo cáo').getnext()
for tcs in cells(terms):
    if text(tcs[0]).strip() == 'Baseline':
        set_cell(tcs[0], 'Mô hình 1, 2, 3')
        set_cell(tcs[1], 'Ba mô hình của đề tài: generator không retrieval; retrieval-only / extractive baseline; RAG')
add_row(terms, ['Offline / online', 'Pha huấn luyện, lập chỉ mục / pha kiểm thử, trả lời từng câu hỏi'])
set_runs(find('Nguồn: Các khái niệm được giải thích'), 'Nguồn: Các khái niệm được giải thích và dẫn nguồn tại Chương 2.')

# ================================================================ grab reusable pieces before rebuilding chapters 1 and 3
h1, h2c = find('Chương 1 Giới thiệu bài toán'), find('Chương 2 Cơ sở lý thuyết')
h3c, h4c = find('Chương 3 Dữ liệu, mô hình'), find('Chương 4 Kết quả thực nghiệm')
old1, old3 = between(h1, h2c), between(h3c, h4c)

p_context, p_focus = find('Hỏi đáp dựa trên tài liệu'), find('Đề tài đặt trọng tâm')
p_task, p_sub, p_io_ref = find('Bài toán của đồ án là hỏi đáp'), find('Bài toán gồm hai bài toán con'), find('Đầu vào, đầu ra và ví dụ cụ thể')
rq = tbl_parts('Câu hỏi nghiên cứu và phép đối chiếu')
p_formal = find('Phát biểu hình thức')
io_spec, io_sys = tbl_parts('Đặc tả đầu vào và đầu ra của bài toán'), tbl_parts('Input và output của hệ thống')
traits = tbl_parts('Đặc điểm câu hỏi và đáp án theo tập')
fig_len, fig_qtype = fig_parts('Phân bố độ dài câu hỏi và đáp án'), fig_parts('Phân bố từ để hỏi theo tập')
p_short, p_entity, p_docs = find('Câu hỏi ngắn, khoảng 11–13 từ'), find('Khoảng 88% đáp án test'), find('Tài liệu Wikipedia dài và lệch phải')
fig_flow = fig_parts('Quy trình offline và online của hai baseline')
phases = tbl_parts('Pha offline và online của từng mô hình')
p_rr, p_t5new = find('Thành phần 1, reranker.'), find('Thành phần 2, T5 huấn luyện')
cmp_tbl, configs = tbl_parts('So sánh mô hình bài báo và mô hình nhóm đề xuất'), tbl_parts('Các hệ thống và vai trò đối chiếu')
train_cfg = tbl_parts('Cấu hình huấn luyện và suy luận đã chốt')
p_metrics_intro, metrics_tbl = find('Bảng dưới liệt kê các chỉ số'), tbl_parts('Các chỉ số và cách đánh giá mô hình')
p_policy, p_boot, p_lock, p_rubric = (find('EM/F1 được chấm theo hai chính sách'), find('Mọi so sánh giữa hai hệ dùng paired'),
                                      find('Mọi lựa chọn cấu hình của mô hình đề xuất'), find('Rubric nội bộ gán supported'))

# ================================================================ chapter 1: introduction, dataset and model overview
set_runs(p_io_ref, 'Tóm lại, đầu vào của hệ thống là một câu hỏi kiến thức tiếng Anh viết tự do, ví dụ “In our solar '
                   'system, the sun is composed of mostly which gas?”; đầu ra là một câu trả lời ngắn (ví dụ “Hydrogen”) kèm '
                   'các đoạn văn Wikipedia làm bằng chứng. Ba mô hình của đề tài khác nhau ở phần nằm giữa đầu vào và đầu ra '
                   '(mục 1.5); đặc tả chi tiết ở mục 3.1 và 3.4–3.6.')
replace_in(p_task, 'mà bài báo RAG nhắm tới', 'mà RAG hướng tới')

original_tbl = table(
    ['Cấu hình', 'Tài liệu bằng chứng', 'Train', 'Validation', 'Test'],
    [['rc', 'Wikipedia và web (gộp hai miền)', '138.384', '17.944', '17.210'],
     ['rc.wikipedia (nhóm sử dụng)', 'Chỉ trang Wikipedia', '61.888', '7.993', '7.701'],
     ['unfiltered', 'Wikipedia và web, chưa lọc theo tài liệu', '87.622', '11.313', '10.832']],
    [2300, 3355, 1250, 1250, 1200], center_cols=(2, 3, 4))
subset_tbl = table(
    ['Thành phần', 'Số lượng', 'Lấy từ và cách dùng'],
    [['Train ứng viên', '2.000 câu', 'Các câu hợp lệ đầu tiên của tập train rc.wikipedia'],
     ['Train thực dùng', '1.865 câu', 'Sau khi loại câu không tìm được đoạn chứa đáp án; dùng huấn luyện T5'],
     ['Dev', '200 câu', 'Từ 500 câu của tập validation; chọn cấu hình và phân tích'],
     ['Test nội bộ', '300 câu', 'Phần còn lại của 500 câu validation; chỉ dùng đánh giá cuối'],
     ['Kho tài liệu', '3.157 trang', 'Mọi trang Wikipedia đi kèm các câu đã chọn, loại trùng'],
     ['Đoạn văn (chunk)', '90.667 đoạn', 'Chia 200 từ, chồng lấn 40 từ; được lập chỉ mục'],
     ['Câu hỏi trùng giữa các tập', '0', 'Kiểm tra theo ID và nội dung câu hỏi']],
    [2600, 1500, 5255], center_cols=(1,))
methods_tbl = table(
    ['Phương pháp', 'Vai trò', 'Dùng trong'],
    [['Truy hồi Dense (MiniLM + FAISS)', 'Tìm đoạn văn gần nghĩa với câu hỏi bằng vector', 'Mô hình 2, Mô hình 3'],
     ['BM25 và Hybrid (RRF)', 'Tìm theo từ khóa; hợp nhất thứ hạng với Dense', 'Biến thể truy hồi của Mô hình 3'],
     ['T5-base', 'Sinh câu trả lời từ câu hỏi (và context)', 'Mô hình 1, Mô hình 3'],
     ['DistilBERT (SQuAD)', 'Trích một đoạn chữ (span) làm câu trả lời', 'Mô hình 2'],
     ['Cross-encoder reranker', 'Xếp hạng lại các đoạn truy hồi', 'Mô hình 3 cải tiến']],
    [3000, 3655, 2700])

set_col(rq[1], 0, [None, 'RQ1 Truy hồi tài liệu có giúp trả lời tốt hơn'])
set_col(rq[1], 1, [None, 'Mô hình 3 so với Mô hình 1 và Mô hình 2', 'Mô hình 3 với truy hồi Dense và Hybrid',
                   'Mô hình 3 có và không có context', 'Recall, phân tích lỗi, mẫu faithfulness/citation',
                   'Mô hình 3 cải tiến so với Mô hình 3; ablation 2 × 2'])
set_runs(rq[2], 'Nguồn: Thiết kế thực nghiệm của nhóm.')
set_runs(traits[2], 'Nguồn: Thống kê của nhóm trên bộ dữ liệu sử dụng. Loại đáp án phân theo quy tắc chữ hoa/chữ số, là ước lượng thô.')
set_runs(fig_len[2], 'Nguồn: Thống kê của nhóm; tỷ lệ tính trên từng tập, nên ba tập có kích thước khác nhau vẫn so được.')
set_runs(fig_qtype[2], 'Nguồn: Thống kê của nhóm; từ để hỏi đầu tiên xuất hiện trong câu, ví dụ “The Goya Gate is located at '
                       'which museum?” thuộc Which.')

tc, names = TOPIC['counts']['all'], TOPIC['categories']
n_topic = sum(tc.values())
top = sorted(tc, key=lambda k: -tc[k])
share = {k: vn(100 * tc[k] / n_topic, 1) for k in tc}

chapter1 = [
    heading(2, '1.1 Bối cảnh và lý do chọn đề tài'), p_context, p_focus,
    heading(2, '1.2 Phát biểu bài toán'), p_task, p_sub, p_io_ref,
    heading(2, '1.3 Bộ dữ liệu TriviaQA'),
    heading(3, '1.3.1 Bộ dữ liệu gốc'),
    para('TriviaQA là bộ dữ liệu hỏi đáp và đọc hiểu quy mô lớn do Joshi và cộng sự công bố năm 2017 [2]. Bộ dữ liệu gồm '
         'khoảng 95 nghìn cặp câu hỏi – đáp án do những người chơi đố vui (trivia) viết, sau đó được ghép tự động với tài '
         'liệu bằng chứng thu thập từ Wikipedia và từ kết quả tìm kiếm web, tạo ra hơn 650 nghìn bộ ba câu hỏi – đáp án – '
         'tài liệu. Vì tài liệu được thu thập độc lập với người viết câu hỏi, đây là dữ liệu giám sát từ xa (distant '
         'supervision): tài liệu thường chứa đáp án nhưng không có nhãn chỉ rõ đoạn nào trả lời câu hỏi [2].'),
    para('Câu hỏi TriviaQA là câu đố kiến thức tổng hợp nên bao quát nhiều lĩnh vực: lịch sử và chính trị, khoa học và tự '
         'nhiên, địa lý, văn học và ngôn ngữ, nghệ thuật và âm nhạc, điện ảnh và truyền hình, thể thao, văn hóa và đời sống. '
         'Đáp án thường là một thực thể cụ thể như tên người, địa danh, tác phẩm, loài vật hoặc một con số. Ví dụ: “Who '
         'replaced Iraqi President Ahmed Hassan al-Bakr in July 1979?” (Saddam Hussein, lịch sử – chính trị); “Gentoo, '
         'Adelie and Macaroni are all species of which bird?” (Penguin, khoa học – tự nhiên); “Which religion uses a domed '
         'structure called a Stupa as a shrine?” (Buddhism, văn hóa – tôn giáo).'),
    para('Bộ dữ liệu được phát hành theo nhiều cấu hình. Cấu hình rc (reading comprehension) giữ các câu hỏi có tài liệu '
         'bằng chứng, chia thành phần Wikipedia và phần web; cấu hình unfiltered giữ cả các câu chưa lọc theo tài liệu, dùng '
         'cho hỏi đáp miền mở. Tập test chính thức không công bố đáp án, nên các nghiên cứu thường đánh giá trên tập '
         'validation hoặc một phần của nó [2], [30].'),
    caption('table', 'Các cấu hình của TriviaQA và số câu hỏi theo tập'), original_tbl,
    source('Nguồn: Thẻ dữ liệu TriviaQA trên Hugging Face [30]; cấu hình rc gộp phần Wikipedia và phần web nên một câu hỏi '
           'có thể xuất hiện hai lần.'),
    heading(3, '1.3.2 Bộ dữ liệu nhóm sử dụng'),
    para('Nhóm dùng cấu hình rc.wikipedia vì mỗi câu hỏi đi kèm các trang Wikipedia liên quan, phù hợp để dựng một kho tài '
         'liệu đóng chạy được trên GPU 6 GB. Phiên bản dữ liệu được cố định để kết quả có thể chạy lại. Từ bộ gốc, nhóm lấy '
         'một tập con có kích thước cố định như bảng dưới.'),
    caption('table', 'Từ bộ dữ liệu gốc đến bộ dữ liệu của nhóm'), subset_tbl,
    source('Nguồn: Bản ghi dữ liệu của nhóm.'),
    bold_lead('Vì sao chỉ dùng 2.000 câu train?', 'Tập train của rc.wikipedia có 61.888 câu, gấp khoảng 31 lần số câu nhóm '
              'dùng. Có ba lý do. Thứ nhất, kho tài liệu được dựng từ các trang Wikipedia đi kèm câu hỏi: 2.000 câu train và '
              '500 câu validation đã tạo ra 3.157 trang và 90.667 đoạn; dùng toàn bộ tập train sẽ làm kho tài liệu lớn lên '
              'khoảng ba mươi lần (ước tính tới hai triệu đoạn), vượt khả năng mã hóa và lập chỉ mục FAISS, BM25 trên máy cá '
              'nhân trong thời gian đồ án. Thứ hai, ba mô hình T5 đều phải huấn luyện trên GPU 6 GB; số bước huấn luyện tăng '
              'theo số câu, nên dùng toàn bộ tập train sẽ cần hàng chục giờ cho mỗi lượt, không còn thời gian để thử cải tiến '
              'và chạy ablation. Thứ ba, mục tiêu của đề tài là so sánh các mô hình trong cùng điều kiện, nên điều quan trọng '
              'là mọi mô hình dùng chung một tập train cố định, không phải đạt điểm cao nhất. Đổi lại, điểm tuyệt đối thấp '
              'hơn khi huấn luyện trên toàn bộ dữ liệu; đây là một hạn chế nêu ở mục 5.2.'),
    para('Vì tập test chính thức không có đáp án, tập test nội bộ được tách từ tập validation. Câu hỏi giữa train, dev và '
         'test không trùng nhau, nhưng một số trang Wikipedia được dùng chung (85 trang giữa train và test, 44 trang giữa dev '
         'và test), vì mọi câu hỏi cùng truy hồi trên một kho tài liệu. Bảng và hai hình dưới mô tả đặc điểm câu hỏi và đáp '
         'án của ba tập.'),
    traits, fig_len, fig_qtype, p_short, p_entity, p_docs,
    para(f'Để xác định bộ dữ liệu bao quát những lĩnh vực nào, mỗi câu trong {vn(n_topic, 0)} câu (toàn bộ 200 câu dev, 300 '
         'câu test và 300 câu train lấy ngẫu nhiên với seed 42) được gán một lĩnh vực chính theo nội dung câu hỏi. Không có '
         f'lĩnh vực nào chiếm quá {vn(100 * tc[top[0]] / n_topic, 0)}%: nhiều nhất là {names[top[0]].lower()} '
         f'({share[top[0]]}%), {names[top[1]].lower()} ({share[top[1]]}%) và {names[top[2]].lower()} ({share[top[2]]}%); '
         'năm lĩnh vực còn lại mỗi lĩnh vực chiếm khoảng 10–12%.'),
    figure('fig_topics.png', 'Phân bố lĩnh vực của câu hỏi trong bộ dữ liệu của nhóm',
           f'Nguồn: Nhóm gán nhãn trên {vn(n_topic, 0)} câu hỏi; mỗi câu một lĩnh vực chính.', width=5400000),
    para('Vì câu hỏi trải đều nhiều lĩnh vực và đáp án là sự kiện cụ thể, một mô hình không thể chỉ dựa vào kiến thức chung '
         'của một lĩnh vực mà cần tìm đúng tài liệu chứa sự kiện được hỏi. Đây là lý do đề tài tập trung vào truy hồi tài liệu.'),
    heading(3, '1.3.3 Xử lý dữ liệu'),
    para('Bộ dữ liệu được xử lý qua năm bước trước khi huấn luyện: (1) chọn câu hỏi và chia tập train, dev, test như trên; '
         '(2) làm sạch văn bản các trang Wikipedia và loại trang trùng; (3) chia tài liệu thành đoạn 200 từ, chồng lấn 40 từ; '
         '(4) với tập train, tìm đoạn chứa đáp án và loại câu không tìm được hoặc vượt giới hạn 512 token của T5; (5) mã hóa '
         'các đoạn thành vector, lập chỉ mục FAISS và BM25. Tập dev và test không bị lọc theo độ khó để điểm số không bị nâng '
         'giả. Chi tiết từng bước ở mục 3.2, số lượng sau từng bước ở mục 4.1.'),
    heading(2, '1.4 Mô hình tổng thể của đề tài'),
    para('Mô hình của đề tài là toàn bộ các bước thực hiện, từ dữ liệu đến đánh giá và cải tiến, gồm bảy bước như hình dưới.'),
    figure('fig_overall_pipeline.png', 'Mô hình tổng thể của đề tài', 'Nguồn: Nhóm xây dựng.'),
    bold_lead('Bước 1 – Bộ dữ liệu:', 'tập con TriviaQA rc.wikipedia (mục 1.3).'),
    bold_lead('Bước 2 – Kiểm tra và tiền xử lý:', 'kiểm tra trùng lặp, độ dài và độ phủ đáp án; làm sạch, chia đoạn.'),
    bold_lead('Bước 3 – Offline (huấn luyện):', 'lập chỉ mục FAISS và BM25, huấn luyện các mô hình T5. Phần này chạy một '
              'lần trước khi có người dùng.'),
    bold_lead('Bước 4 – Online (kiểm thử):', 'người dùng nhập câu hỏi trên giao diện, hoặc hệ thống chạy 300 câu test; mỗi '
              'câu hỏi đi qua truy hồi và sinh câu trả lời.'),
    bold_lead('Bước 5 – Đánh giá:', 'EM, F1, Recall@k và mức hỗ trợ của nguồn.'),
    bold_lead('Bước 6 – Phân tích lỗi:', 'xác định lỗi nằm ở truy hồi, chọn context hay sinh câu trả lời.'),
    bold_lead('Bước 7 – Cải tiến:', 'từ lỗi tìm được, cải tiến Mô hình 3 rồi huấn luyện và kiểm thử lại.'),
    para('Truy hồi Dense, BM25 và Hybrid, T5, DistilBERT và reranker là các phương pháp được dùng trong các bước, không phải '
         'là mô hình của đề tài. Bảng dưới cho biết mỗi phương pháp được dùng trong mô hình nào; cơ sở lý thuyết của từng '
         'phương pháp ở Chương 2.'),
    caption('table', 'Các phương pháp và mô hình sử dụng'), methods_tbl, source('Nguồn: Nhóm tổng hợp.'),
    heading(2, '1.5 Ba mô hình của đề tài'),
    para('Đề tài so sánh ba mô hình. Cả ba nhận cùng dữ liệu đã xử lý và cùng câu hỏi, chỉ khác các bước biến câu hỏi thành '
         'câu trả lời.'),
    figure('fig_three_models.png', 'Các bước của ba mô hình', 'Nguồn: Nhóm xây dựng.'),
    bold_lead('Mô hình 1 – Generator không retrieval (T5 closed book):', 'dữ liệu đã xử lý → T5 closed book → câu trả lời. T5 '
              'được fine-tune chỉ với câu hỏi, không đọc tài liệu, nên phải trả lời bằng kiến thức đã nhớ trong tham số. Mô '
              'hình này cho biết hệ thống làm được đến đâu nếu không có truy hồi.'),
    bold_lead('Mô hình 2 – Retrieval-only / extractive baseline (Dense + DistilBERT):', 'dữ liệu đã xử lý → truy hồi Dense lấy 3 đoạn → '
              'DistilBERT trích span → câu trả lời. Câu trả lời luôn là một đoạn chữ có sẵn trong tài liệu.'),
    bold_lead('Mô hình 3 – RAG (Dense + T5):', 'dữ liệu đã xử lý → truy hồi Dense lấy 2 đoạn → T5 đọc câu hỏi cùng 2 đoạn và '
              'sinh câu trả lời → câu trả lời kèm nguồn. Đây là mô hình chính, áp dụng ý tưởng Retrieval-Augmented '
              'Generation [1].'),
    para('Ba mô hình nhận cùng một câu hỏi nhưng khác nhau ở thứ mà mô hình được đọc và thứ mà mô hình trả ra. Mô hình 1 chỉ '
         'đọc câu hỏi; Mô hình 2 và Mô hình 3 đọc thêm đoạn văn truy hồi. Mô hình 2 chỉ có thể chép nguyên một đoạn chữ trong '
         'đoạn văn, còn T5 của Mô hình 1 và Mô hình 3 tự sinh câu trả lời. Bảng dưới so sánh đầu vào và đầu ra của từng mô '
         'hình và của cả hệ thống.'),
    caption('table', 'Đầu vào và đầu ra của hệ thống và của từng mô hình'),
    table(['Mô hình', 'Đầu vào', 'Đầu ra', 'Kèm nguồn'],
          [['Hệ thống (giao diện demo)', 'Câu hỏi tiếng Anh do người dùng nhập; phương pháp truy hồi cho Mô hình 3',
            'Câu trả lời của cả ba mô hình đặt cạnh nhau, các đoạn nguồn; EM/F1 nếu câu thuộc tập dev', 'Có'],
           ['Mô hình 1: Generator không retrieval', 'Chỉ câu hỏi (context rỗng)',
            'Câu trả lời ngắn do T5 sinh từ kiến thức đã nhớ', 'Không'],
           ['Mô hình 2: Retrieval-only (extractive)', 'Câu hỏi và 3 đoạn văn Dense, mỗi đoạn ghép riêng với câu hỏi',
            'Một đoạn chữ (span) chép nguyên từ 1 trong 3 đoạn; có thể rỗng', 'Có (đoạn chứa span)'],
           ['Mô hình 3: RAG (Dense + T5)', 'Câu hỏi và 2 đoạn văn Dense nối thành một context tối đa 512 token',
            'Câu trả lời ngắn do T5 sinh dựa trên context', 'Có (các đoạn T5 đã đọc)']],
          [2300, 2850, 2805, 1400]),
    source('Nguồn: Cài đặt của nhóm; định dạng chuỗi đầu vào cụ thể của từng mô hình ở mục 3.4–3.6.'),
    heading(2, '1.6 Cải tiến Mô hình 3 (phần riêng)'),
    para('Ngoài ba mô hình so sánh chính, nhóm làm thêm một phần cải tiến riêng cho Mô hình 3, thiết kế từ kết quả phân '
         'tích lỗi của Mô hình 3. Mô hình 3 cải tiến giữ nguyên chunking và embedding/index; ở bước retrieval, Dense lấy 30 '
         'đoạn rồi một cross-encoder reranker chọn 2 đoạn tốt nhất; ở bước generation, T5 được huấn luyện lại trên chính '
         'context truy hồi thay vì chỉ trên đoạn chứa đáp án. Phần này không nằm trong so sánh ba mô hình: phương pháp được '
         'mô tả ở mục 3.7 và kết quả được so sánh riêng với Mô hình 3 ở mục 4.10.'),
    heading(2, '1.7 Mục tiêu và câu hỏi nghiên cứu'),
    para('Mục tiêu của đề tài là xây dựng và so sánh ba mô hình trên cùng dữ liệu, giải thích vì sao mô hình này tốt hơn mô '
         'hình kia, rồi cải tiến Mô hình 3 dựa trên phân tích lỗi. Năm câu hỏi nghiên cứu dưới đây định hướng các thực nghiệm.'),
    rq,
    para('Mọi câu hỏi nghiên cứu được trả lời trên cùng 300 câu test nội bộ đã khóa trước khi chạy; so sánh giữa hai mô hình '
         'dùng bootstrap theo cặp câu hỏi. Không dùng vài câu demo thuận lợi để thay kết quả trên toàn tập.'),
    heading(2, '1.8 Phạm vi nghiên cứu'),
    para('Đề tài giải bài toán trả lời ngắn bằng tiếng Anh trên kho tài liệu đóng, không phải tìm kiếm web trực tiếp hay hội '
         'thoại nhiều lượt. Tập test nội bộ được tách từ tập validation chính thức nên kết quả không so trực tiếp với bảng '
         'xếp hạng của TriviaQA đầy đủ [2]. Đồ án dùng mô hình nhỏ (T5-base, MiniLM) để chạy được trên GPU 6 GB và huấn '
         'luyện một lượt với seed 42.'),
    heading(2, '1.9 Tổ chức báo cáo'),
    para('Chương 2 trình bày cơ sở lý thuyết của các phương pháp và các công trình liên quan. Chương 3 mô tả chi tiết dữ liệu '
         'và tiền xử lý, quy trình offline (huấn luyện) và online (kiểm thử), ba mô hình, cấu hình huấn luyện và phương pháp '
         'đánh giá; phần cải tiến Mô hình 3 được mô tả riêng ở mục 3.7. Chương 4 trình bày kết quả của ba mô hình, so sánh '
         'và giải thích lý do khác biệt, phân tích lỗi; kết quả cải tiến được trình bày và so sánh riêng với Mô hình 3 ở cuối '
         'chương (mục 4.10). Chương 5 kết luận, nêu hạn chế và hướng phát triển.'),
]

# ================================================================ chapter 3: shorter, old 3.1-3.4 merged
set_runs(h3c, 'Chương 3 Mô hình và phương pháp thực hiện')
replace_in(p_formal, 'trên mẫu (mục 2.13)', 'trên mẫu (mục 2.13)')
set_col(io_spec[1], 2, ['Ví dụ (một câu trong tập dev)'])
set_runs(io_spec[2], 'Nguồn: Đặc tả của nhóm; câu ví dụ và đáp án chuẩn lấy từ tập dev. Đây là ví dụ định dạng, không phải '
                     'kết quả mô hình.')
for tr in io_sys[1].findall(TR)[4:8]:  # model rows: each model's input/output is given in its own section
    io_sys[1].remove(tr)
set_col(io_sys[1], 0, [None, None, None, None, 'Đánh giá'])
set_caption(io_sys[0], 'Đầu vào và đầu ra của các bước xử lý chung')
set_runs(io_sys[2], 'Nguồn: Cài đặt của nhóm.')
set_caption(fig_flow[1], 'Quy trình offline (huấn luyện) và online (kiểm thử) của các mô hình')
set_runs(fig_flow[2], 'Nguồn: Nhóm xây dựng từ cài đặt. Hàng offline dùng chung cho mọi mô hình có truy hồi.')
new_flow = image('fig_offline_online.png')
fig_flow = [new_flow, fig_flow[1], fig_flow[2]]  # the old picture stays in old3 and is removed
set_col(phases[1], 0, ['Mô hình', 'Mô hình 1: Generator không retrieval', 'Mô hình 2: Retrieval-only (extractive)', 'Mô hình 3: RAG (Dense + T5)'])
phases[1].remove(phases[1].findall(TR)[-1])  # improved model: described separately in 3.7
set_col(phases[1], 1, ['Pha offline (huấn luyện)'])
set_col(phases[1], 2, ['Pha online (kiểm thử, mỗi câu hỏi)'])
set_runs(phases[2], 'Nguồn: Cài đặt của nhóm. Biến thể Hybrid giống Mô hình 3 nhưng thay FAISS top 2 bằng RRF của Dense và BM25.')
set_runs(cmp_tbl[2], 'Nguồn: Cài đặt và nhật ký huấn luyện của nhóm.')
for tr in configs[1].findall(TR)[1:5]:  # only the configurations of the improvement study stay here
    configs[1].remove(tr)
config_rows = [
    ['Cấu hình', 'Mô hình và đầu vào', 'Vai trò'],
    ['Dense + T5 RAG', 'T5 RAG; câu hỏi và 2 đoạn Dense', 'Mô hình 3 (mốc so sánh)'],
    ['Reranker + T5 RAG', 'Dense 30 → reranker → 2 đoạn', 'Ablation 1 (chỉ thêm reranker)'],
    ['Dense + T5 cải tiến', 'T5 huấn luyện với context truy hồi; 2 đoạn Dense', 'Ablation 2 (chỉ thay T5)'],
    ['Reranker + T5 cải tiến', 'T5 cải tiến; 2 đoạn sau reranker', 'Mô hình 3 cải tiến']]
assert len(cells(configs[1])) == len(config_rows)
for col in range(3):
    set_col(configs[1], col, [r[col] for r in config_rows])
set_caption(configs[0], 'Các cấu hình được đánh giá trong phần cải tiến')
set_runs(configs[2], 'Nguồn: Thiết kế thực nghiệm của nhóm.')
set_runs(train_cfg[2], 'Nguồn: Cấu hình huấn luyện của nhóm.')
set_runs(metrics_tbl[2], 'Nguồn: Bộ đánh giá của nhóm.')
set_runs(p_lock, 'Mọi lựa chọn cấu hình của Mô hình 3 cải tiến dựa trên dev. Trước khi chạy test, nhóm ghi biên bản chốt gồm '
                 'bốn cấu hình (Mô hình 3, hai ablation và Mô hình 3 cải tiến), giả thuyết chính và mã băm dữ liệu, mô hình; '
                 'test chỉ chạy một lần và mọi kết quả đều được báo cáo. Lần chạy đầu dừng sau câu thứ nhất do lỗi đặt tên '
                 'biến; lỗi được sửa, ghi vào biên bản và toàn bộ được chạy lại với cấu hình không đổi.')

PIPE_HEAD = ['Bước', 'Dùng gì, làm gì', 'Đầu vào → đầu ra', 'Ví dụ với câu dev “… mostly which gas?” (đáp án Hydrogen)']
PIPE_W = [1550, 2650, 2400, 2755]
PIPE_SRC = ('Nguồn: Cài đặt và dữ liệu của nhóm; ví dụ là một câu trong tập dev, chỉ minh họa luồng dữ liệu, '
            'không phải kết quả đánh giá.')

chapter3 = [
    # ------------------------------------------------------------ 3.1 overview
    heading(2, '3.1 Tổng quan: đầu vào, đầu ra và các giai đoạn'),
    p_formal, io_spec,
    para('Để đi từ bộ dữ liệu gốc đến câu trả lời, hệ thống đi qua chín giai đoạn. Sáu giai đoạn đầu chuẩn bị dữ liệu và chỉ '
         'mục, dùng chung cho mọi mô hình; giai đoạn 7 là huấn luyện (offline), giai đoạn 8 là kiểm thử (online) và giai '
         'đoạn 9 là đánh giá. Bảng dưới cho biết đầu vào, cách xử lý và đầu ra của từng giai đoạn.'),
    caption('table', 'Đầu vào, xử lý và đầu ra của từng giai đoạn'),
    table(['Giai đoạn', 'Đầu vào', 'Xử lý', 'Đầu ra'],
          [['1. Thu thập', 'TriviaQA rc.wikipedia, phiên bản cố định', 'Đọc tuần tự, giữ bản ghi hợp lệ, bỏ câu trùng',
            '2.000 câu train ứng viên; 500 câu validation'],
           ['2. Chia tập', '500 câu validation', 'Sắp theo mã băm của “42:ID câu hỏi”', '200 câu dev, 300 câu test'],
           ['3. Làm sạch, tạo kho', 'Các trang Wikipedia đi kèm câu hỏi', 'Gộp khoảng trắng, gán ID theo mã băm, loại trùng',
            'Kho tài liệu; danh sách trang nguồn của mỗi câu'],
           ['4. Chia đoạn', 'Kho tài liệu', 'Cửa sổ 200 từ, dịch 160 từ', 'Các đoạn (ID, tiêu đề, văn bản, trang nguồn)'],
           ['5. Tạo dữ liệu huấn luyện', 'Câu train và các đoạn của trang nguồn', 'Tìm đoạn chứa đáp án; kiểm tra 512 token',
            'Bộ ba (câu hỏi, đoạn chứa đáp án, đáp án)'],
           ['6. Lập chỉ mục', 'Các đoạn', 'MiniLM mã hóa và chuẩn hóa; BM25 đếm từ', 'Chỉ mục FAISS và chỉ mục BM25'],
           ['7. Huấn luyện (offline)', 'Dữ liệu huấn luyện', 'Fine-tune ba bản T5', 'Ba checkpoint T5'],
           ['8. Kiểm thử (online)', 'Câu hỏi của người dùng hoặc tập test', 'Truy hồi, chọn context, sinh hoặc trích',
            'Câu trả lời và đoạn nguồn'],
           ['9. Đánh giá', 'Câu trả lời và đáp án chuẩn', 'Chuẩn hóa chuỗi, so khớp, đếm', 'EM, F1, recall, nhãn lỗi']],
          [2050, 2400, 2555, 2350]),
    source('Nguồn: Cài đặt của nhóm.'),
    para('Các mô hình dùng bốn mạng nơ-ron có sẵn trên Hugging Face, được cố định phiên bản để kết quả có thể chạy lại. Bảng '
         'dưới liệt kê từng thành phần và giới hạn đầu vào của nó; các giới hạn này quyết định phần văn bản mà mỗi mô hình '
         'thực sự nhìn thấy.'),
    caption('table', 'Các thành phần mạng nơ-ron và chỉ mục'),
    table(['Thành phần', 'Checkpoint', 'Kích thước và giới hạn', 'Dùng trong'],
          [['Bộ mã hóa câu', 'sentence-transformers/all-MiniLM-L6-v2', 'Khoảng 22,7 triệu tham số; vector 384 chiều; đọc '
            'tối đa 256 token', 'Mô hình 2, 3, 3 cải tiến'],
           ['Bộ sinh', 'google-t5/t5-base', 'Khoảng 220 triệu tham số; đầu vào tối đa 512 token, sinh tối đa 32 token',
            'Mô hình 1, 3, 3 cải tiến (ba bản fine-tune riêng)'],
           ['Bộ trích xuất', 'distilbert-base-cased-distilled-squad', 'Khoảng 66 triệu tham số; mỗi cặp câu hỏi – đoạn tối '
            'đa 512 token', 'Mô hình 2'],
           ['Reranker', 'cross-encoder/ms-marco-MiniLM-L6-v2', 'Khoảng 22,7 triệu tham số; mỗi cặp tối đa 512 token',
            'Mô hình 3 cải tiến'],
           ['Chỉ mục', 'FAISS IndexFlatIP; BM25Okapi', 'Một vector hoặc một túi từ cho mỗi đoạn', 'Truy hồi Dense; Hybrid']],
          [1700, 2950, 2905, 1800]),
    source('Nguồn: Thẻ mô hình trên Hugging Face và cấu hình của nhóm.'),
    para('Mỗi mô hình là một hệ thống NLP hoàn chỉnh, đi từ dữ liệu đã tiền xử lý (mục 3.2) đến câu trả lời đầu ra. Hình dưới '
         'tóm tắt baseline của từng mô hình theo bốn khâu chunking → embedding/index → retrieval → generation; Mô hình 1 bỏ '
         'qua ba khâu đầu. Các mục 3.4–3.7 trình bày baseline của từng mô hình theo từng bước. Ví dụ dùng chung là câu dev '
         '“In our solar system, the sun is composed of mostly which gas?”, đáp án chuẩn Hydrogen.'),
    figure('fig_pipelines.png', 'Baseline của từng mô hình theo bốn khâu', 'Nguồn: Nhóm xây dựng từ cài đặt.'),
    para('Mỗi mô hình có hai pha. Pha offline là phần huấn luyện, chạy một lần trước khi có người dùng; pha online là phần '
         'kiểm thử, chạy lại cho từng câu hỏi. Hình và bảng dưới tóm tắt hai pha của ba mô hình; các mục 3.4–3.6 mô tả từng '
         'mô hình, mục 3.7 trình bày riêng phần cải tiến.'),
    fig_flow, phases,

    # ------------------------------------------------------------ 3.2 shared preprocessing
    heading(2, '3.2 Tiền xử lý dữ liệu'),
    heading(3, '3.2.1 Dữ liệu gốc'),
    para('Nhóm dùng bộ dữ liệu TriviaQA, cấu hình rc.wikipedia, tải từ Hugging Face với phiên bản cố định. Bản gốc có ba '
         'tập: train 61.888 câu, validation 7.993 câu và test 7.701 câu; tập test chính thức không công bố đáp án nên không '
         'dùng để chấm điểm được. Mỗi bản ghi gồm: mã câu hỏi, câu hỏi tiếng Anh, đáp án chính kèm danh sách bí danh (alias) '
         'và các trang Wikipedia liên quan (tiêu đề và toàn văn).'),
    heading(3, '3.2.2 Dữ liệu nhóm sử dụng và mục đích từng tập'),
    para('Do giới hạn GPU 6 GB và thời gian thực hiện (mục 1.3.2), nhóm chỉ lấy một tập con cố định như bảng dưới.'),
    caption('table', 'Dữ liệu nhóm sử dụng và mục đích từng tập'),
    table(['Tập', 'Lấy từ', 'Số lượng', 'Dùng để'],
          [['Train', '2.000 câu hợp lệ đầu tiên của tập train gốc', '1.865 câu (sau khi lọc)',
            'Huấn luyện các T5 của Mô hình 1, Mô hình 3 (và Mô hình 3 cải tiến)'],
           ['Dev', 'Tập validation gốc', '200 câu', 'Chọn checkpoint theo dev loss, chọn cấu hình, phân tích lỗi'],
           ['Test', 'Tập validation gốc', '300 câu', 'Đánh giá cuối cùng; chỉ chạy một lần sau khi đã chốt cấu hình'],
           ['Kho tài liệu', 'Các trang Wikipedia đi kèm 2.500 câu trên', '3.157 trang, 90.667 đoạn',
            'Nguồn để truy hồi cho Mô hình 2 và Mô hình 3']],
          [1500, 2900, 1900, 3055]),
    source('Nguồn: Bản ghi dữ liệu của nhóm.'),
    para('Cách chia dev/test: từ tập validation, nhóm bỏ các câu trùng với train và các câu từng dùng trong bản demo cũ, lấy '
         '500 câu hợp lệ, rồi sắp xếp theo mã băm SHA-256 của chuỗi “42:<mã câu hỏi>”; 200 câu đầu làm dev, 300 câu sau làm '
         'test. Cách chia này ngẫu nhiên nhưng lặp lại được và không nhìn vào đáp án. Test được tách từ validation vì tập test '
         'gốc không có đáp án. Ba tập không có câu nào trùng nhau, kiểm tra theo cả mã và nội dung câu hỏi.'),
    heading(3, '3.2.3 Các bước xử lý trước khi đưa vào mô hình'),
    bold_lead('Bước 1 – Lọc bản ghi:', 'chỉ giữ câu có đủ câu hỏi, đáp án và ít nhất một trang Wikipedia có nội dung; bỏ câu '
              'trùng, so sánh sau khi chuẩn hóa câu hỏi (Unicode NFKC, chữ thường, gộp khoảng trắng).'),
    bold_lead('Bước 2 – Làm sạch và tạo kho tài liệu:', 'gộp mọi khoảng trắng liên tiếp (dấu cách, xuống dòng, tab) thành '
              'một dấu cách; mỗi trang nhận mã theo mã băm nội dung nên trang trùng chỉ giữ một bản. Kết quả là kho 3.157 '
              'trang; mỗi câu hỏi lưu danh sách trang nguồn của nó để tìm đoạn huấn luyện và đo recall.'),
    bold_lead('Bước 3 – Chia đoạn (chunking):', 'cắt mỗi trang thành đoạn 200 từ, đoạn sau chồng lên đoạn trước 40 từ để câu '
              'nằm ở ranh giới không bị mất; được 90.667 đoạn, mỗi đoạn giữ mã, tiêu đề trang và văn bản.'),
    bold_lead('Bước 4 – Chuẩn hóa đáp án:', 'theo bộ chấm chính thức của TriviaQA: chữ thường, thay dấu câu bằng dấu cách, bỏ '
              'mạo từ a, an, the, gộp khoảng trắng. Chuẩn hóa này dùng khi tìm đoạn chứa đáp án và khi chấm EM/F1.'),
    bold_lead('Bước 5 – Tạo dữ liệu huấn luyện (chỉ tập train):', 'với mỗi câu, tìm trong các trang nguồn đoạn đầu tiên chứa '
              'đáp án chính (gọi là đoạn chứa đáp án); 134 câu không tìm được bị loại, còn 1.866 câu. Sau đó ghép thử đầu vào '
              'T5; câu nào đáp án bị cắt khỏi giới hạn 512 token hoặc đáp án dài quá 32 token thì loại, còn 1.865 câu, dùng '
              'chung cho mọi T5. Dev và test không bị lọc để điểm số không bị nâng giả. Cách tìm đoạn bằng so khớp chuỗi là '
              'giám sát yếu: đoạn có chứa chuỗi đáp án nhưng chưa chắc nói đúng điều câu hỏi hỏi.'),
    bold_lead('Bước 6 – Mã hóa và lập chỉ mục:', 'MiniLM mã hóa mỗi đoạn (đọc tối đa 256 token) thành vector 384 chiều, chuẩn '
              'hóa về độ dài 1, rồi đưa vào chỉ mục FAISS IndexFlatIP; song song dựng chỉ mục BM25 trên cùng các đoạn cho '
              'truy hồi Hybrid.'),
    bold_lead('Bước 7 – Định dạng đầu vào cho từng mô hình:', 'dữ liệu sau các bước trên được đưa vào mô hình như bảng dưới.'),
    caption('table', 'Dữ liệu đưa vào từng mô hình sau tiền xử lý'),
    table(['Mô hình', 'Dữ liệu huấn luyện', 'Đầu vào đưa vào mô hình', 'Nhãn'],
          [['Mô hình 1: Generator không retrieval', '1.865 câu train', '“question: <câu hỏi> context: ” (context rỗng)',
            'Đáp án chính'],
           ['Mô hình 2: Retrieval-only (extractive)', 'Không huấn luyện (DistilBERT dùng sẵn)',
            'Khi kiểm thử: 3 cặp (câu hỏi, đoạn truy hồi)', '—'],
           ['Mô hình 3: RAG', '1.865 câu train và đoạn chứa đáp án',
            '“question: <câu hỏi> context: Source [1] | <tiêu đề> <đoạn>”', 'Đáp án chính'],
           ['Mô hình 3 cải tiến (phần riêng)', '1.865 câu train và 2 đoạn sau reranker',
            'Cùng mẫu với Mô hình 3, context là 2 đoạn truy hồi', 'Đáp án chính']],
          [2300, 2200, 3555, 1300]),
    source('Nguồn: Cài đặt của nhóm; số lượng sau từng bước được tổng hợp ở mục 4.1.'),

    # ------------------------------------------------------------ 3.3 shared training setup
    heading(2, '3.3 Cấu hình huấn luyện chung'),
    para('Ba bản T5 (của Mô hình 1, Mô hình 3 và Mô hình 3 cải tiến) đều được fine-tune từ cùng checkpoint t5-base với cùng '
         'seed 42, cùng danh sách câu train và cùng siêu tham số; chúng chỉ khác nhau ở phần context trong đầu vào. Ở mỗi bước, '
         'T5 nhận chuỗi đầu vào qua encoder, còn decoder được cho trước các token đúng của đáp án (teacher forcing) và học dự '
         'đoán token kế tiếp; hàm mất mát là cross-entropy trung bình trên các token của đáp án.'),
    train_cfg,
    para('Mỗi bước cập nhật dùng 16 câu (2 câu mỗi lần chạy, cộng dồn gradient 8 lần) để vừa bộ nhớ GPU 6 GB; với 1.865 câu, '
         'một epoch có 117 bước và ba epoch có 351 bước. Bộ tối ưu AdamW dùng learning rate 0,0003, weight decay 0,01 và cắt '
         'chuẩn gradient ở 1,0. Gradient checkpointing được bật để giảm bộ nhớ. Cuối mỗi epoch, chương trình tính dev loss '
         'trên 200 câu dev, lưu checkpoint và cuối cùng giữ checkpoint có dev loss thấp nhất. Nếu loss hoặc gradient không hữu '
         'hạn, chương trình dừng ngay. Lượt chạy thử FP16 gặp tràn số nên lượt chính dùng BF16. Huấn luyện chỉ thực hiện trên '
         'máy cục bộ; Google Colab chỉ dùng để chạy lại suy luận.'),

    # ------------------------------------------------------------ 3.4 model 1
    heading(2, '3.4 Mô hình 1: Generator không retrieval (T5 closed book)'),
    para('Mô hình Generator không retrieval chỉ đọc câu hỏi và trả lời bằng kiến thức nằm trong tham số của T5, không tìm '
         'tài liệu. Nó dùng cùng khởi tạo, cùng câu train và cùng cấu hình với mô hình RAG, nên khác biệt giữa hai mô hình '
         'chủ yếu do có hay không có context.'),
    heading(3, '3.4.1 Baseline'),
    bold_lead('Luồng xử lý:', 'dữ liệu đã tiền xử lý → tạo mẫu (câu hỏi, đáp án) → token hóa → fine-tune T5-base → chọn '
              'checkpoint theo dev loss → nhận câu hỏi mới → sinh câu trả lời → chấm EM/F1.'),
    bold_lead('Bước 1 – Nhận dữ liệu đã tiền xử lý:', 'lấy 1.865 câu train, 200 câu dev và 300 câu test từ mục 3.2, mỗi câu '
              'gồm câu hỏi và đáp án chính. Mô hình này không dùng kho tài liệu và chỉ mục.'),
    bold_lead('Bước 2 – Tạo mẫu huấn luyện:', 'mỗi câu train thành một cặp (đầu vào, nhãn). Đầu vào là “question: <câu hỏi> '
              'context: ” với phần context để trống, nhãn là đáp án chính. Ví dụ: (“question: Which William wrote the novel '
              'Lord Of The Flies? context: ”, “Golding”). Câu dev được tạo theo cùng cách.'),
    bold_lead('Bước 3 – Token hóa:', 'tokenizer SentencePiece của T5 đổi đầu vào thành dãy mã token (tối đa 512) và nhãn thành '
              'dãy mã token (tối đa 32).'),
    bold_lead('Bước 4 – Khởi tạo mô hình:', 'nạp checkpoint t5-base đã tiền huấn luyện (kiến trúc encoder–decoder, khoảng 220 '
              'triệu tham số).'),
    bold_lead('Bước 5 – Fine-tune:', 'encoder đọc đầu vào, decoder dự đoán lần lượt từng token của nhãn khi được cho trước các '
              'token đúng phía trước; hàm mất mát cross-entropy, AdamW với learning rate 0,0003, batch hiệu dụng 16, ba epoch '
              '(351 bước, mục 3.3).'),
    bold_lead('Bước 6 – Chọn mô hình:', 'cuối mỗi epoch tính dev loss trên 200 câu dev và giữ checkpoint có dev loss thấp nhất, '
              'được T5 closed book. Bước 1–6 là pha offline, làm một lần.'),
    bold_lead('Bước 7 – Suy luận:', 'với mỗi câu hỏi test hoặc câu người dùng nhập, ghép “question: <câu hỏi> context: ”, token '
              'hóa, encoder mã hóa rồi decoder sinh từng token bằng beam search 4 nhánh (phạt độ dài 0,8, cấm lặp cụm 3 token, '
              'tối đa 32 token mới).'),
    bold_lead('Bước 8 – Đầu ra:', 'nhánh có điểm cao nhất được giải mã thành chuỗi chữ, đó là câu trả lời; mô hình không trả '
              'nguồn. Ví dụ câu dev “In our solar system, the sun is composed of mostly which gas?” cho ra “Nitrogen”.'),
    bold_lead('Bước 9 – Đánh giá:', 'chuẩn hóa câu trả lời và so với đáp án chuẩn để tính EM/F1 (mục 3.8); kết quả ở Chương 4.'),

    # ------------------------------------------------------------ 3.5 model 2
    heading(2, '3.5 Mô hình 2: Retrieval-only / extractive baseline (Dense + DistilBERT)'),
    para('Mô hình Retrieval-only tìm đoạn văn bằng Dense rồi chép nguyên một cụm từ trong đoạn làm câu trả lời, không sinh chữ '
         'mới. DistilBERT dùng sẵn checkpoint đã tinh chỉnh trên SQuAD nên mô hình này không có bước huấn luyện.'),
    heading(3, '3.5.1 Baseline'),
    bold_lead('Luồng xử lý:', 'dữ liệu đã tiền xử lý → mã hóa các đoạn → lập chỉ mục FAISS → nạp DistilBERT → mã hóa câu hỏi → '
              'truy hồi 3 đoạn → trích span → câu trả lời → chấm EM/F1.'),
    bold_lead('Bước 1 – Nhận dữ liệu đã tiền xử lý:', 'lấy 90.667 đoạn của kho tài liệu (đã chia 200 từ, chồng lấn 40 từ) và '
              'các câu dev, test. Không dùng 1.865 câu train vì mô hình không huấn luyện thêm.'),
    bold_lead('Bước 2 – Mã hóa đoạn văn:', 'MiniLM đọc mỗi đoạn (tối đa 256 token), lấy trung bình các vector token rồi chuẩn '
              'hóa độ dài 1, được một vector 384 chiều. Ví dụ một đoạn của trang Solar System cho vector (−0,0438; −0,0279; '
              '−0,0169; 0,0278; …).'),
    bold_lead('Bước 3 – Lập chỉ mục:', 'đưa 90.667 vector vào FAISS IndexFlatIP theo đúng thứ tự đoạn, nên vị trí i trong chỉ '
              'mục ứng với đoạn thứ i (đoạn ví dụ nằm ở vị trí 62.172).'),
    bold_lead('Bước 4 – Nạp bộ đọc:', 'nạp checkpoint distilbert-base-cased-distilled-squad đã tinh chỉnh trên SQuAD v1.1. Bước '
              '1–4 là pha offline, làm một lần.'),
    bold_lead('Bước 5 – Mã hóa câu hỏi:', 'MiniLM đổi câu hỏi thành vector 384 chiều theo cùng cách với đoạn văn. Ví dụ câu hỏi '
              'về Mặt Trời cho vector (0,0037; 0,0707; −0,0317; 0,0233; …).'),
    bold_lead('Bước 6 – Truy hồi:', 'FAISS tính tích vô hướng (bằng cosine vì các vector đã chuẩn hóa) giữa vector câu hỏi và '
              '90.667 vector đoạn, lấy 3 đoạn điểm cao nhất. Ví dụ: Solar System 0,7058; Sun 0,6667; Sun 0,6352.'),
    bold_lead('Bước 7 – Ghép cặp và token hóa:', 'mỗi đoạn được ghép riêng với câu hỏi thành “[CLS] câu hỏi [SEP] đoạn văn '
              '[SEP]”, tối đa 512 token, không kèm tiêu đề trang.'),
    bold_lead('Bước 8 – Trích span:', 'DistilBERT cho mỗi token một điểm bắt đầu và một điểm kết thúc. Với mỗi đoạn, chọn span '
              'có tổng hai điểm cao nhất, nằm trong đoạn và dài tối đa 20 token; trong ba span của ba đoạn, giữ span điểm cao '
              'nhất nếu điểm lớn hơn 2, nếu không câu trả lời là chuỗi rỗng.'),
    bold_lead('Bước 9 – Đầu ra:', 'cụm từ chép nguyên văn từ đoạn là câu trả lời, ba đoạn đã đọc là nguồn. Ở ví dụ, cả ba đoạn '
              'đều có hydrogen và helium; DistilBERT trả “helium”.'),
    bold_lead('Bước 10 – Đánh giá:', 'tính EM/F1 với đáp án chuẩn như Mô hình 1.'),

    # ------------------------------------------------------------ 3.6 model 3
    heading(2, '3.6 Mô hình 3: RAG (Dense + T5)'),
    para('Mô hình RAG tìm hai đoạn văn liên quan, đặt chúng cạnh câu hỏi trong một đầu vào, rồi để T5 sinh câu trả lời. Phần '
         'truy hồi dùng chung chỉ mục FAISS với Mô hình 2; phần sinh là một bản T5-base được fine-tune riêng với context.'),
    heading(3, '3.6.1 Baseline'),
    bold_lead('Luồng xử lý:', 'dữ liệu đã tiền xử lý → tạo mẫu (câu hỏi + đoạn chứa đáp án, đáp án) → fine-tune T5-base → chọn '
              'checkpoint theo dev loss → nhận câu hỏi mới → truy hồi 2 đoạn → ghép context → T5 sinh câu trả lời → câu trả '
              'lời kèm nguồn → chấm EM/F1.'),
    bold_lead('Bước 1 – Nhận dữ liệu đã tiền xử lý:', 'lấy 1.865 câu train kèm đoạn chứa đáp án (mục 3.2.3, bước 5), 200 câu dev, '
              '300 câu test và chỉ mục FAISS 90.667 đoạn đã dựng ở Mô hình 2.'),
    bold_lead('Bước 2 – Tạo mẫu huấn luyện:', 'đầu vào là “question: <câu hỏi> context: Source [1] | <tiêu đề trang>” rồi xuống '
              'dòng và văn bản đoạn chứa đáp án; nhãn là đáp án chính. Ví dụ đầu vào “question: Which William wrote the novel '
              'Lord Of The Flies? context: Source [1] | Lord of the Flies …”, nhãn “Golding”.'),
    bold_lead('Bước 3 – Tạo dữ liệu dev:', 'mỗi câu dev được truy hồi Dense và lấy 2 đoạn đầu làm context, không dùng đoạn chứa '
              'đáp án, để dev loss phản ánh đúng điều kiện kiểm thử.'),
    bold_lead('Bước 4 – Token hóa và fine-tune:', 'token hóa như Mô hình 1 (đầu vào tối đa 512 token, nhãn tối đa 32 token) và '
              'fine-tune T5-base với cùng khởi tạo, seed và siêu tham số (mục 3.3).'),
    bold_lead('Bước 5 – Chọn mô hình:', 'giữ checkpoint có dev loss thấp nhất, được T5 RAG. Bước 1–5 là pha offline.'),
    bold_lead('Bước 6 – Mã hóa câu hỏi và truy hồi:', 'MiniLM mã hóa câu hỏi, FAISS lấy 30 đoạn điểm cao nhất, giữ 2 đoạn đầu. '
              'Ví dụ: Solar System (0,7058) có câu “… is composed of roughly 98% hydrogen and helium”, Sun (0,6667) có câu '
              '“The hydrogen and helium in the Sun were produced by Big Bang nucleosynthesis …”.'),
    bold_lead('Bước 7 – Ghép context:', 'tạo chuỗi “question: <câu hỏi> context: Source [1] | <tiêu đề 1>”, xuống dòng, văn bản '
              'đoạn 1, một dòng trống, rồi “Source [2] | <tiêu đề 2>” và văn bản đoạn 2.'),
    bold_lead('Bước 8 – Token hóa và cắt:', 'token hóa với giới hạn 512 token, phần dư ở cuối bị cắt; chương trình dùng vị trí ký '
              'tự của từng token để lưu đúng phần context còn nhìn thấy. Ở ví dụ, đoạn 2 chỉ còn 1.033 trên 1.274 ký tự.'),
    bold_lead('Bước 9 – Sinh câu trả lời:', 'T5 RAG sinh bằng beam search 4 nhánh như Mô hình 1.'),
    bold_lead('Bước 10 – Đầu ra:', 'câu trả lời kèm phần context đã đọc và nguồn Source [1], Source [2]. Ở ví dụ, context có cả '
              'hydrogen và helium nhưng T5 RAG trả “Helium”.'),
    bold_lead('Bước 11 – Đánh giá:', 'tính EM/F1, recall truy hồi và xếp câu sai vào nhóm lỗi (mục 3.8).'),
    bold_lead('Hai biến thể dùng để phân tích:', 'biến thể Hybrid thay bước 6 bằng xếp hạng RRF của Dense và BM25 (điểm của mỗi '
              'đoạn bằng tổng 1/(60 + thứ hạng) trên hai danh sách); biến thể bỏ context bỏ bước 6–8, đưa câu hỏi với context '
              'rỗng vào cùng T5 RAG.'),

    # ------------------------------------------------------------ 3.7 improved model 3
    heading(2, '3.7 Cải tiến Mô hình 3 (phần riêng): reranker và T5 huấn luyện với context truy hồi'),
    para('Phần cải tiến được làm riêng, không thuộc ba mô hình so sánh chính; kết quả được so sánh riêng với RAG ở mục 4.10. '
         'Bản cải tiến sửa hai điểm yếu của RAG: T5 chỉ đọc 2 đoạn đầu trong 512 token nên thứ tự xếp hạng quyết định bằng '
         'chứng, và T5 RAG học với đoạn chứa đáp án nhưng kiểm thử với đoạn truy hồi có thể lẫn đoạn gây nhiễu (mục 2.11). '
         'Chỉ mục, mẫu đầu vào, giới hạn 512 token và siêu tham số giữ nguyên.'),
    heading(3, '3.7.1 Baseline'),
    bold_lead('Luồng xử lý:', 'dữ liệu đã tiền xử lý → truy hồi 30 đoạn cho câu train → reranker xếp hạng lại → chọn context huấn '
              'luyện → fine-tune T5-base → chọn checkpoint → nhận câu hỏi mới → truy hồi 30 đoạn → reranker → 2 đoạn đầu → T5 '
              'cải tiến sinh câu trả lời → chấm EM/F1.'),
    bold_lead('Bước 1 – Nhận dữ liệu đã tiền xử lý:', 'giống RAG: 1.865 câu train kèm đoạn chứa đáp án, 200 câu dev, 300 câu test '
              'và chỉ mục FAISS.'),
    bold_lead('Bước 2 – Truy hồi cho câu train và dev:', 'mỗi câu được Dense lấy 30 đoạn như ở bước 6 của RAG.'),
    bold_lead('Bước 3 – Xếp hạng lại:', 'cross-encoder ms-marco-MiniLM-L6-v2 đọc từng cặp (câu hỏi, tiêu đề + văn bản đoạn) cùng '
              'lúc, tối đa 512 token, cho một điểm liên quan; 30 đoạn được sắp lại theo điểm này, hai đoạn bằng điểm giữ thứ tự '
              'Dense.'),
    bold_lead('Bước 4 – Chọn context huấn luyện:', 'nếu đáp án đã nằm trong phần nhìn thấy của 2 đoạn đầu sau xếp hạng lại thì '
              'dùng nguyên 2 đoạn đó; nếu không, ghép đoạn chứa đáp án với đoạn truy hồi tốt nhất không phải nó (đoạn gây '
              'nhiễu), thứ tự hai đoạn ngẫu nhiên với seed 42. Câu dev dùng đúng 2 đoạn đầu sau xếp hạng lại.'),
    bold_lead('Bước 5 – Fine-tune và chọn mô hình:', 'tạo mẫu “question: … context: Source [1] | … Source [2] | …”, token hóa và '
              'fine-tune T5-base giống RAG, giữ checkpoint dev loss thấp nhất, được T5 cải tiến. Bước 1–5 là pha offline.'),
    bold_lead('Bước 6 – Truy hồi và xếp hạng lại câu hỏi mới:', 'MiniLM + FAISS lấy 30 đoạn, cross-encoder chấm lại 30 cặp và '
              'giữ 2 đoạn đầu. Ở ví dụ, một đoạn trang Solar System (“… Jupiter and Saturn are composed mainly of gases … such '
              'as hydrogen, helium, and neon …”) từ hạng Dense 8 lên hạng 1 với điểm 6,16; đoạn Dense hạng 1 xuống hạng 2.'),
    bold_lead('Bước 7 – Ghép context, token hóa và sinh:', 'giống bước 7–9 của RAG nhưng dùng T5 cải tiến.'),
    bold_lead('Bước 8 – Đầu ra:', 'câu trả lời kèm context đã đọc và nguồn. Ở ví dụ, T5 cải tiến trả “Hydrogen”; cùng hai đoạn '
              'đó, T5 RAG cũ vẫn trả “Helium”.'),
    bold_lead('Bước 9 – Đánh giá:', 'tính EM/F1 và so sánh riêng với RAG trên cùng 300 câu test (mục 4.10).'),
    para('Để biết đóng góp của từng thành phần, nhóm đánh giá thêm hai cấu hình ablation: chỉ thêm reranker (giữ T5 RAG) và chỉ '
         'thay T5 (giữ Dense). Trên tập dev, nhóm chạy thêm ablation số đoạn đưa vào T5 (1, 2, 3) và giới hạn token (512, 1024).'),
    cmp_tbl, configs,

    # ------------------------------------------------------------ 3.8 evaluation
    heading(2, '3.8 Phương pháp đánh giá'),
    p_metrics_intro, metrics_tbl,
    bold_lead('Chấm câu trả lời.', 'Câu trả lời và đáp án được chuẩn hóa (chữ thường, bỏ dấu câu, bỏ mạo từ a, an, the, gộp '
              'khoảng trắng). EM bằng 1 nếu hai chuỗi giống hệt; F1 tính trên các từ chung (precision = số từ chung / số từ '
              'của câu trả lời, recall = số từ chung / số từ của đáp án); lấy giá trị lớn nhất trên các đáp án tham chiếu. Ví '
              'dụ “The Hydrogen gas” với đáp án “Hydrogen”: EM = 0, F1 = 2 × 0,5 × 1 / 1,5 ≈ 0,67.'),
    bold_lead('Hai cách chấm.', 'official chấp nhận đáp án chính và mọi alias của TriviaQA; canonical chỉ chấp nhận đáp án '
              'chính. Báo cáo dùng official làm chỉ số chính và báo canonical để đối chiếu.'),
    bold_lead('Đánh giá truy hồi.', 'doc hit@k: có ít nhất một trang nguồn của câu hỏi trong k đoạn đầu; doc recall@k: tỷ lệ '
              'trang nguồn tìm lại được; answer recall@k: chuỗi đáp án xuất hiện trong k đoạn đầu. Trang nguồn là các trang '
              'Wikipedia đi kèm câu hỏi trong TriviaQA.'),
    bold_lead('Phân loại lỗi.', 'mỗi câu sai được xếp vào một nhóm theo thứ tự: chuỗi đáp án có trong phần mô hình đã đọc → '
              '“sinh sai dù context có đáp án”; kho không chứa đáp án → “kho thiếu đáp án”; 5 đoạn truy hồi đầu không có đáp án '
              '→ “truy hồi trượt”; còn lại → “chọn hoặc cắt context”. Đây là phân loại theo chuỗi, chưa xác nhận nguyên nhân về '
              'nghĩa.'),
    bold_lead('Độ tin cậy của so sánh.', 'chênh lệch giữa hai mô hình được ước lượng bằng paired bootstrap 2.000 lần theo câu '
              'hỏi (seed 42) với khoảng tin cậy 95%; khoảng không chứa 0 thì chênh lệch được xem là đáng tin. Mọi lựa chọn cấu '
              'hình làm trên dev; trước khi chạy test, nhóm ghi biên bản chốt cấu hình và chỉ chạy test một lần.'),
    bold_lead('Mức hỗ trợ của nguồn.', 'trên mẫu 50 câu test, bộ chấm tự động đọc câu hỏi, câu trả lời và context đã dùng '
              '(không xem đáp án chuẩn) rồi gán supported, unsupported hoặc unclear cho câu trả lời và cho từng đoạn nguồn. Bộ '
              'chấm thứ nhất chấm RAG với truy hồi Dense và Hybrid; bộ chấm thứ hai (Claude Opus 5.5) chấm RAG và RAG cải '
              'tiến; câu trả lời được xáo thứ tự và ẩn tên hệ. Chưa có nhãn của người chấm.'),
    bold_lead('Chi phí.', 'thời gian suy luận đo trên GPU RTX 3050, batch 1, 100 câu test; đo riêng từng thành phần rồi cộng '
              'theo cấu trúc của mỗi mô hình.'),
]

chapter1, chapter3 = flat(chapter1), flat(chapter3)
reused = {id(el) for el in chapter1 + chapter3}
for el in old1 + old3:
    if id(el) not in reused:
        el.getparent().remove(el)
after(h1, *chapter1)
after(h3c, *chapter3)

# ================================================================ chapter 2: theory stays; only names change
set_runs(find('2.10 Mô hình RAG của Lewis'), '2.10 Mô hình RAG (Retrieval-Augmented Generation)')
related = cap_of('Công trình liên quan và liên hệ với đồ án').getnext()
set_col(related, 2, [None, 'Khung retriever–reader của Mô hình 2', None, None, 'Mô hình 1',
                     'Ý tưởng nền tảng của Mô hình 3', None, 'Cải tiến 1 của Mô hình 3', 'Cải tiến 2 của Mô hình 3'])

# ================================================================ chapter 4
t17 = cap_of('Kết quả fine tuning của hai T5')
set_caption(t17, 'Kết quả fine-tune của các T5')
set_col(t17.getnext(), 0, ['Mô hình', 'T5 closed book (Mô hình 1)', 'T5 RAG (Mô hình 3)', 'T5 cải tiến'])

set_runs(find('4.3 Kết quả mô hình baseline'), '4.3 Kết quả của ba mô hình')
t18 = cap_of('Điểm answer trên test theo hai answer policy')
set_caption(t18, 'Điểm EM và F1 trên test theo hai cách chấm')
set_col(t18.getnext(), 0, [None, 'Mô hình 1: Generator không retrieval', 'Mô hình 2: Retrieval-only (extractive)', 'Mô hình 3: RAG (Dense + T5)',
                           'Mô hình 3, truy hồi Hybrid', 'Mô hình 3 bỏ context'])
set_runs(find('Dense RAG đạt official EM 57,67%'),
         f'Trong ba mô hình, Mô hình 3 đạt official EM {pct(m3["em"])}% và F1 {pct(m3["f1"])}%, cao nhất; Mô hình 2 đạt EM '
         f'{pct(m2["em"])}%, còn Mô hình 1 chỉ đạt {pct(m1["em"])}%. Khi đổi bộ truy hồi sang Hybrid, Mô hình 3 đạt 56,33%; '
         'khi bỏ context, cùng checkpoint chỉ còn 6,67%. Lý do của các chênh lệch được phân tích ở mục 4.4; kết quả cải '
         'tiến Mô hình 3 được trình bày riêng ở mục 4.10.')

set_runs(find('4.4 Kết quả mô hình nhóm đề xuất'), '4.4 Kết quả Mô hình 3 cải tiến và ablation')
set_runs(find('Các cấu hình dưới đây chạy trên cùng 300 câu test'),
         'Các cấu hình dưới đây chạy trên cùng 300 câu test theo biên bản chốt trước. Mô hình 3 khi chạy lại trong lượt này '
         'cho 300/300 đáp án trùng với kết quả ở mục 4.3, nên các con số so sánh trực tiếp được với nhau.')
t20 = cap_of('Kết quả test của mô hình đề xuất và hai ablation')
set_caption(t20, 'Kết quả test của Mô hình 3 cải tiến và hai ablation')
set_col(t20.getnext(), 0, [None, 'Mô hình 3: Dense + T5 RAG', 'Ablation 1: Reranker + T5 RAG', 'Ablation 2: Dense + T5 cải tiến',
                           'Mô hình 3 cải tiến: Reranker + T5 cải tiến'])
old_results = fig_parts('Official EM và F1 trên test của mọi mô hình')
old_results[0].addprevious(image('fig_results_test.png'))
old_results[0].getparent().remove(old_results[0])

# ---- 4.5: comparison with reasons
set_runs(find('4.5 So sánh tổng hợp các mô hình'), '4.4 So sánh ba mô hình')
t23 = cap_of('So sánh tổng hợp trên 300 câu test').getnext()
for tr in t23.findall(TR)[4:]:  # variants, ablations and the improved model are compared in 4.10
    t23.remove(tr)
set_col(t23, 0, ['STT', '1', '2', '3'])
set_col(t23, 1, ['Mô hình', 'Generator không retrieval (T5)', 'Retrieval-only (Dense + DistilBERT)', 'RAG (Dense + T5)'])
set_caption(cap_of('So sánh tổng hợp trên 300 câu test'), 'So sánh ba mô hình trên 300 câu test')
set_col(t23, 4, ['ΔEM so với Mô hình 3 [CI 95%]'])
set_runs(find('Nguồn: [E3], [E9]; official policy, n = 300, paired'),
         'Nguồn: Kết quả thực nghiệm của nhóm; cách chấm official, n = 300, paired bootstrap 2.000 lần, seed 42.')
p426 = find('Mô hình đề xuất có EM và F1 cao nhất.')
set_runs(p426, f'Thứ tự chung là Mô hình 1 < Mô hình 2 < Mô hình 3. Mô hình 3 có EM và F1 cao nhất trong ba mô hình: hơn '
               f'Mô hình 1 {vn(100 * B13["delta"])} điểm EM, CI 95% {ci(B13)}, và hơn Mô hình 2 {vn(100 * B23["delta"])} '
               f'điểm EM, CI {ci(B23)}. Bảng dưới đối chiếu từng câu giữa các cặp mô hình; các mục 4.4.2–4.4.4 dùng bảng này '
               'để giải thích lý do. Kết luận thuộc một lượt huấn luyện (seed 42) trên kho tài liệu đóng; CI chỉ phản ánh biến '
               'thiên theo câu hỏi. Kết quả cải tiến Mô hình 3 được so sánh riêng ở mục 4.10.')
pair_tbl = table(
    ['Cặp so sánh (A → B)', 'Cả hai đúng', 'Chỉ A đúng', 'Chỉ B đúng', 'Cả hai sai', 'ΔEM của B so với A [CI 95%]'],
    [['Mô hình 1 → Mô hình 2', *map(str, P12), f'{signed(100 * B12["delta"])} {ci(B12)}'],
     ['Mô hình 1 → Mô hình 3', *map(str, P13), f'{signed(100 * B13["delta"])} {ci(B13)}'],
     ['Mô hình 2 → Mô hình 3', *map(str, P23), f'{signed(100 * B23["delta"])} {ci(B23)}']],
    [2655, 1050, 1050, 1050, 1050, 2500], center_cols=(1, 2, 3, 4, 5))

h451 = find('4.5.1 Hiệu quả của RAG so với hai baseline')
set_runs(h451, '4.4.2 Vai trò của tài liệu truy hồi')
for prefix in ('Trên test, Dense RAG đạt 173/300', 'Khoảng tin cậy 95% của chênh Dense–extractive', 'Tuy vậy, không thể suy từ kết quả'):
    el = find(prefix)
    el.getparent().remove(el)
for el in tbl_parts('Chênh lệch official EM và bất định trên test'):
    nxt = el.getnext()
    el.getparent().remove(el)
blank = h451.getnext()
while is_blank(blank):  # spacer left behind by the removed table
    nxt = blank.getnext()
    blank.getparent().remove(blank)
    blank = nxt

after(p426, caption('table', 'Đối chiếu từng câu giữa ba mô hình trên 300 câu test'), pair_tbl,
      source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, paired bootstrap 2.000 lần, seed 42.'),
      *figure('fig_pairwise.png', 'Số câu đúng/sai theo từng cặp mô hình trên 300 câu test',
              'Nguồn: Kết quả thực nghiệm của nhóm; official EM. Mỗi thanh chia 300 câu theo việc mô hình trước và mô hình '
              'sau trả lời đúng hay sai.'))

topic_rows = []
per = AN['per_topic']
for name, v in sorted(per.items(), key=lambda kv: -kv[1]['n']):
    topic_rows.append([name, str(v['n'])] + [vn(100 * v[k] / v['n'], 1) for k in ('generator_only', 'retrieval_only', 'rag_full')])
topic_rows.append(['Toàn bộ test', '300'] + [vn(100 * sum(EM[k]) / 300, 1) for k in ('generator_only', 'retrieval_only', 'rag_full')])
topic_tbl = table(['Lĩnh vực', 'Số câu', 'Mô hình 1', 'Mô hình 2', 'Mô hình 3'], topic_rows,
                  [3155, 1300, 1600, 1650, 1650], center_cols=(1, 2, 3, 4))
best = sum(1 for v in per.values() if v['rag_full'] >= max(v['generator_only'], v['retrieval_only']))
lost = [k for k, v in per.items() if v['rag_full'] < v['retrieval_only']]
def dcount(x):
    return '0' if x == 0 else (f'+{x}' if x > 0 else f'−{-x}')


imp_rows = [[k, str(v['n']), str(v['rag_full']), str(v['improved']), dcount(v['improved'] - v['rag_full'])]
            for k, v in sorted(per.items(), key=lambda kv: -kv[1]['n'])]
imp_rows.append(['Toàn bộ test', '300', str(sum(EM['rag_full'])), str(sum(EM['improved'])),
                 dcount(sum(EM['improved']) - sum(EM['rag_full']))])
imp_topic_tbl = table(['Lĩnh vực', 'Số câu', 'Mô hình 3 (câu đúng)', 'Mô hình 3 cải tiến (câu đúng)', 'Chênh lệch'], imp_rows,
                      [2955, 1100, 1800, 2200, 1300], center_cols=(1, 2, 3, 4))
imp_best = sum(1 for v in per.values() if v['improved'] >= v['rag_full'])
film = per['Điện ảnh, truyền hình']

after(h451,
      para(f'Mô hình 3 trả lời đúng {P13[2]} câu mà Mô hình 1 sai, trong khi chiều ngược lại chỉ có {P13[1]} câu. Hai mô hình '
           'dùng cùng T5-base, cùng 1.865 câu huấn luyện và cùng cấu hình; khác biệt chính là Mô hình 3 có đoạn văn trong đầu '
           f'vào (khi huấn luyện là đoạn chứa đáp án, khi kiểm thử là hai đoạn truy hồi). Vì vậy chênh lệch {signed(100 * B13["delta"])} điểm EM đến từ việc có hay không có bằng chứng trong '
           f'đầu vào. Mô hình 2 cũng có retrieval và hơn Mô hình 1 theo cùng lý do: đúng {P12[2]} câu mà Mô hình 1 sai, ngược '
           f'lại chỉ {P12[1]} câu. Có hai lý do cụ thể.'),
      para('Thứ nhất, kiến thức cần cho câu hỏi không nằm sẵn trong tham số. Câu hỏi TriviaQA hỏi các sự kiện cụ thể, khoảng '
           '88% đáp án là tên riêng và trải trên nhiều lĩnh vực (mục 1.3). T5-base fine-tune trên 1.865 câu chỉ học được định '
           'dạng câu trả lời, không học thêm được các sự kiện của 300 câu test. Mô hình 1 thường sinh đúng loại thực thể nhưng '
           'sai thực thể; ví dụ với câu hỏi về loài chim có các loài Gentoo, Adelie và Macaroni, Mô hình 1 trả “Macaroni” '
           '(mục 4.5.4).'),
      para('Thứ hai, nhiệm vụ của bộ sinh đổi từ nhớ lại sang đọc và chép. Khi context chứa đáp án, T5 chỉ cần xác định đúng '
           'cụm từ trong đoạn văn rồi sinh lại. Khi bỏ context khỏi chính checkpoint của Mô hình 3, EM giảm từ 57,67% xuống '
           '6,67% (mục 4.3.3), gần mức của Mô hình 1. Như vậy gần như toàn bộ câu trả lời đúng của Mô hình 3 dựa vào đoạn văn '
           'truy hồi, không dựa vào kiến thức trong tham số. Hình dưới đặt ba con số này cạnh nhau.'),
      *figure('fig_context.png', 'Ảnh hưởng của context truy hồi đến official EM',
              'Nguồn: Kết quả thực nghiệm của nhóm; n = 300 câu test. “RAG bỏ context” dùng đúng checkpoint của RAG nhưng '
              'để trống phần context.', width=5000000),
      heading(3, '4.4.3 Cách đọc bằng chứng của Retrieval-only và RAG'),
      para('Mô hình 2 và Mô hình 3 dùng cùng bộ truy hồi Dense trên cùng chỉ mục; khác nhau ở bộ đọc. Mô hình 2 đọc ba đoạn và '
           'trích span bằng DistilBERT; Mô hình 3 đọc hai đoạn và sinh câu trả lời bằng T5. Mô hình 2 có lợi thế về bằng chứng: '
           f'chuỗi đáp án xuất hiện trong phần context nó đọc ở {in_ctx2}/300 câu, so với {in_ctx3}/300 câu của Mô hình 3. Dù '
           f'vậy, Mô hình 3 vẫn đúng nhiều hơn {P23[2] - P23[1]} câu ({P23[2]} câu chỉ Mô hình 3 đúng, {P23[1]} câu chỉ Mô hình 2 '
           'đúng). Lợi thế của Mô hình 3 vì vậy nằm ở cách đọc bằng chứng, thể hiện trong bảng dưới.'),
      caption('table', 'Hành vi của bộ đọc trong Mô hình 2 và Mô hình 3 trên 300 câu test'),
      table(['Chỉ số', 'Mô hình 2 (DistilBERT)', 'Mô hình 3 (T5)'],
            [['Câu có chuỗi đáp án trong context được đọc', str(in_ctx2), str(in_ctx3)],
             ['Trả lời đúng (EM) trong các câu đó', f'{hit2}/{in_ctx2} = {pct(hit2 / in_ctx2)}%', f'{hit3}/{in_ctx3} = {pct(hit3 / in_ctx3)}%'],
             ['Đầu ra rỗng', str(AN['extractive_empty']), '0'],
             ['Đúng một phần (F1 > 0 nhưng EM = 0)', str(AN['partial_match']['retrieval_only']), str(AN['partial_match']['rag_full'])],
             [f'Độ dài câu trả lời trung bình (từ; đáp án chuẩn {vn(AN["avg_gold_words"])})',
              vn(AN['avg_pred_words']['retrieval_only']), vn(AN['avg_pred_words']['rag_full'])]],
            [4555, 2400, 2400], center_cols=(1, 2)),
      source('Nguồn: Kết quả thực nghiệm của nhóm; cách chấm official; “có chuỗi đáp án” là kiểm tra chuỗi sau chuẩn hóa.'),
      *figure('fig_reader.png', 'Cách bộ đọc của Retrieval-only và RAG dùng bằng chứng',
              'Nguồn: Kết quả thực nghiệm của nhóm; (a) tính trên các câu mà phần context đã đọc có chuỗi đáp án '
              '(250 câu với Retrieval-only, 229 câu với RAG); (b) đếm trên 300 câu test.'),
      para(f'Lý do thứ nhất: khi bằng chứng đã có trong context, T5 dùng nó tốt hơn ({pct(hit3 / in_ctx3)}% so với '
           f'{pct(hit2 / in_ctx2)}%). DistilBERT chấm span trên từng đoạn riêng rồi chọn span có tổng điểm cao nhất; điểm của '
           'các đoạn khác nhau không được hiệu chuẩn để so với nhau, nên một span sai ở đoạn có điểm cao có thể thắng span đúng '
           'ở đoạn khác. T5 nhận câu hỏi và cả hai đoạn trong cùng một đầu vào, nên cơ chế attention so sánh được các ứng viên '
           'giữa hai đoạn.'),
      para(f'Lý do thứ hai: DistilBERT chỉ được huấn luyện trên SQuAD, chưa học định dạng đáp án của TriviaQA. Mô hình 2 có '
           f'{AN["extractive_empty"]} câu trả rỗng vì không span nào vượt ngưỡng và {AN["partial_match"]["retrieval_only"]} câu '
           'lệch biên span (dư hoặc thiếu từ); câu trả lời trung bình dài '
           f'{vn(AN["avg_pred_words"]["retrieval_only"])} từ, dài hơn đáp án chuẩn. T5 của Mô hình 3 được fine-tune trên 1.865 '
           f'câu TriviaQA nên sinh câu trả lời ngắn đúng dạng (trung bình {vn(AN["avg_pred_words"]["rag_full"])} từ) và không '
           f'bao giờ trả rỗng. Trong {AN["rag_wins_over_ext"]["n"]} câu chỉ Mô hình 3 đúng, Mô hình 2 trả rỗng ở '
           f'{AN["rag_wins_over_ext"]["ext_empty"]} câu, đúng một phần ở {AN["rag_wins_over_ext"]["ext_partial"]} câu và chọn '
           f'nhầm thực thể khác ở {AN["rag_wins_over_ext"]["ext_other_entity"]} câu.'),
      para(f'Ngược lại, Mô hình 2 đúng ở {P23[1]} câu mà Mô hình 3 sai; một nguyên nhân khả dĩ là Mô hình 2 đọc ba đoạn, mỗi '
           'đoạn có ngân sách 512 token riêng, trong khi T5 chỉ đọc trọn đoạn thứ hai ở 6,3% số câu (mục 4.1). CI 95% của '
           f'chênh lệch Mô hình 3 so với Mô hình 2 là {ci(B23)} điểm, còn chứa 0, nên ưu thế của Mô hình 3 là có nhưng chưa '
           'chắc chắn về thống kê.'),
      heading(3, '4.4.4 Kết quả theo lĩnh vực câu hỏi'),
      para('Bảng dưới chia 300 câu test theo lĩnh vực đã gán ở mục 1.3 và cho official EM của ba mô hình.'),
      caption('table', 'Official EM (%) trên test theo lĩnh vực câu hỏi'), topic_tbl,
      source('Nguồn: Kết quả thực nghiệm của nhóm; mỗi câu test thuộc một lĩnh vực chính.'),
      *figure('fig_topic3.png', 'Official EM theo lĩnh vực của ba mô hình',
              'Nguồn: Kết quả thực nghiệm của nhóm; mỗi lĩnh vực có 28–58 câu test.'),
      para(f'Mô hình 3 cao nhất hoặc bằng cao nhất ở {best}/8 lĩnh vực; riêng {", ".join(x.lower() for x in lost)} Mô hình 2 '
           'đúng nhiều hơn vài câu. Mô hình 1 thấp ở mọi lĩnh vực và bằng 0% ở điện ảnh – truyền hình và nghệ thuật – âm '
           'nhạc, những lĩnh vực cần tên riêng rất cụ thể; điểm cao nhất của Mô hình 1 là địa lý, nơi tên quốc gia, thành phố '
           'phổ biến trong dữ liệu tiền huấn luyện. Hai mô hình có retrieval đều vượt xa Mô hình 1 ở mọi lĩnh vực, cho thấy lợi '
           'ích của việc tìm tài liệu không phụ thuộc vào chủ đề. Mỗi lĩnh vực chỉ có 28–58 câu, nên chênh lệch vài câu giữa '
           'Mô hình 2 và Mô hình 3 trong một lĩnh vực không đủ để kết luận riêng cho lĩnh vực đó.'))

set_runs(find('4.5.2 Hybrid cải thiện retrieval'), '4.3.2 Biến thể RAG dùng truy hồi Hybrid')
set_runs(find('4.5.3 Ablation bỏ context'), '4.3.3 Bỏ context khỏi RAG và ảnh hưởng của cách chấm')

# ---- 4.6-4.11
t28 = cap_of('Các câu dev minh họa khác biệt giữa các cấu hình').getnext()
for k, tcs in enumerate(cells(t28)):
    ps = tcs[0].findall(P)
    if k == 0:
        set_cell(tcs[0], 'Câu hỏi (dev)', center=True)
    elif text(tcs[0]).startswith('qb_'):
        set_cell(tcs[0], re.sub(r'^qb_\d+\s*/?\s*', '', text(tcs[0])))
set_col(cap_of('Đầu ra và điểm của cùng câu hỏi Gentoo').getnext(), 0,
        [None, 'Mô hình 1', 'Mô hình 2', 'Mô hình 3', 'Mô hình 3 với Hybrid', 'Mô hình 3 bỏ context'])
set_runs(find('4.7 Kết quả cải tiến và phân tích'), '4.7 Kết quả cải tiến Mô hình 3 và phân tích')
for title, png in (('Phân rã kết quả trên test của mô hình bài báo', 'fig_error_shift.png'),
                   ('So sánh official EM và F1 trên test', 'fig_frozen_scores.png'),
                   ('EM theo cấu hình và chính sách chấm đáp án', 'fig_policy.png')):
    old_img = fig_parts(title)[0]
    old_img.addprevious(image(png))
    old_img.getparent().remove(old_img)
t32 = cap_of('Thời gian suy luận mỗi câu của từng hệ').getnext()
t32.remove(t32.findall(TR)[-1])  # the improved model's cost is reported in 4.10.5
set_col(t32, 0, ['Mô hình', 'Mô hình 1: Generator không retrieval', 'Mô hình 2: Retrieval-only (extractive)', 'Mô hình 3: Dense + T5',
                 'Mô hình 3, truy hồi Hybrid'])
t31 = cap_of('Thời gian suy luận của từng thành phần').getnext()
for tr in t31.findall(TR):
    if text(tr.findall(TC)[0]).startswith(('Cross-encoder', 'T5 mới')):
        t31.remove(tr)
set_runs(find('Truy hồi Dense rất nhanh'),
         'Truy hồi Dense rất nhanh (khoảng 13 ms) vì FAISS tìm trên vector đã tính trước; phần lớn thời gian là bước T5 sinh '
         'đáp án. Mô hình 3 mất khoảng 0,14 giây mỗi câu, gấp khoảng 2 lần Mô hình 1 và 3 lần Mô hình 2, đổi lại chính xác '
         'hơn rõ. Hybrid chậm nhất vì BM25 được tính bằng thư viện Python thuần trên toàn bộ 90.667 đoạn ở mỗi câu hỏi; đây '
         'là giới hạn của cách cài đặt, không phải bản chất của BM25. Chi phí của bản cải tiến được trình bày ở mục 4.10.5.')
set_col(cap_of('Faithfulness và citation của mô hình bài báo').getnext(), 1, ['Mô hình 3'])
replace_in('Khi rà soát báo cáo, toàn bộ EM/F1', ' Các file phương pháp frozen khớp hash đã khóa.', '')

# ---- the improvement is its own section (4.10), compared only with Model 3
def style_name(el):
    return docx.text.paragraph.Paragraph(el, d).style.name if el.tag == P else ''


def section_body(head):
    """Elements after a heading up to the next heading of the same or a higher level."""
    level = int(style_name(head).split()[-1])
    out, el = [], head.getnext()
    while el is not None and el.tag != qn('w:sectPr') and not (
            style_name(el).startswith('Heading') and int(style_name(el).split()[-1]) <= level):
        out.append(el)
        el = el.getnext()
    return out


h44, h47 = find('4.4 Kết quả Mô hình 3 cải tiến và ablation'), find('4.7 Kết quả cải tiến Mô hình 3 và phân tích')
part_results, part_ablation = section_body(h44), section_body(h47)
for h in (h44, h47):
    h.getparent().remove(h)
p_train_new = find('Với T5 của mô hình đề xuất, bước dựng context')
t17.getnext().remove(t17.getnext().findall(TR)[-1])  # the improved T5 row moves to 4.10.1
replace_in('Nguồn: Manifest và trainer state', ' Dev loss của T5 mới tính trên context sau rerank nên không so trực tiếp với hai dòng trên.', '')
faith = [find('Bảng dưới là kết quả của bộ chấm tự động thứ hai'), *tbl_parts('Faithfulness và citation của mô hình bài báo'),
         find('Theo từng câu,'), find('Trên 50 đáp án Dense RAG mà cả hai bộ chấm')]
set_caption(old_results[1], 'Official EM và F1 trên test của Mô hình 3, hai ablation và Mô hình 3 cải tiến')
replace_in('Kết quả gợi ý cần xem đồng thời', 'Mục 4.7 trình bày ablation và giải pháp', 'Mục 4.10 trình bày giải pháp cải tiến và ablation')
for old, new in (('4.6 Phân tích lỗi', '4.5'), ('4.6.1 Phân tích các trường hợp', '4.5.1'), ('4.8 Chi phí suy luận', '4.6'),
                 ('4.9 Kết quả đánh giá mức hỗ trợ', '4.7'), ('4.9.1 Vì sao EM đúng', '4.7.1'),
                 ('4.10 Kiểm chứng suy luận', '4.8'), ('4.11 Hệ thống demo', '4.9')):
    el = find(old)
    set_runs(el, new + text(el).strip()[len(old.split()[0]):])

improvement = flat([
    heading(2, '4.10 Kết quả cải tiến Mô hình 3 (so sánh riêng)'),
    para('Mục này trình bày riêng kết quả của phần cải tiến (mục 3.7) và chỉ so sánh Mô hình 3 cải tiến với Mô hình 3, mô '
         'hình mà nó cải tiến. Phần so sánh ba mô hình ở mục 4.4 không gồm bản cải tiến.'),
    heading(3, '4.10.1 Huấn luyện T5 cải tiến'),
    p_train_new,
    para('Dev loss tốt nhất của T5 cải tiến là 1,2565, sau 28,5 phút huấn luyện trên cùng GPU. Dev loss '
         'này tính trên context sau xếp hạng lại nên không so trực tiếp với dev loss của hai T5 ở Bảng kết quả fine-tune '
         '(mục 4.2).'),
    heading(3, '4.10.2 Kết quả trên test và ablation'),
    part_results,
    heading(3, '4.10.3 So sánh với Mô hình 3 và lý do'),
    para(f'Trên cùng 300 câu test, Mô hình 3 cải tiến đúng {P34[2]} câu mà Mô hình 3 sai và sai {P34[1]} câu mà Mô hình 3 '
         f'đúng; EM tăng {vn(100 * B34["delta"])} điểm, CI 95% {ci(B34)} không chứa 0, F1 tăng {vn(100 * MAIN["f1"]["delta"])} '
         f'điểm, CI {ci(MAIN["f1"])}.'),
    caption('table', 'Đối chiếu từng câu giữa Mô hình 3 và Mô hình 3 cải tiến'),
    table(['Cặp so sánh (A → B)', 'Cả hai đúng', 'Chỉ A đúng', 'Chỉ B đúng', 'Cả hai sai', 'ΔEM của B so với A [CI 95%]'],
          [['Mô hình 3 → Mô hình 3 cải tiến', *map(str, P34), f'{signed(100 * B34["delta"])} {ci(B34)}']],
          [2655, 1050, 1050, 1050, 1050, 2500], center_cols=(1, 2, 3, 4, 5)),
    source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, paired bootstrap 2.000 lần, seed 42.'),
    para('Có hai lý do. Thứ nhất, reranker đưa đoạn chứa đáp án lên đầu danh sách: official answer recall@1 tăng từ 68,00% '
         'lên 76,33%. Vì đoạn hạng 1 gần như luôn được T5 đọc trọn còn đoạn hạng 2 thường bị cắt, đặt đúng đoạn ở hạng 1 quan '
         'trọng hơn tìm thêm đoạn. Thứ hai, T5 cải tiến được huấn luyện trên chính loại context do reranker trả về, gồm cả '
         'đoạn gây nhiễu, nên ít bị đánh lừa hơn T5 RAG vốn chỉ thấy đoạn chứa đáp án khi huấn luyện. Câu ví dụ ở mục 3.7 '
         'minh họa cả hai: reranker đưa một đoạn “Solar System” từ hạng 8 lên hạng 1, và với cùng hai đoạn đó T5 RAG vẫn trả '
         '“Helium” còn T5 cải tiến trả “Hydrogen”.'),
    caption('table', 'Số câu đúng theo lĩnh vực của Mô hình 3 và Mô hình 3 cải tiến'), imp_topic_tbl,
    source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, mỗi câu test thuộc một lĩnh vực chính.'),
    para(f'Mô hình 3 cải tiến bằng hoặc hơn Mô hình 3 ở {imp_best}/8 lĩnh vực; tăng nhiều nhất ở điện ảnh – truyền hình '
         f'({film["rag_full"]} lên {film["improved"]} câu đúng trên {film["n"]} câu), nơi câu hỏi thường nhắc tên phim, diễn '
         'viên hoặc nhân vật và reranker giúp chọn đúng trang. Mỗi lĩnh vực chỉ có 28–58 câu nên chênh lệch theo từng lĩnh '
         'vực chỉ mang tính tham khảo.'),
    heading(3, '4.10.4 Đóng góp của từng thành phần'),
    part_ablation,
    heading(3, '4.10.5 Chi phí và mức hỗ trợ nguồn'),
    para('Reranker chấm thêm 30 cặp mỗi câu, trung bình 110,1 ms; cộng với truy hồi Dense (12,5 ms) và T5 cải tiến sinh câu '
         'trả lời (132,5 ms), Mô hình 3 cải tiến mất khoảng 255,1 ms mỗi câu, gấp 1,77 lần Mô hình 3 (144,0 ms) nhưng vẫn '
         'dưới 0,3 giây.'),
    faith,
])
# ---- shorter chapter 4 text; charts where numbers had none
SHORT = [
    ('Bảng dưới lấy trực tiếp từ kết quả test đã chốt', 'Bảng dưới là kết quả trên 300 câu test của một lượt huấn luyện (seed '
     '42), chấm theo hai cách official và canonical (mục 3.8).'),
    ('Truy hồi được đo riêng với Dense, BM25 và Hybrid.', 'Bảng dưới đo riêng chất lượng truy hồi của Dense, BM25 và Hybrid '
     'trên cùng kho tài liệu.'),
    ('Tại k bằng 5, Dense tìm được', 'Với 5 đoạn đầu, Dense tìm được ít nhất một trang nguồn cho 94,00% câu hỏi nhưng chuỗi '
     'đáp án chỉ có mặt ở 84,00% câu: tìm đúng trang chưa đồng nghĩa tìm đúng đoạn trong một trang dài.'),
    ('CI 95% của chênh official EM đều chứa 0', 'Khoảng tin cậy 95% của chênh lệch đều chứa 0 (dev từ −2,00 đến +8,00 điểm, '
     'test từ −6,00 đến +3,33 điểm), nên Hybrid chưa cải thiện ổn định so với Dense.'),
    ('Cùng checkpoint T5 RAG, việc bỏ context', 'Cùng checkpoint T5 của RAG, khi bỏ context thì official EM giảm từ 57,67% '
     'xuống 6,67% (giảm 51,00 điểm): mô hình RAG gần như hoàn toàn dựa vào đoạn văn truy hồi.'),
    ('Closed book được huấn luyện riêng đạt 8,33%', 'Điểm official luôn cao hơn canonical vì official chấp nhận cả alias: với '
     'RAG là 57,67% so với 53,67%, tức thêm 12 câu. Chênh lệch này do cách chấm, không do mô hình.'),
    ('Với câu về người kế nhiệm Ahmed Hassan', 'Ví dụ: với câu về người kế nhiệm Ahmed Hassan al-Bakr, RAG trả “Saddam”; '
     'official chấp nhận vì “Saddam” là alias của “Saddam Hussein”, còn canonical chấm sai.'),
    ('Đánh giá tự động hoàn tất 100 đầu ra', 'Bảng và hai hình dưới là kết quả chấm tự động trên 50 câu test, mỗi câu có câu '
     'trả lời của RAG với truy hồi Dense và với Hybrid (100 câu trả lời, 196 đoạn nguồn).'),
    ('Các số này là kết quả chấm bằng mô hình theo rubric', 'Đây là nhãn của bộ chấm tự động; chưa có nhãn của người chấm.'),
    ('Replay chạy trên 200 dev', 'Nhóm chạy lại suy luận trên Google Colab (GPU Tesla T4) cho 200 câu dev và 300 câu test '
     'với năm cấu hình, tổng 2.500 câu trả lời: toàn bộ câu trả lời, điểm EM/F1 và context đã dùng khớp với máy cục bộ.'),
    ('Giao diện research cho nhập câu hỏi', 'Hệ thống demo là một trang web duy nhất, chạy bằng lệnh python app.py. Người dùng '
     'nhập câu hỏi hoặc chọn một trong 10 câu mẫu theo trường hợp (3 câu cả ba mô hình đều đúng và 1 câu cho mỗi trường '
     'hợp còn lại). Trang chạy ba mô hình trên cùng câu hỏi và đặt câu trả lời cạnh nhau, kèm đúng/sai nếu câu thuộc tập '
     'dev; bên dưới là phần cải tiến so sánh RAG với RAG cải tiến và bảng thứ tự đoạn văn trước và sau reranker.'),
    ('Hệ thống có trạng thái nạp model', 'Hình trên là kết quả với câu hỏi về Mặt Trời: Generator không retrieval trả '
     '“Nitrogen”, Retrieval-only trả “helium”, RAG trả “Helium”, còn RAG cải tiến trả đúng “Hydrogen” sau khi reranker đưa '
     'một đoạn của trang Solar System từ hạng 8 lên hạng 1.'),
]
for prefix, new_text in SHORT:
    set_runs(find(prefix), new_text)
for prefix in ('Tỷ lệ hỗ trợ nguồn thấp gợi ý giao diện', 'Một câu dev có hoán đổi thứ hạng', 'Khi rà soát báo cáo, toàn bộ EM/F1',
               'Về chi phí, reranker chấm thêm 30 cặp'):
    el = find(prefix)
    el.getparent().remove(el)
demo = fig_parts('Giao diện đối chiếu ba hệ trên một câu hỏi dev')
demo[0].addprevious(image('fig_demo_app.png', width=5400000))
demo[0].getparent().remove(demo[0])
set_caption(demo[1], 'Giao diện demo: ba mô hình và phần cải tiến với một câu hỏi dev')
set_runs(demo[2], 'Nguồn: Ảnh chụp ứng dụng của nhóm.')
after(tbl_parts('Thời gian suy luận mỗi câu của từng hệ')[2],
      *figure('fig_latency.png', 'Thời gian suy luận và độ chính xác của ba mô hình',
              'Nguồn: Kết quả thực nghiệm của nhóm; thời gian trung bình trên 100 câu test, GPU RTX 3050, batch 1; official '
              'EM trên 300 câu test.'))

# ---- 4.5: every error of the three models falls into one category; examples explain why
h45 = find('4.5 Phân tích lỗi')
set_runs(h45, '4.5 Phân tích lỗi của ba mô hình')
for el in (tbl_parts('Phân rã Dense RAG theo canonical trên test') + fig_parts('Phân rã kết quả Dense RAG theo proxy lexical')
           + [find('Dense có 139 câu không đạt canonical EM'), find('Kết quả gợi ý cần xem đồng thời')]):
    el.getparent().remove(el)
set_runs(find('Bộ phân loại lỗi ưu tiên kiểm tra EM'),
         'Mỗi câu trả lời sai (theo official EM) được xếp vào đúng một nhóm lỗi bằng quy tắc so khớp chuỗi ở mục 3.8. Hình '
         'dưới tóm tắt nguồn gốc lỗi của ba mô hình: câu sai vì phần mô hình đọc không có bằng chứng, hay sai dù bằng chứng đã '
         'nằm trong phần mô hình đọc. Các mục 4.5.1–4.5.3 liệt kê từng nhóm lỗi, số câu, điều kiện để một câu rơi vào nhóm, '
         'ví dụ cụ thể trên tập test và lý do.')
cases_case = h45
while not text(cases_case).startswith('4.5.1 Phân tích các trường hợp'):
    cases_case = cases_case.getnext()
set_runs(cases_case, '4.5.4 Phân tích các trường hợp tiêu biểu')

ERR_W = [2000, 900, 3255, 3200]
EX_W = [1800, 2700, 1300, 3555]
rag_cats = table(['Nhóm lỗi', 'Số câu', 'Câu rơi vào nhóm này khi', 'Nguyên nhân chính'],
    [['Kho thiếu đáp án', '1 (0,8%)', 'Chuỗi đáp án không có trong 3.157 trang của kho tài liệu',
      'Dữ liệu: không mô hình nào có bằng chứng để đọc'],
     ['Truy hồi trượt', '33 (26,0%)', 'Kho có đáp án nhưng 5 đoạn Dense đầu không đoạn nào chứa chuỗi đáp án',
      'Bộ truy hồi MiniLM: chọn đoạn chung chung cùng chủ đề thay vì đoạn chứa sự kiện được hỏi'],
     ['Chọn / cắt context', '36 (28,3%)', 'Đáp án có trong 5 đoạn đầu nhưng không nằm trong phần T5 thực sự đọc',
      'T5 chỉ đọc 2 đoạn đầu trong 512 token: đáp án ở đoạn hạng 3 trở đi hoặc ở phần cuối bị cắt'],
     ['Sinh sai dù context có đáp án', '57 (44,9%)', 'Phần T5 đọc có chuỗi đáp án nhưng câu sinh ra không khớp đáp án',
      'Bộ sinh T5: chọn nhầm thực thể, chọn sai mức chi tiết hoặc bỏ sót từ']],
    ERR_W, center_cols=(1,))
rag_examples = table(['Nhóm lỗi', 'Câu hỏi (đáp án chuẩn)', 'RAG trả lời', 'Vì sao rơi vào nhóm này'],
    [['Kho thiếu đáp án', 'What is the fin called underneath the rear of a surfboard? (Skeg)', 'Rudder',
      'Không trang nào trong kho có chữ “skeg”; cả 5 đoạn truy hồi thuộc trang Surfboard nhưng không nhắc tên này, nên T5 '
      'đoán một bộ phận tương tự.'],
     ['Truy hồi trượt', 'The Suricate is another name for which mammal? (Meerkat)', 'Shrew',
      'Cả 5 đoạn Dense đầu thuộc các trang chung “Mammal”, “Even-toed ungulate”: MiniLM bám vào từ “mammal” mà bỏ qua tên '
      'riêng “Suricate”, nên không đoạn nào có chữ meerkat.'],
     ['Truy hồi trượt', 'What is the square root of 144? (12)', '9',
      '5 đoạn đầu đều thuộc trang “Square root” nhưng không đoạn nào có số 12; đoạn đầu tiên có đáp án đứng hạng 18.'],
     ['Chọn / cắt context', 'What is the US state capital of Alabama? (Montgomery)', 'Huntsville',
      'Đoạn hạng 2 có câu “The capital of Alabama is Montgomery” bắt đầu ở ký tự 1.054, nhưng T5 chỉ đọc được 1.053 ký tự '
      'đầu của đoạn này vì chạm giới hạn 512 token. Generator không retrieval và Retrieval-only đều trả đúng Montgomery.'],
     ['Chọn / cắt context', 'What type of plant is a nardoo? (Fern)', 'Lotus',
      'Đoạn có đáp án (“Marsilea … aquatic ferns”) đứng hạng 3; T5 chỉ nhận 2 đoạn đầu về lá cây và hoa sen nên trả “Lotus”.'],
     ['Sinh sai dù context có đáp án', 'What is the longest river in Canada? (Mackenzie River)', 'Mackenzie',
      'Context có cụm “the Mackenzie River” nhưng T5 bỏ mất từ “River”; “Mackenzie” không nằm trong danh sách alias nên bị '
      'chấm sai.'],
     ['Sinh sai dù context có đáp án', 'An oropendola is what type of creature? (Bird)', 'Blackbird',
      'Context ghi “passerine birds in the … New World blackbird family”; T5 chép danh từ cụ thể “blackbird” thay vì loại '
      'chung “bird” mà câu hỏi cần.'],
     ['Sinh sai dù context có đáp án', 'A rinkhals is what type of creature? (Snake)', 'Cobra',
      'Context nói rinkhals “is a spitting snake”; T5 sinh một loài rắn cụ thể hơn, không khớp mức “loại sinh vật” của '
      'câu hỏi.']],
    EX_W)
ext_cats = table(['Nhóm lỗi', 'Số câu', 'Câu rơi vào nhóm này khi', 'Ví dụ (đáp án chuẩn → trả lời) và lý do'],
    [['Trả rỗng', '31 (22,1%)', 'Không span nào trong 3 đoạn có tổng điểm lớn hơn ngưỡng 2',
      'Square root of 144 (12 → rỗng): cả 3 đoạn thuộc trang “Square root” nhưng không có số 12, DistilBERT không tìm được '
      'span đủ tin cậy.'],
     ['Lệch biên span', '39 (27,9%)', 'Span có trùng từ với đáp án (F1 > 0) nhưng dư hoặc thiếu từ',
      'Rubens first name (Peter → “Sir Peter Paul Rubens”); Barbados language (English → “Languages English”): DistilBERT '
      'học trên SQuAD nên chép cả cụm dài, chưa quen kiểu đáp án ngắn của TriviaQA.'],
     ['Chọn nhầm cụm khác', '70 (50,0%)', 'Span không trùng từ nào với đáp án',
      'Nardoo (Fern → “aquatic perennial”); francolin (Bird → “crested”): chọn cụm mô tả thay vì loại được hỏi, hoặc span ở '
      'đoạn có điểm cao hơn nhưng sai, vì điểm giữa các đoạn không so được với nhau.']],
    ERR_W, center_cols=(1,))
gen_cats = table(['Nhóm lỗi', 'Số câu', 'Câu rơi vào nhóm này khi', 'Ví dụ (đáp án chuẩn → trả lời) và lý do'],
    [['Đúng một phần', '26 (9,5%)', 'Câu trả lời trùng ít nhất một từ với đáp án nhưng không khớp',
      'Highest waterfall (Angel Falls → “Niagara Falls”); coronation crown (St Edward’s Crown → “Crown”): mô hình nhớ khung '
      'của câu trả lời nhưng không nhớ đúng sự kiện.'],
     ['Sai hoàn toàn', '249 (90,5%)', 'Câu trả lời không trùng từ nào với đáp án',
      'Capital of Uzbekistan (Tashkent → “Moscow”): đúng loại thực thể nhưng sai thực thể; saiga (Antelope → “Animal”), '
      'nardoo (Fern → “Plant”): trả lời quá chung. Không có tài liệu để đối chiếu nên T5 đoán theo mẫu đã học.']],
    ERR_W, center_cols=(1,))

error_section = flat([
    *figure('fig_error_types.png', 'Nguồn gốc lỗi của ba mô hình trên 300 câu test',
            'Nguồn: Kết quả thực nghiệm của nhóm; official EM. “Có bằng chứng” nghĩa là phần context mô hình đã đọc có chuỗi '
            'đáp án; Generator không retrieval không đọc tài liệu nên mọi lỗi thuộc nhóm không có bằng chứng.'),
    para('Generator không retrieval sai 275/300 câu và toàn bộ đều do không có bằng chứng. Retrieval-only và RAG có số câu '
         'thiếu bằng chứng gần nhau (50 và 70 câu, vì Retrieval-only đọc 3 đoạn còn RAG đọc 2 đoạn), nhưng khi đã có bằng '
         'chứng thì Retrieval-only sai 90 câu còn RAG chỉ sai 57 câu. Đây là lý do RAG vượt Retrieval-only (mục 4.4.3).'),
    heading(3, '4.5.1 Lỗi của mô hình RAG (Dense + T5)'),
    para('RAG sai 127/300 câu. Bảng và hình dưới chia 127 câu này theo bốn nhóm; tỷ lệ tính trên số câu sai.'),
    caption('table', 'Các nhóm lỗi của mô hình RAG'), rag_cats,
    source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, n = 300 câu test.'),
    *figure('fig_rag_errors.png', 'Phân bố câu đúng và các nhóm lỗi của mô hình RAG',
            'Nguồn: Kết quả thực nghiệm của nhóm; official EM, n = 300 câu test.', width=5000000),
    caption('table', 'Ví dụ cho từng nhóm lỗi của mô hình RAG'), rag_examples,
    source('Nguồn: Câu test và context đã lưu của nhóm; vị trí ký tự tính trên văn bản đoạn.'),
    para('Nhóm lớn nhất là sinh sai dù context có đáp án (57 câu): T5 đã nhìn thấy đáp án nhưng chọn nhầm thực thể khác trong '
         'đoạn, chọn sai mức chi tiết (blackbird thay cho bird) hoặc bỏ sót từ. Hai nhóm truy hồi trượt và chọn/cắt context '
         'cộng lại 69 câu đều do bằng chứng không đến được T5: hoặc bộ truy hồi không tìm thấy đoạn đúng, hoặc tìm thấy nhưng '
         'đoạn đó đứng sau hạng 2 hay nằm ở phần bị cắt. Hai nhóm này là cơ sở để thiết kế phần cải tiến (mục 3.7 và 4.10).'),
    heading(3, '4.5.2 Lỗi của mô hình Retrieval-only (Dense + DistilBERT)'),
    para('Retrieval-only sai 140/300 câu, chia theo dạng câu trả lời DistilBERT trả ra như bảng dưới.'),
    caption('table', 'Các nhóm lỗi của mô hình Retrieval-only'), ext_cats,
    source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, n = 300 câu test; tỷ lệ tính trên 140 câu sai.'),
    para('Một nửa số lỗi là chọn nhầm cụm khác: DistilBERT chấm từng đoạn riêng rồi so điểm giữa các đoạn, nên một cụm sai ở '
         'đoạn có điểm cao vẫn thắng. 70 câu còn lại là lỗi định dạng (trả rỗng hoặc lệch biên), sinh ra vì mô hình chỉ học '
         'trên SQuAD; đây là những lỗi mà T5 của RAG, được fine-tune trên TriviaQA, gần như không mắc.'),
    heading(3, '4.5.3 Lỗi của mô hình Generator không retrieval (T5 closed book)'),
    para('Generator không retrieval sai 275/300 câu. Vì mô hình không đọc tài liệu, lỗi chỉ được chia theo mức độ trùng với '
         'đáp án.'),
    caption('table', 'Các nhóm lỗi của mô hình Generator không retrieval'), gen_cats,
    source('Nguồn: Kết quả thực nghiệm của nhóm; official EM, n = 300 câu test; tỷ lệ tính trên 275 câu sai.'),
    para('Mô hình thường sinh đúng loại thực thể (một thành phố, một loài vật) nhưng sai thực thể, hoặc trả một từ chung '
         'chung. Nguyên nhân là T5-base fine-tune trên 1.865 câu chỉ học được dạng câu trả lời, không học được sự kiện của '
         'các câu test; muốn trả lời đúng, mô hình cần tài liệu như hai mô hình còn lại.'),
])
after(find('Mỗi câu trả lời sai (theo official EM)'), *error_section)

h44c = next(el for el in body.iterchildren(P) if not is_index(el) and text(el).strip().startswith('4.4 So sánh'))
h44c.addnext(heading(3, '4.4.1 Độ chính xác của ba mô hình'))
set_runs(find('4.7.1 Vì sao EM đúng'), '4.7.1 EM đúng và mức hỗ trợ của bằng chứng')
variants = []
for prefix in ('4.3.2 Biến thể RAG', '4.3.3 Bỏ context khỏi RAG'):
    h = next(el for el in body.iterchildren(P) if not is_index(el) and text(el).strip().startswith(prefix))
    variants += [h] + section_body(h)
for el in variants:
    h44c.addprevious(el)

anchor = find('Chương 5 Kết luận')
for el in improvement:
    anchor.addprevious(el)

# ================================================================ chapter 5
replace_in('Về dữ liệu, tập con có kiểm soát', 'nhưng làm hẹp phạm vi khái quát.', 'nhưng làm hẹp phạm vi khái quát. '
           'Các T5 chỉ được huấn luyện trên 1.865 trong 61.888 câu train của rc.wikipedia, nên điểm tuyệt đối thấp hơn khả '
           'năng khi dùng toàn bộ dữ liệu.')
set_runs(find('Đồ án đã hiện thực hai baseline'),
         'Đồ án đã xây dựng hoàn chỉnh quy trình bộ dữ liệu → kiểm tra và tiền xử lý → huấn luyện (offline) → kiểm thử (online) '
         '→ đánh giá → phân tích lỗi → cải tiến trên tập con TriviaQA, với ba mô hình: Mô hình 1 (generator không retrieval), Mô hình 2 '
         '(retrieval-only / extractive baseline) và Mô hình 3 (RAG: Dense + T5). Theo Chương 4, Mô hình 3 vượt rõ Mô hình 1 vì có bằng chứng '
         'trong đầu vào, và nhỉnh hơn Mô hình 2 nhờ T5 dùng bằng chứng tốt hơn bộ trích xuất, dù chênh lệch với Mô hình 2 '
         'chưa chắc chắn về thống kê. Mô hình 3 cải tiến (reranker và T5 huấn luyện với context truy hồi) cho EM và F1 cao '
         'nhất, vượt Mô hình 3 với khoảng tin cậy 95% không chứa 0.')
t36 = cap_of('Trả lời các câu hỏi nghiên cứu').getnext()
set_col(t36, 0, [None, 'RQ1 Truy hồi tài liệu có giúp trả lời tốt hơn'])
set_col(t36, 1, [None, 'Có. Mô hình 3 vượt rõ Mô hình 1; so với Mô hình 2 chỉ nhỉnh hơn và chưa chắc chắn về thống kê.'])
set_col(t36, 2, [None, 'Mục 4.4.2, 4.4.3', 'Mục 4.3.2', 'Mục 4.3.3', 'Mục 4.5, 4.7', 'Mục 4.10'])
t37 = cap_of('Đối chiếu yêu cầu đề tài').getnext()
for tcs in cells(t37):
    first = text(tcs[0]).strip()
    if first == 'TriviaQA subset tái lập':
        set_cell(tcs[1], 'Phiên bản cố định, cách chia tập, kho tài liệu (mục 1.3, 3.2)')
    elif first == 'Parametric và non-parametric':
        set_cell(tcs[1], 'T5 kết hợp MiniLM/FAISS (mục 3.6)')
        set_cell(tcs[2], 'Đã triển khai')
    elif first == 'Ba hệ bắt buộc':
        set_cell(tcs[0], 'Ba mô hình')
        set_cell(tcs[1], 'Generator không retrieval, retrieval-only / extractive baseline, RAG (mục 3.4–3.6)')
set_runs(find('Nguồn: Tổng hợp [E1]–[E6]'), 'Nguồn: Tổng hợp từ Chương 3 và Chương 4; trạng thái áp dụng cho phạm vi ghi trong từng dòng.')

# ================================================================ references: drop the internal evidence list, add the dataset card
ev = find('Hồ sơ thực nghiệm của nhóm.')
while ev is not None and ev.tag == P and (text(ev).startswith('[E') or text(ev).startswith('Hồ sơ thực nghiệm')):
    nxt = ev.getnext()
    ev.getparent().remove(ev)
    ev = nxt
after(find('[29] Guu'), ref('[30] Hugging Face. Dataset card mandarjoshi/trivia_qa: các cấu hình và số câu hỏi theo tập, '
                            'truy cập 10/11/2026. ', 'https://huggingface.co/datasets/mandarjoshi/trivia_qa'))

# ================================================================ global renames on the group's original text
RENAME = [
    ('Mô hình bài báo: Dense RAG T5', 'Mô hình 3: Dense + T5'),
    ('Mô hình đề xuất: Reranker + T5 mới', 'Mô hình 3 cải tiến'),
    ('So sánh mô hình bài báo và mô hình nhóm đề xuất', 'So sánh Mô hình 3 và Mô hình 3 cải tiến'),
    ('nên extractive, Dense RAG và Hybrid RAG', 'nên Mô hình 2, Mô hình 3 và Mô hình 3 với Hybrid'),
    ('closed book không nhận passage, extractive đọc Dense top 3, còn Dense RAG nhận',
     'Mô hình 1 không nhận đoạn văn, Mô hình 2 đọc Dense top 3, còn Mô hình 3 nhận'),
    ('Checkpoint RAG theo bài báo', 'Checkpoint T5 RAG của Mô hình 3'),
    ('Extractive dùng checkpoint SQuAD', 'Mô hình 2 dùng checkpoint SQuAD'),
    ('Closed book được huấn luyện riêng', 'Mô hình 1 được huấn luyện riêng'),
    ('khác closed book', 'khác Mô hình 1'),
    ('Dense có 139 câu', 'Mô hình 3 có 139 câu'),
    ('xét câu qb_4336 trên dev:', 'xét một câu trong tập dev:'),
    ('Dev qb_4336 trong predictions', 'Câu dev về chim cánh cụt Gentoo'),
    ('output, canonical và ID QA để có thể đối chiếu', 'đầu ra và đáp án chuẩn để có thể đối chiếu'),
    ('extractive không lưu số token trong record', 'Mô hình 2 không lưu số token'), ('ở case này', 'ở trường hợp này'),
    ('canonical: Dense từ', 'canonical: Mô hình 3 từ'), ('Dense sinh Saddam', 'Mô hình 3 sinh Saddam'),
    ('giảm về mức closed book', 'giảm về gần mức Mô hình 1'),
    ('hai policy official và canonical', 'hai cách chấm official và canonical'), ('cho hai policy', 'cho hai cách chấm'),
    ('official policy', 'cách chấm official'), ('canonical policy', 'cách chấm canonical'),
    ('Mô hình nhóm đề xuất', 'Mô hình 3 cải tiến'), ('mô hình nhóm đề xuất', 'Mô hình 3 cải tiến'),
    ('Mô hình đề xuất', 'Mô hình 3 cải tiến'), ('mô hình đề xuất', 'Mô hình 3 cải tiến'),
    ('Dense RAG (bài báo)', 'Mô hình 3'), ('Dense RAG theo bài báo', 'Mô hình 3'),
    ('Mô hình theo bài báo', 'Mô hình 3'), ('mô hình theo bài báo', 'Mô hình 3'),
    ('Mô hình bài báo', 'Mô hình 3'), ('mô hình bài báo', 'Mô hình 3'),
    ('T5 RAG mới (đề xuất)', 'T5 cải tiến'), ('T5 bài báo', 'T5 RAG'), ('T5 mới', 'T5 cải tiến'),
    ('Đề xuất: ', 'Mô hình 3 cải tiến: '),
    ('Dense RAG T5', 'Mô hình 3'), ('Dense RAG', 'Mô hình 3'), ('Hybrid RAG', 'Mô hình 3 với Hybrid'),
    ('RAG bỏ context', 'Mô hình 3 bỏ context'),
    ('Baseline 1', 'Mô hình 1'), ('Baseline 2', 'Mô hình 2'),
    ('baseline extractive', 'Mô hình 2'), ('baseline closed book', 'Mô hình 1'),
    ('Hai baseline', 'Mô hình 1 và Mô hình 2'), ('hai baseline', 'Mô hình 1 và Mô hình 2'),
    ('Các case minh họa', 'Các trường hợp minh họa'), ('Case Stupa', 'Trường hợp Stupa'), ('Case Sterlet', 'Trường hợp Sterlet'), ('Hybrid regression', 'Hybrid làm sai'),
    ('Retrieval trên 300 câu test nội bộ', 'Kết quả truy hồi trên 300 câu test nội bộ'),
    ('Giao diện research', 'Giao diện nghiên cứu'), ('ứng dụng research', 'ứng dụng'),
    ('fine tuning', 'fine-tune'), ('fine tune', 'fine-tune'), ('Fine tune', 'Fine-tune'),
    ('Manifests huấn luyện và replay', 'Bản ghi huấn luyện và chạy lại'), ('Manifest và trainer state', 'Nhật ký huấn luyện'),
    ('Manifest dữ liệu', 'Bản ghi dữ liệu'),
    ('predictions test đã khóa', 'đáp án test đã khóa'), ('trong predictions', 'trong đáp án đã lưu'),
    ('Predictions dev', 'Đáp án dev đã lưu'), ('raw answers', 'đáp án'),
    ('Replay inference', 'Chạy lại suy luận'), ('replay inference', 'chạy lại suy luận'),
    ('Colab replay', 'Colab (chạy lại)'), ('Replay', 'Chạy lại'), ('replay', 'chạy lại'),
    ('Metric test', 'Kết quả test'), ('resamples', 'lần lấy mẫu'), ('ranking audit', 'đối chiếu thứ hạng'),
    ('Hai probe', 'Hai câu thử'), ('Probe hậu nghiệm', 'Câu thử sau đánh giá'),
    ('nhãn proxy lexical theo [E6]', 'nhãn proxy lexical theo quy tắc của nhóm'),
    ('nhãn proxy theo [E6]', 'nhãn proxy theo quy tắc của nhóm'), ('quy tắc [E6]', 'quy tắc phân loại của nhóm'),
    ('định nghĩa [E6]', 'định nghĩa ở mục 3.8'),
]
REGEX = [(re.compile(r'(?<![\w-])model(?![\w-])'), 'mô hình'), (re.compile(r'(?<![\w-])Model(?![\w-])(?! card)'), 'Mô hình')]
E_MARK = re.compile(r'(?:,\s*)?\s*\[E\d+\](?:\s*[–-]\s*\[E\d+\])?')
CITE = re.compile(r'(?<!Source)(?<!Source )\s*\[\d+(?:\s*[–-]\s*\d+)?\](?:\s*,\s*\[\d+(?:\s*[–-]\s*\d+)?\])*')
CLEAN = [('Nguồn:;', 'Nguồn: Kết quả thực nghiệm của nhóm;'), ('Nguồn:.', 'Nguồn: Kết quả thực nghiệm của nhóm.'),
         ('Nguồn: ;', 'Nguồn: Kết quả thực nghiệm của nhóm;'), ('Nguồn: .', 'Nguồn: Kết quả thực nghiệm của nhóm.'),
         ('( )', ''), ('()', '')]

start, refs = find('Tóm tắt'), find('Tài liệu tham khảo')
scope = between(start, refs)
paras = [p for el in scope for p in ([el] if el.tag == P else el.iter(P)) if not is_index(p)]


def apply(s, original):
    if original:
        for old, new in RENAME:
            s = s.replace(old, new)
        for rx, new in REGEX:
            s = rx.sub(new, s)
    s = E_MARK.sub('', s)
    s = CITE.sub('', s)
    s = explicit_names(s)
    for old, new in CLEAN:
        s = s.replace(old, new)
    return s


def is_heading_with_name(p):
    """Section headings such as '3.4 Mô hình 1: Generator không retrieval' already carry the name."""
    return bool(re.match(r'^\d+(\.\d+)*\s+Mô hình [123]\s*[:(]', text(p).strip()))


NAME_FIXED = [('Mô hình 3 (mốc so sánh)', 'RAG (mốc so sánh)'), ('Mô hình 2 (DistilBERT)', 'Retrieval-only (DistilBERT)'),
              ('Mô hình 3 (T5)', 'RAG (T5)'), ('Mô hình 3 (câu đúng)', 'RAG (câu đúng)'),
              ('cùng dạng với Mô hình 3 (', 'cùng dạng với mô hình RAG ('),
              ('Cải tiến Mô hình 3 (phần riêng)', 'Cải tiến mô hình RAG (phần riêng)'),
              ('Kết quả cải tiến Mô hình 3 (so sánh riêng)', 'Kết quả cải tiến mô hình RAG (so sánh riêng)'),
              ('Mô hình 1, 2, 3', 'Ba mô hình'), ('Mô hình 2, 3, 3 cải tiến', 'Retrieval-only, RAG, RAG cải tiến'),
              ('Mô hình 1, 3, 3 cải tiến', 'Generator không retrieval, RAG, RAG cải tiến'),
              ('Mô hình 2, Mô hình 3', 'Retrieval-only, RAG'), ('Mô hình 1, Mô hình 3', 'Generator không retrieval, RAG')]
NAME_RX = re.compile(r'([Mm]ô hình) ([123])( cải tiến)?(?!\s*[:–(])')
NAME_OF = {'1': 'Generator không retrieval', '2': 'Retrieval-only', '3': 'RAG'}


def explicit_names(s):
    for old, new in NAME_FIXED:
        s = s.replace(old, new)
    s = NAME_RX.sub(lambda m: f"{m.group(1)} {NAME_OF[m.group(2)]}{m.group(3) or ''}", s)
    return s.replace('Mô hình Mô hình', 'Mô hình').replace('mô hình Mô hình', 'mô hình')


warnings = []
for p in paras:
    original = id(p) in ORIGINAL_IDS
    if is_heading_with_name(p):
        continue
    for t in p.iter(T):
        if t.text:
            t.text = apply(t.text, original)
    full = text(p)
    if apply(full, original) != full:  # a phrase spans several runs
        if safe_to_rewrite(p):
            set_runs(p, apply(full, original))
        else:
            warnings.append(full[:90])

abstract, toc_head = find('Tóm tắt'), find('Mục lục')
for el in [abstract] + between(abstract, toc_head):
    el.getparent().remove(el)
for el in between(refs, body[-1]):
    first = next((t for t in el.iter(T) if t.text), None)
    if first is not None:
        first.text = re.sub(r'^\[\d+\]\s*', '', first.text)

d.save(DST)
print('saved', DST)
for w in warnings:
    print('WARN cross-run phrase left:', w)
