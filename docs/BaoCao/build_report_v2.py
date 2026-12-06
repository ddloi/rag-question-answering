"""Build the revised report (v2) from the original .docx, adding the sections the lecturer asked for.

Numbers are read from the saved result files, so the text cannot drift from the evidence.
Formatting is cloned from existing paragraphs, tables and captions of the original report.

    python docs/BaoCao/build_report_v2.py
Then refresh fields and the table of contents with docs/BaoCao/update_fields.ps1 reports/<file>.docx (no PDF by default).
"""
import copy
import json
import re
from pathlib import Path

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.shared import Emu

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = HERE / 'Nhom04_DeTai20_BaoCao_TheoYeuCauGiangVien.docx'
DST = ROOT / 'reports' / 'Nhom04_DeTai20_BaoCao_TheoYeuCauGiangVien_v3.docx'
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


# ---------------------------------------------------------------- evidence
STATS = load(RES / 'research_v1_dataset_statistics.json')
FROZEN = load(RES / 'research_v1_test' / 'metrics.json')['qa']
V1 = load(RES / 'research_v1_improvements_test_rag_v1' / 'metrics.json')
NEW = load(RES / 'research_v1_improvements_test_rag_retrieved' / 'metrics.json')
CMP_MAIN = load(RES / 'research_v1_improvements_test_rag_retrieved' / 'comparison_proposed_vs_dense_v1.json')['comparison']
CMP_T5 = load(RES / 'research_v1_improvements_test_rag_retrieved' / 'comparison_vs_v1.json')['comparison']
CMP_RR = load(RES / 'research_v1_improvements_test_rag_v1' / 'comparison_rerank_vs_dense.json')['comparison']
DEV_V1 = load(RES / 'research_v1_ablation_dev' / 'metrics.json')
DEV_NEW = load(RES / 'research_v1_ablation_dev_rag_retrieved' / 'metrics.json')
NEW_TRAIN = load(ROOT / 'checkpoints' / 'research_v1' / 'rag_retrieved' / 'manifest.json')
LOCK = load(RES / 'research_v1_improvements_test_lock.json')
assert V1['frozen_baseline_agreement']['identical_answers'] == 300
REVIEW = RES / 'research_v1_improvements_test_rag_retrieved' / 'review'
CLAUDE = load(REVIEW / 'agent_review_claude_summary.json')['groups']
CLAUDE_AN = load(REVIEW / 'agent_review_claude_analysis.json')
LAT = load(RES / 'research_v1_latency.json')

main_em = CMP_MAIN['rerank_top2_512 vs dense_top2_512']['official']['em']
main_f1 = CMP_MAIN['rerank_top2_512 vs dense_top2_512']['official']['f1']
rr_em = CMP_RR['rerank_top2_512 vs dense_top2_512']['official']['em']
t5d_em = CMP_T5['dense_top2_512']['official']['em']
t5r_em = CMP_T5['rerank_top2_512']['official']['em']
q = {k: v for k, v in STATS['qa'].items()}
ctx = STATS['test_context_visibility_dense_top2']
chunks, docs_ = STATS['chunks'], STATS['documents']


def ci(c, digits=2):
    return f"[{signed(100 * c['ci95'][0], digits)}; {signed(100 * c['ci95'][1], digits)}]"


def qa(m, policy='official', metric='em'):
    return pct(m[policy][metric])


# ---------------------------------------------------------------- document helpers
d = docx.Document(SRC)
body = d.element.body
P, R, T, TBL, TR, TC = qn('w:p'), qn('w:r'), qn('w:t'), qn('w:tbl'), qn('w:tr'), qn('w:tc')


def text(el):
    return ''.join(t.text or '' for t in el.iter(T))


def is_index(el):
    """TOC and table-of-figures lines repeat heading/caption text; never edit them directly."""
    style = el.find(qn('w:pPr') + '/' + qn('w:pStyle'))
    return style is not None and style.get(qn('w:val')).lower().replace(' ', '').startswith(('toc', 'tableoffigures'))


def find(prefix, tag=P):
    hits = [el for el in body.iterchildren(tag) if not is_index(el) and text(el).strip().startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits))
    return hits[0]


def caption_table(title):
    hits = [el for el in body.iterchildren(P) if not is_index(el) and title in text(el)
            and el.find('.//' + qn('w:instrText')) is not None]
    assert len(hits) == 1, (title, len(hits))
    tbl = hits[0].getnext()
    assert tbl.tag == TBL, title
    return tbl


def strip(el):
    for tag in ('w:bookmarkStart', 'w:bookmarkEnd', 'w:lastRenderedPageBreak', 'w:proofErr'):
        for node in el.findall('.//' + qn(tag)):
            node.getparent().remove(node)
    return el


def set_runs(p, segments):
    """Replace all runs of paragraph p; segments: str or list of str / (str, {'b': bool, 'i': bool})."""
    runs = [r for r in p if r.tag in (R, qn('w:hyperlink'))]
    template = next((r for r in p.iter(R)), None)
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
                props = r.makeelement(qn('w:rPr'), {}); r.insert(0, props)
            for key in ('b', 'i'):
                if fmt.get(key) and props.find(qn('w:' + key)) is None:
                    props.insert(0, props.makeelement(qn('w:' + key), {}))
        t = r.makeelement(T, {qn('xml:space'): 'preserve'}); t.text = content
        r.append(t); p.append(r)
    return p


def replace_in(prefix, old, new):
    p = find(prefix)
    for t in p.iter(T):
        if t.text and old in t.text:
            t.text = t.text.replace(old, new); return p
    full = text(p)  # the phrase spans several runs: rewrite the plain paragraph as one run
    assert old in full, (prefix, old)
    assert p.find('.//' + qn('w:fldChar')) is None and p.find('.//' + qn('m:oMath')) is None, prefix
    return set_runs(p, full.replace(old, new))


TPL = {
    'h1': strip(copy.deepcopy(find('Chương 1 Giới thiệu bài toán'))),
    'h2': strip(copy.deepcopy(find('1.1 Bối cảnh'))),
    'h3': strip(copy.deepcopy(find('[E1] Dữ liệu'))),
    'body': strip(copy.deepcopy(find('Hỏi đáp dựa trên tài liệu'))),
    'cap_t': strip(copy.deepcopy(find('Bảng 4 Input và output'))),
    'cap_f': strip(copy.deepcopy(find('Hình 1 Luồng lọc QA'))),
    'src': strip(copy.deepcopy(find('Nguồn: Cài đặt và artifact'))),
    'img_ppr': copy.deepcopy(find('Hình 1 Luồng lọc QA').getprevious().find(qn('w:pPr'))),
    'tbl': copy.deepcopy(caption_table('Input và output của hệ thống')),
    'ref': strip(copy.deepcopy(find('[1] Lewis'))),
    'evid': strip(copy.deepcopy(find('data/research_v1/manifest.json'))),
}


def heading(level, title):
    return set_runs(copy.deepcopy(TPL['h%d' % level]), title)


def para(segments):
    return set_runs(copy.deepcopy(TPL['body']), segments)


def source(content):
    return set_runs(copy.deepcopy(TPL['src']), content)


def caption(kind, title):
    p = copy.deepcopy(TPL['cap_t' if kind == 'table' else 'cap_f'])
    last = [r for r in p.iter(R) if r.find(T) is not None][-1]
    last.find(T).text = ' ' + title
    return p


def set_cell(tc, content, center=False):
    ps = tc.findall(P)
    for extra in ps[1:]:
        tc.remove(extra)
    set_runs(ps[0], content)
    ppr = ps[0].find(qn('w:pPr'))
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


def add_row(tbl, cells, like=-1):
    tr = copy.deepcopy(tbl.findall(TR)[like])
    for tc, content in zip(tr.findall(TC), cells):
        center = tc.find('.//' + qn('w:jc')) is not None
        set_cell(tc, content, center=center)
    tbl.append(tr)
    return tr


def image(name, width=5832000):
    p = d.add_paragraph()
    p.add_run().add_picture(str(FIG / name), width=Emu(width))
    el = p._p
    el.remove(el.find(qn('w:pPr'))) if el.find(qn('w:pPr')) is not None else None
    el.insert(0, copy.deepcopy(TPL['img_ppr']))
    return el


def ref(content, url):
    p = copy.deepcopy(TPL['ref'])
    p.find(R).find(T).text = content
    rid = d.part.relate_to(url, RT.HYPERLINK, is_external=True)
    p.find(qn('w:hyperlink')).set(qn('r:id'), rid)
    return p


def evid(content):
    return set_runs(copy.deepcopy(TPL['evid']), content)


def after(anchor, *elements):
    for el in elements:
        anchor.addnext(el)
        anchor = el
    return anchor


def before(anchor, *elements):
    for el in elements:
        anchor.addprevious(el)
    return elements[-1]


# ================================================================ front matter
set_runs(find('Đồ án xây dựng hệ thống hỏi đáp tiếng Anh'),
         'Đồ án giải bài toán hỏi đáp miền mở có truy hồi: đầu vào là một câu hỏi kiến thức tiếng Anh, đầu ra là '
         'đáp án ngắn kèm các đoạn văn làm bằng chứng, lấy từ một corpus Wikipedia đóng thuộc TriviaQA. Nhóm xây dựng '
         'hai baseline (T5 không truy hồi; Dense retrieval kết hợp DistilBERT trích xuất), cài đặt mô hình theo bài '
         'báo nền tảng của Lewis và cộng sự (Dense retrieval kết hợp T5 sinh đáp án) và đề xuất một mô hình cải tiến '
         'gồm cross-encoder reranker và T5 được huấn luyện trên context truy hồi [1], [E1], [E2], [E6], [E9].')
set_runs(find('Phiên bản research_v1 có 3.157 tài liệu'),
         'Phiên bản research_v1 có 3.157 tài liệu, 90.667 chunks, 1.865 QA train, 200 dev và 300 test nội bộ. Trên '
         f"test, mô hình nhóm đề xuất đạt official EM/F1 {qa(NEW['qa']['rerank_top2_512'])}%/"
         f"{qa(NEW['qa']['rerank_top2_512'], metric='f1')}%, cao hơn mô hình theo bài báo "
         f"({qa(FROZEN['rag_full'])}%/{qa(FROZEN['rag_full'], metric='f1')}%) {vn(100 * main_em['delta'])} điểm EM "
         f"với CI 95% {ci(main_em)}. Hai baseline đạt {qa(FROZEN['generator_only'])}%/"
         f"{qa(FROZEN['generator_only'], metric='f1')}% (closed book) và {qa(FROZEN['retrieval_only'])}%/"
         f"{qa(FROZEN['retrieval_only'], metric='f1')}% (extractive). Cấu hình đề xuất được chọn trên dev và ghi "
         'biên bản chốt trước khi chạy test một lần. Ablation cho thấy reranker là thành phần đóng góp chính, còn '
         'T5 huấn luyện lại chỉ có ích khi đi cùng reranker [E3], [E9].')
set_runs(find('Replay inference trên Colab T4'),
         'Replay inference trên Colab T4 khớp toàn bộ 2.500 đáp án research_v1 với local; chưa tái lập training. '
         'Đánh giá tự động theo rubric trên 50 QA cho tỷ lệ supported toàn mẫu là 46,00% với Dense và 42,00% với '
         'Hybrid; đánh giá thủ công của tác giả chưa có nhãn [E4], [E5].')
replace_in('Từ khóa', 'RRF, EM, F1.', 'RRF, cross-encoder reranker, EM, F1.')
replace_in('Các ký hiệu [1]–[17]', '[1]–[17]', '[1]–[29]')
replace_in('Các ký hiệu [1]–[29]', '[E1]–[E8]', '[E1]–[E10]')

# ================================================================ chapter 1
after(find('Đề tài đặt trọng tâm vào việc đo lường'),
      heading(2, '1.2 Phát biểu bài toán'),
      para('Bài toán của đồ án là hỏi đáp miền mở có truy hồi (open-domain question answering, ODQA), thuộc nhóm '
           'tác vụ NLP đòi hỏi tri thức (knowledge-intensive) mà bài báo RAG nhắm tới [1], [18]. Khác với đọc hiểu '
           'máy như SQuAD, nơi đoạn văn chứa đáp án được cho sẵn [19], hệ thống ODQA chỉ nhận câu hỏi và phải tự tìm '
           'bằng chứng trong một kho tài liệu lớn trước khi trả lời. Đáp án là một cụm ngắn (tên riêng, thực thể, '
           'con số), nên kết quả được chấm bằng so khớp với đáp án chuẩn và các bí danh (alias) của nó [2], [7].'),
      para('Bài toán gồm hai bài toán con nối tiếp. Truy hồi (retrieval) là bài toán xếp hạng: với câu hỏi q và '
           'corpus C gồm N đoạn văn, trả về k đoạn có khả năng chứa bằng chứng cao nhất. Đọc hoặc sinh '
           '(reading/generation) nhận q cùng các đoạn đã chọn, rồi trích một span hoặc sinh chuỗi đáp án ŷ. Một hệ '
           'closed book bỏ qua bài toán con thứ nhất và chỉ dựa vào tri thức lưu trong tham số mô hình [20].'),
      caption('table', 'Đặc tả đầu vào và đầu ra của bài toán'),
      table(['Thành phần', 'Mô tả', 'Ví dụ (câu dev qb_7781)'], [
          ['Input', 'Một câu hỏi kiến thức tiếng Anh, viết tự do', 'In our solar system, the sun is composed of mostly which gas?'],
          ['Tài nguyên', 'Corpus đóng 3.157 trang Wikipedia, chia 90.667 đoạn, đã lập chỉ mục', 'Các trang Sun, Hydrogen, Helium…'],
          ['Output chính', 'Một đáp án ngắn dạng văn bản', 'Hydrogen'],
          ['Output kèm theo', 'Các đoạn văn T5 thực sự đọc (nguồn) và điểm truy hồi', 'Đoạn của trang Sun ở hạng 1'],
          ['Không thuộc input', 'Đáp án chuẩn, aliases, tài liệu gold; chỉ dùng để chấm sau suy luận', 'Canonical: Hydrogen'],
      ], [1700, 3900, 3755]),
      source('Nguồn: Đặc tả của nhóm [E6]; câu ví dụ và đáp án chuẩn lấy từ tập dev [E1]. Đây là ví dụ định dạng, không phải kết quả mô hình.'),
      para('Phát biểu hình thức: cho tập huấn luyện D = {(qᵢ, yᵢ)}, cần xây dựng hàm f(q; C) → ŷ sao cho ŷ khớp yᵢ '
           'theo EM/F1 trên các câu hỏi chưa thấy, đồng thời các đoạn văn hệ thống trả kèm phải hỗ trợ ŷ. Mục tiêu '
           'thứ hai được đo bằng faithfulness và citation correctness trên mẫu (mục @@Faithfulness và độ đúng@@).'))

set_runs(find('Mục tiêu triển khai là xây dựng pipeline'),
         'Mục tiêu triển khai là xây dựng pipeline tách rõ chia đoạn, tạo embedding và index, truy hồi, rồi sinh câu '
         'trả lời. Ba hệ bắt buộc gồm generator không retrieval, baseline truy hồi kết hợp trích xuất và RAG theo bài '
         'báo nền tảng. Từ phân tích lỗi của RAG, nhóm đề xuất một mô hình cải tiến gồm reranker và T5 huấn luyện '
         'với context truy hồi; Hybrid Dense–BM25 và bỏ context là các biến thể khảo sát [E2], [E6], [E9].')
add_row(caption_table('Câu hỏi nghiên cứu và phép đối chiếu'),
        ['RQ5 Reranker và huấn luyện trên context truy hồi có cải thiện RAG',
         'Mô hình đề xuất với Dense RAG; ablation 2 × 2 trên test đã chốt'])
replace_in('Các câu hỏi trên được trả lời bằng cùng tập test', 'Bootstrap theo cặp câu hỏi được dùng cho Hybrid–Dense và được bổ sung hậu nghiệm cho các so sánh với Dense RAG.',
           'Bootstrap theo cặp câu hỏi được dùng cho Hybrid–Dense, cho mô hình đề xuất và được bổ sung hậu nghiệm cho các so sánh với Dense RAG.')
set_runs(find('Đóng góp thực tế gồm'),
         'Đóng góp thực tế gồm một pipeline có thể truy vết input/output từng bước ở cả pha offline và online; bộ '
         'so sánh hai baseline, mô hình theo bài báo và mô hình nhóm đề xuất; kết quả EM/F1, retrieval recall và '
         'phân rã lỗi; cùng hồ sơ replay suy luận trên Colab. Mô hình đề xuất kết hợp hai kỹ thuật đã công bố '
         '(cross-encoder reranking và huấn luyện bộ sinh với đoạn gây nhiễu) vào pipeline của nhóm, chưa phải một '
         'kiến trúc RAG mới [1], [21], [26], [E1]–[E10].')
set_runs(find('Chương 2 giải thích cơ sở lý thuyết'),
         'Chương 2 trình bày cơ sở lý thuyết và công trình liên quan. Chương 3 mô tả bộ dữ liệu và đặc điểm của nó, '
         'quy trình tiền xử lý, quy trình offline/online, hai baseline, mô hình theo bài báo, mô hình nhóm đề xuất '
         'và phương pháp đánh giá; chương này không chứa kết quả thực nghiệm. Chương 4 trình bày toàn bộ kết quả: '
         'tiền xử lý, huấn luyện, hai baseline, mô hình theo bài báo, mô hình đề xuất, so sánh, phân tích lỗi, kết '
         'quả cải tiến và giới hạn. Chương 5 kết luận và nêu hướng phát triển. Tài liệu tham khảo phân biệt nguồn '
         'công bố với hồ sơ thực nghiệm nội bộ.')

# ================================================================ chapter 2
set_runs(find('Chương 2 Cơ sở lý thuyết'), 'Chương 2 Cơ sở lý thuyết và công trình liên quan')
before(find('Chương 3 Mô tả bài toán'),
       heading(2, '2.13 Cross-encoder reranking'),
       para('Bi-encoder như MiniLM mã hóa câu hỏi và đoạn văn độc lập, nên có thể tính trước vector của toàn corpus '
            'và tìm kiếm nhanh, nhưng hai chuỗi không tương tác với nhau khi mã hóa. Cross-encoder nối câu hỏi và '
            'đoạn văn thành một đầu vào duy nhất của Transformer; attention vì vậy tính trực tiếp quan hệ giữa từng '
            'token câu hỏi với từng token đoạn văn, rồi xuất một điểm liên quan s(q, p) [5], [21]. Cách này chính '
            'xác hơn nhưng chi phí tăng theo số đoạn cần chấm, nên chỉ dùng để xếp hạng lại một tập ứng viên nhỏ do '
            'bi-encoder trả về (retrieve-then-rerank) [21].'),
       para('Nogueira và Cho dùng BERT làm cross-encoder trên tập MS MARCO và cải thiện rõ chất lượng xếp hạng đoạn '
            'văn [21], [22]. Các cross-encoder nhỏ hơn, như MiniLM được chưng cất từ mô hình lớn [23], giữ phần lớn '
            'chất lượng xếp hạng với chi phí tính toán thấp hơn nhiều.'),
       heading(2, '2.14 Huấn luyện bộ sinh với context truy hồi'),
       para('Khi bộ sinh chỉ được huấn luyện với đoạn văn chứa đáp án (gold context) nhưng lúc suy luận lại đọc các '
            'đoạn do bộ truy hồi trả về, phân bố đầu vào lúc huấn luyện và lúc suy luận khác nhau: mô hình chưa quen '
            'với đoạn gây nhiễu hoặc đoạn bị cắt. Fusion-in-Decoder huấn luyện bộ sinh trực tiếp trên nhiều đoạn '
            'truy hồi [25]; RAFT trộn tài liệu gây nhiễu với tài liệu chứa đáp án khi fine-tune để mô hình học bỏ '
            'qua thông tin không liên quan [26].'),
       heading(2, '2.15 Công trình liên quan'),
       para('Bảng dưới tóm tắt các hướng tiếp cận chính của hỏi đáp miền mở và vị trí của đồ án so với từng hướng.'),
       caption('table', 'Công trình liên quan và liên hệ với đồ án'),
       table(['Công trình', 'Ý tưởng chính', 'Vai trò đối với đề tài'], [
           ['DrQA, Chen và cộng sự 2017 [27]', 'TF-IDF truy hồi Wikipedia, bộ đọc trích xuất span', 'Khung retriever–reader của baseline 2'],
           ['ORQA [28], REALM [29]', 'Học bộ truy hồi đặc cùng bộ đọc hoặc mô hình ngôn ngữ', 'Đồ án giữ bộ truy hồi cố định'],
           ['DPR, Karpukhin và cộng sự 2020 [4]', 'Bi-encoder BERT huấn luyện cho ODQA thay BM25', 'Dense retrieval bằng MiniLM có sẵn'],
           ['T5 closed book, Roberts và cộng sự 2020 [20]', 'Trả lời chỉ từ tham số mô hình', 'Baseline 1'],
           ['RAG, Lewis và cộng sự 2020 [1]', 'DPR kết hợp BART, biên hóa theo tài liệu', 'Bài báo nền tảng; mô hình theo bài báo'],
           ['FiD, Izacard và Grave 2021 [25]', 'Encoder đọc riêng từng đoạn, decoder hợp nhất', 'Hướng vượt giới hạn 512 token'],
           ['Cross-encoder reranking [21]', 'Xếp hạng lại ứng viên bằng cross-encoder', 'Thành phần 1 của mô hình đề xuất'],
           ['RAFT, Zhang và cộng sự 2024 [26]', 'Fine-tune với tài liệu gây nhiễu', 'Thành phần 2 của mô hình đề xuất'],
           ['ALCE, Gao và cộng sự 2023 [14]', 'Đánh giá sinh văn bản có trích dẫn', 'Rubric faithfulness và citation'],
       ], [2800, 3500, 3055]),
       source('Nguồn: Tổng hợp của nhóm từ các công trình được trích dẫn.'),
       para('So với các hệ trên, đồ án dùng mô hình nhỏ (T5-base, MiniLM) và corpus đóng để chạy được trên GPU 6 GB. '
            'Vì vậy số liệu của đồ án không so trực tiếp với các bảng xếp hạng đã công bố trên TriviaQA đầy đủ [2].'))

# ================================================================ chapter 3
set_runs(find('Chương 3 Mô tả bài toán'), 'Chương 3 Dữ liệu, mô hình và phương pháp đánh giá')
replace_in('Đầu vào suy luận gồm câu hỏi tiếng Anh', 'Người dùng chọn Dense hoặc Hybrid cho nhánh RAG; hai baseline giữ nguyên cấu hình.',
           'Người dùng chọn Dense, Hybrid hoặc Dense + Reranker cho nhánh RAG và chọn T5 theo bài báo hoặc T5 huấn luyện với context truy hồi; hai baseline giữ nguyên cấu hình.')
tbl4 = caption_table('Input và output của hệ thống')
add_row(tbl4, ['Mô hình đề xuất', 'Câu hỏi, 30 ứng viên Dense, reranker giữ 2', 'Đáp án sinh, context thực dùng, nguồn'], like=-2)
tbl4.append(tbl4.findall(TR)[-2])  # keep "Đánh giá ngoại tuyến" as the last row

stats_rows = [
    ['Số từ câu hỏi: trung bình (trung vị)'] + [f"{vn(q[s]['question_words']['mean'])} ({q[s]['question_words']['median']:.0f})" for s in ('train_used', 'dev', 'test')],
    ['Số từ đáp án chuẩn: trung bình'] + [vn(q[s]['answer_words']['mean']) for s in ('train_used', 'dev', 'test')],
    ['Đáp án 1 từ / không quá 3 từ'] + [f"{pct(q[s]['answer_single_word_fraction'], 1)}% / {pct(q[s]['answer_at_most_3_words_fraction'], 1)}%" for s in ('train_used', 'dev', 'test')],
    ['Số alias official: trung vị (tối đa)'] + [f"{q[s]['official_aliases']['median']:.0f} ({q[s]['official_aliases']['max']})" for s in ('train_used', 'dev', 'test')],
    ['Số tài liệu nguồn mỗi câu: trung bình'] + [vn(q[s]['gold_docs_per_question']['mean']) for s in ('train_used', 'dev', 'test')],
    ['Đáp án là tên riêng / số, năm / cụm thường'] + [' / '.join(pct(q[s]['answer_kind'].get(k, 0) / q[s]['n'], 1) for k in ('proper_name', 'number_or_year', 'common_phrase')) + '%' for s in ('train_used', 'dev', 'test')],
    ['Câu hỏi Which / What / Who'] + [' / '.join(pct(q[s]['question_type'].get(k, 0) / q[s]['n'], 1) for k in ('which', 'what', 'who')) + '%' for s in ('train_used', 'dev', 'test')],
    ['Corpus chứa chuỗi đáp án official', 'Theo tiêu chí lọc', pct(STATS['corpus_answer_support']['dev']['official']) + '%', pct(STATS['corpus_answer_support']['test']['official']) + '%'],
]
after(find('Corpus chung gồm toàn bộ entity pages'),
      heading(2, '3.3 Phân tích đặc điểm bộ dữ liệu'),
      para('TriviaQA gồm các câu hỏi đố vui do người viết, được ghép với tài liệu bằng chứng thu thập tự động [2]. '
           'Bảng dưới thống kê tập con đã dùng; mọi số được tính lại từ các file dữ liệu đã chốt [E1], [E10].'),
      caption('table', 'Đặc điểm câu hỏi và đáp án theo tập'),
      table(['Đặc điểm', 'Train 1.865', 'Dev 200', 'Test 300'], stats_rows, [3655, 1900, 1900, 1900], center_cols=(1, 2, 3)),
      source('Nguồn: Thống kê từ dữ liệu research_v1 [E1], [E10]. Loại đáp án phân theo quy tắc chữ hoa/chữ số, là ước lượng thô.'),
      image('fig_data_lengths.png'),
      caption('figure', 'Phân bố độ dài câu hỏi và đáp án theo tập'),
      source('Nguồn: [E10]; tỷ lệ tính trên từng tập, nên ba tập có kích thước khác nhau vẫn so được.'),
      image('fig_question_types.png', 5300000),
      caption('figure', 'Phân bố từ để hỏi theo tập'),
      source('Nguồn: [E10]; từ để hỏi đầu tiên xuất hiện trong câu, ví dụ “The Goya Gate is located at which museum?” thuộc Which.'),
      para(f"Câu hỏi ngắn, khoảng {vn(q['train_used']['question_words']['mean'], 0)}–{vn(q['test']['question_words']['mean'], 0)} "
           f"từ, nhưng giàu thực thể. Hơn một nửa đáp án chỉ có một từ và trên {pct(q['test']['answer_at_most_3_words_fraction'], 0)}% "
           'không quá ba từ, nên đây là bài toán sinh đáp án ngắn, không phải sinh đoạn văn. Đặc điểm này giải thích '
           'vì sao giới hạn 32 token đầu ra là đủ và vì sao EM được dùng làm chỉ số chính.'),
      para(f"Khoảng {pct(q['test']['answer_kind']['proper_name'] / q['test']['n'], 0)}% đáp án test là tên riêng; câu "
           'hỏi chủ yếu dạng Which và What (trên 80%), thường nêu sẵn loại thực thể cần trả như “which country” hay '
           '“what type of creature”. Trả sai loại thực thể vì vậy là một dạng lỗi cần theo dõi ở Chương 4. Mỗi đáp '
           f"án có trung vị {q['test']['official_aliases']['median']:.0f} alias official, có câu hơn 100 alias, gồm biến "
           'thể chính tả, tên đầy đủ và tên ngắn; đây là nguồn gốc của chênh lệch giữa chấm official và canonical.'),
      para(f"Tài liệu Wikipedia dài và lệch phải: trung bình {vn(docs_['words']['mean'], 0)} từ, trung vị "
           f"{vn(docs_['words']['median'], 0)} từ, dài nhất {vn(docs_['words']['max'], 0)} từ, tương ứng trung bình "
           f"{vn(docs_['chunks_per_document']['mean'], 1)} chunk mỗi tài liệu. Tìm đúng tài liệu vì vậy chưa đồng "
           'nghĩa tìm đúng đoạn chứa đáp án. Corpus chứa chuỗi đáp án cho gần như mọi câu dev và test, nên lỗi chủ '
           'yếu nằm ở khâu truy hồi và sinh, không ở độ phủ của corpus. Ba tập có phân bố độ dài và loại câu hỏi '
           'tương tự; câu dev và test dài hơn train khoảng 1–1,6 từ và có tỷ lệ Which cao hơn, vì chúng lấy từ '
           'official validation còn train lấy từ official train.'))

set_runs(find('3.4 Kiến trúc và luồng xử lý'), '3.5 Kiến trúc và quy trình offline/online')
after(find('Các passage được gắn số nguồn và tiêu đề'),
      para('Quy trình của mọi mô hình được tách thành hai pha. Pha offline chạy một lần trước khi có người dùng: '
           'làm sạch và chia đoạn corpus, mã hóa chunk, dựng chỉ mục FAISS và BM25, huấn luyện các bộ sinh. Pha '
           'online chạy cho từng câu hỏi: mã hóa câu hỏi, truy hồi, chọn context, sinh hoặc trích đáp án. Tách hai '
           'pha giúp các chi phí lớn (mã hóa 90.667 chunk, fine-tune T5) không lặp lại khi trả lời và cho phép đo '
           'độ trễ online riêng.'),
      image('fig_offline_online.png'),
      caption('figure', 'Quy trình offline và online của hai baseline, mô hình bài báo và mô hình đề xuất'),
      source('Nguồn: Nhóm xây dựng từ cài đặt [E6], [E9]. Hàng offline dùng chung cho mọi mô hình có truy hồi.'),
      caption('table', 'Pha offline và online của từng mô hình'),
      table(['Mô hình', 'Pha offline', 'Pha online (mỗi câu hỏi)'], [
          ['Baseline 1: T5 closed book', 'Fine-tune T5-base trên 1.865 QA với context rỗng; không cần chỉ mục', 'Câu hỏi → T5 → đáp án; không truy hồi, không nguồn'],
          ['Baseline 2: Dense + DistilBERT', 'Dựng chỉ mục MiniLM/FAISS; DistilBERT SQuAD dùng sẵn', 'Mã hóa câu hỏi → FAISS top 3 → DistilBERT chọn span từng đoạn → span điểm cao nhất'],
          ['Mô hình bài báo: Dense RAG T5', 'Chỉ mục MiniLM/FAISS; fine-tune T5-base với 1 passage gold', 'Mã hóa câu hỏi → FAISS top 2 → nối context ≤ 512 token → T5 sinh đáp án'],
          ['Mô hình nhóm đề xuất', 'Chỉ mục MiniLM/FAISS; tải cross-encoder; fine-tune T5-base với 2 passage Dense + reranker', 'Mã hóa câu hỏi → FAISS top 30 → cross-encoder chấm lại 30 cặp → top 2 → T5 mới sinh đáp án'],
      ], [2400, 3400, 3555]),
      source('Nguồn: Cài đặt [E6], [E9]. Hybrid giống mô hình bài báo nhưng thay FAISS top 2 bằng RRF của Dense và BM25.'))

set_runs(find('3.5 Baseline thứ nhất là T5'), '3.6 Baseline 1: T5 không truy hồi (closed book)')
set_runs(find('3.6 Baseline thứ hai là truy hồi'), '3.7 Baseline 2: Dense retrieval và DistilBERT trích xuất')
set_runs(find('3.7 Mô hình nhóm chọn là Dense RAG'), '3.8 Mô hình theo bài báo: Dense RAG với T5')
replace_in('Chênh lệch giữa positive context lúc train', 'chưa phải kết luận nguyên nhân được chứng minh bằng một ablation riêng [E2], [E3].',
           'được kiểm chứng bằng mô hình đề xuất ở mục tiếp theo [E2], [E3], [E9].')

new_ctx = NEW_TRAIN['context_counts']
after(find('Chênh lệch giữa positive context lúc train'),
      heading(2, '3.9 Mô hình nhóm đề xuất: Reranker và T5 huấn luyện với context truy hồi'),
      para('Mô hình đề xuất nhắm vào hai điểm yếu của pipeline theo bài báo. Thứ nhất, chỉ hai passage đầu được '
           'đưa vào T5 trong 512 token, nên thứ tự xếp hạng quyết định bằng chứng mà bộ sinh nhìn thấy. Thứ hai, T5 '
           'được huấn luyện với passage gold nhưng suy luận với passage truy hồi (mục @@Huấn luyện bộ sinh với context truy hồi@@). Nhóm sửa hai khâu tương '
           'ứng, giữ nguyên corpus, bộ embedding, chỉ mục, prompt, ngân sách 512 token và siêu tham số huấn luyện [E9].'),
      para([('Thành phần 1, reranker. ', {'b': True}),
            'FAISS trả 30 ứng viên Dense; cross-encoder ms-marco-MiniLM-L6-v2 chấm từng cặp (câu hỏi, tiêu đề + '
            'đoạn văn), sắp xếp lại theo điểm (hòa thì giữ thứ tự Dense) và giữ 2 đoạn đầu cho T5. Reranker chỉ đổi '
            'đoạn nào được đọc, không đổi số đoạn hay ngân sách token [21], [24].']),
      para([('Thành phần 2, T5 huấn luyện với context truy hồi. ', {'b': True}),
            'Cùng 1.865 câu train, cùng T5-base và siêu tham số như mô hình bài báo, nhưng context huấn luyện là hai '
            'đoạn đứng đầu sau rerank. Nếu đáp án không xuất hiện trong phần T5 đọc được, đoạn gold được ghép với '
            'đoạn truy hồi tốt nhất không phải gold theo thứ tự ngẫu nhiên có seed, để nhãn luôn có căn cứ trong '
            'context. Dev dùng đúng top 2 sau rerank, không chèn gold, giống lúc suy luận [26], [E9].']),
      para('Mô hình đề xuất là tổ hợp hai thành phần. Để biết đóng góp của từng thành phần, nhóm đánh giá thêm hai '
           'cấu hình ablation: chỉ thêm reranker (giữ T5 bài báo) và chỉ thay T5 (giữ Dense).'),
      caption('table', 'So sánh mô hình bài báo và mô hình nhóm đề xuất'),
      table(['Thành phần', 'Mô hình bài báo', 'Mô hình nhóm đề xuất'], [
          ['Truy hồi', 'MiniLM + FAISS, lấy top 2', 'MiniLM + FAISS top 30 → cross-encoder → top 2'],
          ['Context huấn luyện T5', '1 passage gold', '2 passage truy hồi; gold + đoạn nhiễu khi đáp án không hiện'],
          ['Generator', 'T5-base, 351 bước, chọn checkpoint theo dev loss', 'Giống, chỉ khác context huấn luyện'],
          ['Context suy luận', 'Tối đa 2 passage, 512 token', 'Giống'],
          ['Chi phí online thêm', 'Không', '30 lượt cross-encoder mỗi câu hỏi'],
      ], [2355, 3300, 3700]),
      source('Nguồn: Cài đặt và manifest huấn luyện [E2], [E9].'))

set_runs(find('3.8 Các mô hình và cấu hình cài đặt khác'), '3.10 Các mô hình và cấu hình cài đặt khác')
tbl6 = caption_table('Các hệ thống và vai trò đối chiếu')
for tr in tbl6.findall(TR):
    cells = tr.findall(TC)
    if text(cells[0]).strip() == 'rag_hybrid':
        set_cell(cells[2], 'Biến thể truy hồi')
add_row(tbl6, ['rerank + T5 v1', 'Cùng T5 RAG; Dense 30 → reranker → 2 passage', 'Ablation thành phần 1'])
add_row(tbl6, ['dense + T5 mới', 'T5 huấn luyện với context truy hồi; Dense context', 'Ablation thành phần 2'])
add_row(tbl6, ['rerank + T5 mới', 'T5 huấn luyện với context truy hồi; reranker context', 'Mô hình nhóm đề xuất'])
set_runs(find('Nhóm chưa chạy reranker, query rewriting'),
         'Ngoài mô hình đề xuất, nhóm chạy ablation số passage (1, 2, 3) và ngân sách token (512, 1024) trên dev. '
         'Query rewriting và ablation chunk size chưa được chạy vì cần dựng lại chỉ mục và huấn luyện lại. Đường '
         'recall theo k là phép đánh giá retrieval trên cùng index, không phải thử nghiệm thay số passage đưa vào '
         'generator. Các mô hình demo lịch sử được giữ riêng, không trộn điểm với các cấu hình nghiên cứu [E3], '
         '[E8], [E9].')
set_runs(find('3.9 Quy trình huấn luyện và khóa thực nghiệm'), '3.11 Quy trình huấn luyện và khóa thực nghiệm')
set_runs(find('3.10 Thiết kế đánh giá và quản lý bằng chứng'), '3.12 Phương pháp đánh giá mô hình')
after(find('3.12 Phương pháp đánh giá mô hình'),
      para('Bảng dưới liệt kê các chỉ số dùng để đánh giá mô hình; định nghĩa và công thức ở mục @@Chỉ số đánh giá truy hồi@@–@@Ablation và bất định@@.'),
      caption('table', 'Các chỉ số và cách đánh giá mô hình'),
      table(['Khía cạnh', 'Chỉ số', 'Áp dụng cho'], [
          ['Câu trả lời', 'EM và F1 theo hai policy official và canonical', 'Mọi mô hình, 200 dev và 300 test'],
          ['Truy hồi', 'Doc hit@k, doc recall@k, answer recall@k (k = 1, 2, 3, 5, 10), MRR@30', 'Dense, BM25, Hybrid, Dense + reranker'],
          ['Bằng chứng', 'Faithfulness, citation correctness theo rubric', 'Mẫu 50 QA × 2 hệ'],
          ['Phân rã lỗi', 'Năm nhóm proxy lexical', 'Các nhánh RAG'],
          ['Bất định', 'Paired bootstrap 2.000 lần theo câu hỏi, CI 95%', 'Mọi so sánh theo cặp'],
          ['Tái lập', 'So khớp đáp án với run đã chốt; replay Colab', 'Cấu hình mốc Dense RAG'],
          ['Chi phí', 'Thời gian suy luận trung bình mỗi câu theo từng thành phần', 'Mọi mô hình, 100 câu test'],
      ], [1900, 4300, 3155]),
      source('Nguồn: Bộ đánh giá [E6], [E9].'),
      para('Mọi lựa chọn cấu hình của mô hình đề xuất dựa trên dev. Trước khi chạy test, nhóm ghi biên bản chốt '
           'gồm bốn cấu hình (mô hình bài báo, hai ablation, mô hình đề xuất), giả thuyết chính, mã băm dữ liệu, '
           'model và mã nguồn; test chỉ chạy một lần cho các cấu hình này và mọi kết quả đều được báo cáo. Lần chạy '
           'đầu dừng sau câu thứ nhất do lỗi đặt tên biến trong script; lỗi được sửa, ghi vào phần bổ sung của biên '
           'bản và toàn bộ được chạy lại với cấu hình không đổi [E9].'))

# ================================================================ chapter 4
set_runs(find('Chương 4 Kết quả triển khai mô hình'), 'Chương 4 Kết quả thực nghiệm')
after(find('Chương 4 Kết quả thực nghiệm'),
      heading(2, '4.1 Kết quả tiền xử lý'),
      para('Bảng dưới là kết quả của từng bước tiền xử lý trên dữ liệu đã chốt [E1], [E10].'),
      caption('table', 'Kết quả từng bước tiền xử lý'),
      table(['Bước', 'Đầu vào', 'Kết quả'], [
          ['Chọn QA train', 'Official train TriviaQA', '2.000 QA ứng viên'],
          ['Tìm positive chunk', '2.000 QA', '1.866 đạt; 134 loại vì không thấy chuỗi canonical trong tài liệu nguồn'],
          ['Kiểm tra ngân sách token', '1.866 QA', '1.865 QA dùng chung cho mọi T5'],
          ['Chia dev/test', '500 QA official validation', '200 dev, 300 test; trùng câu hỏi = 0'],
          ['Làm sạch, loại trùng tài liệu', 'Entity pages của các QA', f"3.157 tài liệu, trung bình {vn(docs_['words']['mean'], 0)} từ"],
          ['Chunking 200 từ, overlap 40', '3.157 tài liệu', f"90.667 chunk, trung bình {vn(chunks['words']['mean'], 0)} từ, {vn(docs_['chunks_per_document']['mean'], 1)} chunk mỗi tài liệu"],
          ['Embedding MiniLM, tối đa 256 token', '90.667 chunk', f"90.667 vector 384 chiều; {pct(chunks['minilm_truncated_fraction'], 1)}% chunk dài hơn 256 token bị cắt khi nhúng"],
          ['Dựng chỉ mục', '90.667 vector', 'FAISS IndexFlatIP 90.667 mục; BM25 trên cùng chunk'],
      ], [2700, 2500, 4155]),
      source('Nguồn: Manifest dữ liệu [E1] và thống kê [E10].'),
      image('fig_chunk_tokens.png'),
      caption('figure', 'Phân bố số token của chunk theo tokenizer MiniLM và T5'),
      source('Nguồn: [E10]; n = 90.667 chunk. Giá trị trên 450 token được gộp vào cột cuối.'),
      para(f"Một chunk 200 từ có trung vị {chunks['minilm_tokens']['median']:.0f} token MiniLM và "
           f"{chunks['t5_tokens']['median']:.0f} token T5. Hệ quả thứ nhất: {pct(chunks['minilm_truncated_fraction'], 1)}% "
           'chunk vượt giới hạn 256 token của MiniLM, nên vector chỉ biểu diễn phần đầu chunk; phần đuôi chỉ tìm được '
           'qua BM25 hoặc nhờ đoạn chồng lấn kế tiếp. Hệ quả thứ hai: hai chunk cộng câu hỏi đã vượt 512 token của '
           f"T5. Trên 300 câu test, đoạn thứ nhất được T5 đọc trọn ở {pct(ctx['passage_1_fully_visible'], 1)}% câu, "
           f"nhưng đoạn thứ hai chỉ đọc trọn ở {pct(ctx['passage_2_fully_visible'], 1)}% câu, trung bình còn "
           f"{pct(ctx['passage_2_visible_fraction']['mean'], 1)}% nội dung; {pct(ctx['input_at_512_budget_fraction'], 0)}% "
           'đầu vào chạm trần 512 token. Vì vậy vị trí của đoạn chứa đáp án quan trọng hơn việc tăng số đoạn [E10].'))

for old, new in (('4.1 Môi trường và kết quả huấn luyện', '4.2 Môi trường và kết quả huấn luyện'),
                 ('4.2 Hệ thống demo và kết quả vận hành', '4.3 Hệ thống demo và kết quả vận hành'),
                 ('4.3 Kết quả câu trả lời của năm cấu hình', '4.4 Kết quả của hai baseline và mô hình theo bài báo')):
    set_runs(find(old), new)
add_row(caption_table('Kết quả fine tuning của hai T5'),
        ['T5 RAG mới (đề xuất)', '1865', str(NEW_TRAIN['optimizer_steps']), '117', vn(NEW_TRAIN['best_validation_loss'], 4),
         vn(NEW_TRAIN['elapsed_seconds'] / 60), vn(NEW_TRAIN['peak_gpu_allocated_bytes'] / 2 ** 30)])
replace_in('Nguồn: Manifest và trainer state [E2].', 'Nguồn: Manifest và trainer state [E2].',
           'Nguồn: Manifest và trainer state [E2], [E9]. Dev loss của T5 mới tính trên context sau rerank nên không so trực tiếp với hai dòng trên.')
after(find('Cả hai model hoàn tất 351 bước cập nhật'),
      para(f"Với T5 của mô hình đề xuất, bước dựng context huấn luyện cho {vn(new_ctx['retrieved'], 0)} câu "
           f"({pct(new_ctx['retrieved'] / 1865, 0)}%) dùng nguyên hai đoạn truy hồi và {new_ctx['gold_plus_distractor']} "
           f"câu ({pct(new_ctx['gold_plus_distractor'] / 1865, 0)}%) dùng đoạn gold kèm đoạn gây nhiễu; không câu nào bị "
           'loại. Mô hình cũng hoàn tất 351 bước, checkpoint tốt nhất ở step 117 (cuối epoch 1) [E9].'))
replace_in('Giao diện research cho nhập câu hỏi', 'chọn Dense/Hybrid,', 'chọn Dense, Hybrid hoặc Dense + Reranker, chọn T5 bài báo hoặc T5 mới,')

r_dense, r_rr = V1['retrieval']['dense'], V1['retrieval']['rerank']
dev_rows = []
for name, label in (('dense_top1_512', 'Dense, 1 passage, 512 token'), ('dense_top2_512', 'Dense, 2 passage, 512 token (mốc)'),
                    ('dense_top3_512', 'Dense, 3 passage, 512 token'), ('dense_top2_1024', 'Dense, 2 passage, 1024 token'),
                    ('dense_top3_1024', 'Dense, 3 passage, 1024 token'), ('rerank_top1_512', 'Reranker, 1 passage, 512 token'),
                    ('rerank_top2_512', 'Reranker, 2 passage, 512 token'), ('rerank_top3_512', 'Reranker, 3 passage, 512 token')):
    dev_rows.append([label, qa(DEV_V1['qa'][name]), qa(DEV_NEW['qa'][name]),
                     pct(DEV_V1['context'][name]['mean_visible_fraction'], 0) + '%'])
before(find('4.5 Kết quả đánh giá mức hỗ trợ và nguồn'),
       heading(2, '4.6 Kết quả mô hình nhóm đề xuất và ablation'),
       para('Các cấu hình dưới đây chạy trên cùng 300 câu test theo biên bản chốt trước [E9]. Cấu hình mốc Dense RAG '
            'T5 trong lượt này cho 300/300 đáp án trùng với kết quả research_v1 ở mục @@Kết quả mô hình baseline và mô hình theo bài báo@@, nên các con số so sánh '
            'trực tiếp được với nhau.'),
       caption('table', 'Kết quả test của mô hình đề xuất và hai ablation'),
       table(['Cấu hình', 'Official EM (%)', 'Official F1 (%)', 'Canonical EM (%)', 'Canonical F1 (%)'], [
           ['Mô hình bài báo: Dense + T5', qa(V1['qa']['dense_top2_512']), qa(V1['qa']['dense_top2_512'], metric='f1'), qa(V1['qa']['dense_top2_512'], 'canonical'), qa(V1['qa']['dense_top2_512'], 'canonical', 'f1')],
           ['Ablation 1: Reranker + T5 bài báo', qa(V1['qa']['rerank_top2_512']), qa(V1['qa']['rerank_top2_512'], metric='f1'), qa(V1['qa']['rerank_top2_512'], 'canonical'), qa(V1['qa']['rerank_top2_512'], 'canonical', 'f1')],
           ['Ablation 2: Dense + T5 mới', qa(NEW['qa']['dense_top2_512']), qa(NEW['qa']['dense_top2_512'], metric='f1'), qa(NEW['qa']['dense_top2_512'], 'canonical'), qa(NEW['qa']['dense_top2_512'], 'canonical', 'f1')],
           ['Đề xuất: Reranker + T5 mới', qa(NEW['qa']['rerank_top2_512']), qa(NEW['qa']['rerank_top2_512'], metric='f1'), qa(NEW['qa']['rerank_top2_512'], 'canonical'), qa(NEW['qa']['rerank_top2_512'], 'canonical', 'f1')],
       ], [3155, 1550, 1550, 1550, 1550], center_cols=(1, 2, 3, 4)),
       source('Nguồn: [E9]; n = 300 QA test, một training seed; chạy một lần theo biên bản chốt.'),
       caption('table', 'Truy hồi trên test trước và sau reranker'),
       table(['Chỉ số (%)', 'Dense', 'Dense + reranker'], [
           ['Doc hit@1', pct(r_dense['doc_hit_rate@1']), pct(r_rr['doc_hit_rate@1'])],
           ['Doc hit@5', pct(r_dense['doc_hit_rate@5']), pct(r_rr['doc_hit_rate@5'])],
           ['Official answer recall@1', pct(r_dense['official_answer_recall@1']), pct(r_rr['official_answer_recall@1'])],
           ['Official answer recall@2', pct(r_dense['official_answer_recall@2']), pct(r_rr['official_answer_recall@2'])],
           ['Official answer recall@5', pct(r_dense['official_answer_recall@5']), pct(r_rr['official_answer_recall@5'])],
           ['Canonical answer recall@2', pct(r_dense['canonical_answer_recall@2']), pct(r_rr['canonical_answer_recall@2'])],
       ], [4355, 2500, 2500], center_cols=(1, 2)),
       source('Nguồn: [E9]; reranker chỉ xếp lại 30 ứng viên Dense nên recall@30 không đổi. Hai passage đầu (k = 2) là phần T5 đọc.'),
       image('fig_results_test.png'),
       caption('figure', 'Official EM và F1 trên test của mọi mô hình'),
       source('Nguồn: [E3], [E9]; n = 300 QA test, một training seed.'),
       para('Ablation số passage và ngân sách token được chạy trên dev, trước khi chốt cấu hình test. Bảng dưới cho '
            'official EM của hai bộ sinh với cùng retrieval.'),
       caption('table', 'Ablation số passage, ngân sách token và reranker trên dev'),
       table(['Cấu hình (dev, n = 200)', 'EM T5 bài báo (%)', 'EM T5 mới (%)', 'Phần passage T5 đọc'], dev_rows,
             [3655, 1900, 1900, 1900], center_cols=(1, 2, 3)),
       source('Nguồn: [E9]; official EM; cột cuối là tỷ lệ ký tự của các passage được chọn còn lại sau giới hạn token (T5 bài báo).'))
set_runs(find('4.5 Kết quả đánh giá mức hỗ trợ và nguồn'), '4.7 Kết quả đánh giá mức hỗ trợ và nguồn')
set_runs(find('4.6 Kiểm chứng suy luận trên Colab'), '4.8 Kiểm chứng suy luận trên Colab')

# ================================================================ chapter 5
set_runs(find('Chương 5 Phân tích kết quả thực nghiệm'), 'Chương 5 So sánh và phân tích kết quả')
cmp_rows = [
    ['Baseline 1', 'T5 closed book', qa(FROZEN['generator_only']), qa(FROZEN['generator_only'], metric='f1'), '−49,33 [−55,33; −43,33]'],
    ['Baseline 2', 'Dense + DistilBERT', qa(FROZEN['retrieval_only']), qa(FROZEN['retrieval_only'], metric='f1'), '−4,33 [−9,67; +0,67]'],
    ['Bài báo', 'Dense RAG T5', qa(FROZEN['rag_full']), qa(FROZEN['rag_full'], metric='f1'), '—'],
    ['Biến thể', 'Hybrid RRF + T5', qa(FROZEN['rag_hybrid']), qa(FROZEN['rag_hybrid'], metric='f1'), '−1,33 [−6,00; +3,33]'],
    ['Ablation 1', 'Reranker + T5 bài báo', qa(V1['qa']['rerank_top2_512']), qa(V1['qa']['rerank_top2_512'], metric='f1'), f"{signed(100 * rr_em['delta'])} {ci(rr_em)}"],
    ['Ablation 2', 'Dense + T5 mới', qa(NEW['qa']['dense_top2_512']), qa(NEW['qa']['dense_top2_512'], metric='f1'), f"{signed(100 * t5d_em['delta'])} {ci(t5d_em)}"],
    ['Đề xuất', 'Reranker + T5 mới', qa(NEW['qa']['rerank_top2_512']), qa(NEW['qa']['rerank_top2_512'], metric='f1'), f"{signed(100 * main_em['delta'])} {ci(main_em)}"],
]
after(find('Chương 5 So sánh và phân tích kết quả'),
      heading(2, '5.1 So sánh tổng hợp các mô hình'),
      caption('table', 'So sánh tổng hợp trên 300 câu test'),
      table(['Vai trò', 'Mô hình', 'EM (%)', 'F1 (%)', 'ΔEM so với bài báo [CI 95%]'], cmp_rows,
            [1400, 2600, 1100, 1100, 3155], center_cols=(2, 3, 4)),
      source('Nguồn: [E3], [E9]; official policy, n = 300, paired bootstrap 2.000 lần, seed 42. CI của hai baseline lấy từ bảng chênh lệch ở mục @@Hiệu quả của RAG so với hai baseline@@.'),
      para(f"Mô hình đề xuất có EM và F1 cao nhất. So với mô hình theo bài báo, EM tăng {vn(100 * main_em['delta'])} điểm "
           f"({main_em['wins']} câu sửa đúng, {main_em['losses']} câu làm sai), CI 95% {ci(main_em)} không chứa 0; F1 tăng "
           f"{vn(100 * main_f1['delta'])} điểm, CI {ci(main_f1)}. Giả thuyết chính trong biên bản chốt được ủng hộ. "
           f"Khoảng cách với baseline extractive tăng từ 4,33 lên {vn(100 * (NEW['qa']['rerank_top2_512']['official']['em'] - FROZEN['retrieval_only']['official']['em']))} "
           'điểm EM. Kết luận này thuộc một training seed và corpus đóng; CI chỉ phản ánh biến thiên theo câu hỏi.'))
e_dense, e_rr, e_new = (V1['error_breakdown']['dense_top2_512']['official'], V1['error_breakdown']['rerank_top2_512']['official'],
                        NEW['error_breakdown']['rerank_top2_512']['official'])
before(find('5.7 Độ tin cậy và giới hạn'),
       heading(2, '5.8 Phân tích kết quả cải tiến'),
       para(f"Ablation 2 × 2 tách đóng góp của hai thành phần (bảng dưới). Reranker có tác động lớn và nhất quán: "
            f"{signed(100 * rr_em['delta'])} điểm EM với T5 bài báo và "
            f"{signed(100 * (NEW['qa']['rerank_top2_512']['official']['em'] - NEW['qa']['dense_top2_512']['official']['em']))} "
            f"điểm với T5 mới. Ngược lại, T5 huấn luyện với context truy hồi không cải thiện khi đi với Dense "
            f"({signed(100 * t5d_em['delta'])} điểm, CI {ci(t5d_em)}) nhưng cải thiện khi đi với reranker "
            f"({signed(100 * t5r_em['delta'])} điểm, CI {ci(t5r_em)}). Hai thành phần bổ trợ nhau: T5 mới được huấn "
            'luyện trên chính phân bố context do reranker tạo ra, nên phát huy tốt nhất khi suy luận cùng phân bố đó.'),
       caption('table', 'Official EM trên test theo bộ truy hồi và bộ sinh'),
       table(['Bộ sinh \\ Truy hồi', 'Dense top 2 (%)', 'Dense 30 → reranker top 2 (%)'], [
           ['T5 bài báo (1 passage gold)', qa(V1['qa']['dense_top2_512']), qa(V1['qa']['rerank_top2_512'])],
           ['T5 mới (context truy hồi)', qa(NEW['qa']['dense_top2_512']), qa(NEW['qa']['rerank_top2_512'])],
       ], [3755, 2600, 3000], center_cols=(1, 2)),
       source('Nguồn: [E9]; n = 300 QA test.'),
       para(f"Reranker cải thiện đúng khâu truy hồi: official answer recall@1 tăng từ {pct(r_dense['official_answer_recall@1'])}% "
            f"lên {pct(r_rr['official_answer_recall@1'])}% và @2 từ {pct(r_dense['official_answer_recall@2'])}% lên "
            f"{pct(r_rr['official_answer_recall@2'])}%. Số câu thiếu chuỗi đáp án trong top 5 giảm từ "
            f"{e_dense['retrieval_answer_string_missing']} xuống {e_rr['retrieval_answer_string_missing']}, số câu context "
            f"chọn thiếu hoặc bị cắt giảm từ {e_dense['context_selection_or_truncation']} xuống "
            f"{e_rr['context_selection_or_truncation']}. Vì reranker đưa đoạn chứa đáp án lên vị trí 1, vị trí gần như "
            'luôn được T5 đọc trọn, nó cũng giảm thiệt hại do giới hạn 512 token gây ra (mục @@Kết quả tiền xử lý@@).'),
       image('fig_error_shift.png'),
       caption('figure', 'Phân rã kết quả trên test của mô hình bài báo, khi thêm reranker và mô hình đề xuất'),
       source('Nguồn: [E9]; official policy, n = 300; nhãn proxy lexical theo [E6].'),
       para(f"Nhóm “sinh sai dù context có đáp án” không giảm: {e_dense['generation_wrong_with_answer_string_in_context']} câu "
            f"ở mô hình bài báo, {e_rr['generation_wrong_with_answer_string_in_context']} câu khi thêm reranker và "
            f"{e_new['generation_wrong_with_answer_string_in_context']} câu ở mô hình đề xuất. Reranker đưa chuỗi đáp án vào "
            'context ở nhiều câu trước đây thuộc nhóm truy hồi trượt, nên số câu thuộc nhóm này tăng; T5 mới kéo nó '
            'xuống lại. Đây vẫn là nhóm lỗi lớn nhất của mô hình đề xuất.'),
       para('Trên dev, riêng T5 mới tăng 7,5 điểm EM khi đi với Dense, nhưng hiệu ứng này không lặp lại trên test. '
            'Nguyên nhân khả dĩ là dev đã được dùng để chọn checkpoint (theo dev loss) và chọn cấu hình, nên kết quả '
            'dev lạc quan; đây cũng là lý do nhóm chạy test theo biên bản chốt thay vì báo số dev. Kết luận về T5 mới '
            'vì vậy chỉ ở mức: hữu ích khi kết hợp với reranker, chưa có bằng chứng khi đứng riêng.'),
       para('Ablation trên dev xác nhận nút thắt ngân sách token: thêm passage thứ ba ở 512 token không đổi đáp án nào '
            '(200/200 câu giống cấu hình hai passage) vì passage thứ ba gần như bị cắt hết; nâng ngân sách lên 1024 '
            'token tăng EM 2 điểm nhưng CI chứa 0, có thể do T5 chỉ được huấn luyện ở 512 token. Chọn đúng hai đoạn '
            '(reranker) hiệu quả hơn đưa thêm đoạn.'),
       para('Ví dụ, với câu dev “In our solar system, the sun is composed of mostly which gas?”, mô hình bài báo trả '
            'Helium dù context có chuỗi Hydrogen, còn mô hình đề xuất trả Hydrogen. Trường hợp Martina Hingis cho thấy '
            'cần thận trọng: mô hình mới trả Switzerland, khớp nhãn, nhưng nhãn này đã bị đánh dấu nghi vấn vì bà sinh '
            'tại Košice, nay thuộc Slovakia [E8]. Một lần khớp nhãn như vậy không chứng minh mô hình đúng hơn về sự thật.'),
       para('Về chi phí, reranker chấm thêm 30 cặp mỗi câu hỏi bằng một MiniLM 6 lớp; trên RTX 3050, một yêu cầu demo '
            f"gồm ba hệ và reranker mất khoảng 2,5 giây. Huấn luyện T5 mới mất {vn(NEW_TRAIN['elapsed_seconds'] / 60, 1)} "
            'phút với cùng số bước và độ dài input như T5 bài báo (10,7 phút); chênh lệch thời gian chưa được kiểm soát '
            'nên không dùng để so sánh hiệu năng.'))
replace_in('Kết quả gợi ý cần xem đồng thời lựa chọn passage', 'Muốn kiểm chứng giải pháp cần một ablation mới, giữ holdout độc lập và ghi lại chi phí [E3], [E6].',
           'Mục @@Kết quả cải tiến và phân tích@@ trình bày ablation và giải pháp đã kiểm chứng trên test theo biên bản chốt [E3], [E6], [E9].')
replace_in('Về mô hình, nghiên cứu chỉ có một training seed', 'Checkpoint RAG được train với positive chunk nhưng test trên retrieved context.',
           'Checkpoint RAG theo bài báo được train với positive chunk nhưng test trên retrieved context; mô hình đề xuất giảm khác biệt này nhưng vẫn dùng đoạn gold cho một phần câu train.')

# ================================================================ chapter 6
set_runs(find('Đồ án đã hiện thực ba hệ yêu cầu'),
         'Đồ án đã hiện thực hai baseline, mô hình theo bài báo và một mô hình nhóm đề xuất trên TriviaQA subset cố '
         'định, với pipeline tách rõ pha offline và online. Theo kết quả ở Chương 4, mô hình đề xuất (reranker và T5 '
         'huấn luyện với context truy hồi) cho EM và F1 cao nhất trên tập test, và chênh lệch so với mô hình theo bài '
         'báo có khoảng tin cậy 95% không chứa 0. Mô hình theo bài báo vượt rõ baseline closed book và nhỉnh hơn '
         'baseline extractive, nhưng chênh lệch với extractive chưa đủ chắc chắn về mặt thống kê [E3], [E9].')
set_runs(find('Câu hỏi về Hybrid chưa có kết luận'),
         'Hybrid không cải thiện ổn định so với Dense. Reranker là thành phần đóng góp chính của mô hình đề xuất, còn '
         'T5 huấn luyện với context truy hồi chỉ có ích khi đi cùng reranker. Lỗi sinh sai dù context có đáp án vẫn '
         'là nhóm lỗi lớn nhất. Replay trên Colab khớp toàn bộ đầu ra suy luận của research_v1 [E3], [E4], [E9].')
tbl20 = caption_table('Đối chiếu yêu cầu đề tài')
for tr in tbl20.findall(TR):
    cells = tr.findall(TC)
    if text(cells[0]).startswith('Faithfulness/citation trên mẫu'):
        set_cell(cells[1], '50 QA; Dense, Hybrid và mô hình đề xuất; hai bộ chấm tự động [E5], [E9]')
        set_cell(cells[2], 'Có tự động; chưa có nhãn người')
    if text(cells[0]).startswith('Cải tiến và phân tích'):
        set_cell(cells[1], 'Reranker, T5 context truy hồi, ablation top-k và token, Hybrid RRF [E3], [E9]')
        set_cell(cells[2], 'Đã đo trên test')
add_row(tbl20, ['Phân tích dữ liệu, kết quả tiền xử lý', 'Thống kê và biểu đồ [E10]', 'Đã trình bày'])
set_runs(find('Thí nghiệm mở rộng nên bắt đầu từ giả thuyết'),
         'Hướng tiếp theo nên nhắm vào nhóm lỗi sinh: thử Fusion-in-Decoder để đọc nhiều đoạn mà không bị cắt [25], '
         'huấn luyện với ngân sách 1024 token, hoặc thêm câu không có đáp án để mô hình học từ chối. Query rewriting '
         'và ablation chunk size chưa thực hiện. Mỗi hướng cần chốt trên dev và có holdout mới, vì tập test hiện tại '
         'đã được dùng cho mô hình đề xuất [E3], [E9].')

# ================================================================ references and appendices
refs = [
    ('[18] Petroni, F. và cộng sự (2021). KILT: a Benchmark for Knowledge Intensive Language Tasks. NAACL, 2523–2544.', 'https://aclanthology.org/2021.naacl-main.200/'),
    ('[19] Rajpurkar, P., Zhang, J., Lopyrev, K. và Liang, P. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP, 2383–2392.', 'https://aclanthology.org/D16-1264/'),
    ('[20] Roberts, A., Raffel, C. và Shazeer, N. (2020). How Much Knowledge Can You Pack Into the Parameters of a Language Model? EMNLP, 5418–5426.', 'https://aclanthology.org/2020.emnlp-main.437/'),
    ('[21] Nogueira, R. và Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.', 'https://arxiv.org/abs/1901.04085'),
    ('[22] Nguyen, T. và cộng sự (2016). MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268.', 'https://arxiv.org/abs/1611.09268'),
    ('[23] Wang, W. và cộng sự (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 33.', 'https://arxiv.org/abs/2002.10957'),
    ('[24] Sentence Transformers. Model card cross-encoder/ms-marco-MiniLM-L6-v2, truy cập 07/11/2026.', 'https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2'),
    ('[25] Izacard, G. và Grave, E. (2021). Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering. EACL, 874–880.', 'https://aclanthology.org/2021.eacl-main.74/'),
    ('[26] Zhang, T. và cộng sự (2024). RAFT: Adapting Language Model to Domain Specific RAG. arXiv:2403.10131.', 'https://arxiv.org/abs/2403.10131'),
    ('[27] Chen, D., Fisch, A., Weston, J. và Bordes, A. (2017). Reading Wikipedia to Answer Open-Domain Questions. ACL, 1870–1879.', 'https://aclanthology.org/P17-1171/'),
    ('[28] Lee, K., Chang, M.-W. và Toutanova, K. (2019). Latent Retrieval for Weakly Supervised Open Domain Question Answering. ACL, 6086–6096.', 'https://aclanthology.org/P19-1612/'),
    ('[29] Guu, K. và cộng sự (2020). REALM: Retrieval-Augmented Language Model Pre-Training. ICML.', 'https://arxiv.org/abs/2002.08909'),
]
after(find('[17] Kudo, T.'), *[ref(t, u) for t, u in refs])

replace_in('Các ký hiệu E dưới đây trỏ tới artifact nội bộ', '[E1]–[E8]', '[E1]–[E10]')
replace_in('Các ký hiệu E dưới đây trỏ tới artifact nội bộ', 'Bản tổng hợp này được đối chiếu và chỉnh ngày 06/11/2026; các kết quả benchmark thuộc lượt research_v1 đã chốt',
           'Bản tổng hợp được đối chiếu ngày 06/11/2026 và cập nhật ngày 07/11/2026 với mô hình đề xuất; các kết quả benchmark thuộc lượt research_v1 đã chốt và lượt test cải tiến theo biên bản')
after(find('results/research_v1_manual_probes.json'),
      heading(3, '[E9] Mô hình đề xuất, ablation và test có biên bản'),
      evid('experiments/research_ablation.py, research_train_retrieved.py; scripts/compare_ablation_runs.py; '
           'results/research_v1_ablation_dev/, research_v1_ablation_dev_rag_retrieved/; '
           'results/research_v1_improvements_test_lock.json; results/research_v1_improvements_test_rag_v1/, '
           'research_v1_improvements_test_rag_retrieved/ (metrics.json, predictions.jsonl.gz, comparison_*.json); '
           'results/training/research_v1/rag_retrieved/; docs/IMPROVEMENTS_RESEARCH_V1.md'),
      heading(3, '[E10] Thống kê dữ liệu và tiền xử lý'),
      evid('scripts/dataset_statistics.py; results/research_v1_dataset_statistics.json; scripts/report_figures.py; '
           'docs/BaoCao/figures/'))
tbl21 = caption_table('Nhận diện dữ liệu và checkpoint đã chốt')
sha = NEW_TRAIN['model_sha256']
add_row(tbl21, ['T5 RAG mới (đề xuất)', f'{sha[:12]}…{sha[-10:]}'])
add_row(tbl21, ['Cross-encoder reranker', f"{LOCK['reranker_sha256'][:12]}…{LOCK['reranker_sha256'][-10:]}"])
tbl23 = caption_table('Các phân biệt cần nắm khi trình bày')
for tr in tbl23.findall(TR):
    cells = tr.findall(TC)
    if text(cells[0]).startswith('Model chính và cải tiến'):
        set_cell(cells[0], 'Mô hình bài báo và mô hình đề xuất')
        set_cell(cells[1], 'Dense RAG T5 theo bài báo; đề xuất = reranker + T5 huấn luyện với context truy hồi; Hybrid là biến thể')
replace_in('Khi trình bày một câu sai, mở đúng context', 'khi hỏi mô hình nhóm chọn, chỉ rõ Dense retrieval + T5 RAG',
           'khi hỏi mô hình bài báo và mô hình nhóm đề xuất, chỉ rõ Dense RAG T5 và Reranker + T5 huấn luyện với context truy hồi')

# ================================================================ consistent naming: "main model" is now the paper model
replace_in('Các câu hỏi trên được trả lời bằng cùng tập test', 'So sánh mô hình chính với baseline',
           'So sánh mô hình theo bài báo và mô hình đề xuất với baseline')
replace_in('Baseline closed book được fine tune', 'với mô hình chính', 'với mô hình theo bài báo')
replace_in('Mô hình chính dùng all-MiniLM', 'Mô hình chính dùng', 'Mô hình theo bài báo dùng')
replace_in('Nhóm lưu output và context của năm cấu hình', 'năm cấu hình trước', 'năm cấu hình research_v1 trước')
replace_in('Dense RAG đạt official EM 57,67% và F1 62,68%', 'cao nhất trong năm cấu hình đã đo.',
           'cao nhất trong năm cấu hình research_v1; mô hình đề xuất ở mục @@Kết quả mô hình nhóm đề xuất và ablation@@ vượt cấu hình này.')
replace_in('Dense RAG đạt official EM 57,67% và F1 62,68%', 'được phân tích tại chương 5', 'được phân tích tại mục @@So sánh tổng hợp các mô hình@@')
replace_in('Khi trình bày một câu sai, mở đúng context', 'bảng năm cấu hình ở chương 3', 'bảng các hệ thống ở chương 3')
for title, first, new in (('Thuật ngữ sử dụng trong báo cáo', 'Baseline', 'Hệ tham chiếu để so sánh với mô hình theo bài báo và mô hình đề xuất'),
                          ('Các hệ thống và vai trò đối chiếu', 'rag_full', 'Mô hình bài báo')):
    for tr in caption_table(title).findall(TR):
        cells = tr.findall(TC)
        if text(cells[0]).strip() == first:
            set_cell(cells[-1], new)

# ================================================================ chapter 1 = introduction, chapter 2 = theory only
def h2(title):
    import unicodedata
    norm = lambda x: unicodedata.normalize('NFC', x)
    hits = [p for p in body.iterchildren(P) if style_of(p) == 'Heading2' and norm(title) in norm(text(p))]
    assert len(hits) == 1, (title, len(hits))
    return hits[0]


def style_of(el):
    s = el.find(qn('w:pPr') + '/' + qn('w:pStyle')) if el.tag == P else None
    return s.get(qn('w:val')) if s is not None else ''


def block(title):
    """A Heading2 section: its heading plus everything up to the next Heading1/Heading2."""
    hits = [p for p in body.iterchildren(P) if style_of(p) == 'Heading2' and title in text(p)]
    assert len(hits) == 1, (title, len(hits))
    items, el = [hits[0]], hits[0].getnext()
    while el is not None and el.tag != qn('w:sectPr') and style_of(el) not in ('Heading1', 'Heading2'):
        items.append(el); el = el.getnext()
    return items


def with_source(tbl):
    items, nxt = [tbl.getprevious(), tbl], tbl.getnext()
    while nxt is not None and nxt.tag == P and not text(nxt).strip() and nxt.find('.//' + qn('w:drawing')) is None:
        items.append(nxt); nxt = nxt.getnext()
    assert text(nxt).startswith('Nguồn'), text(nxt)[:60]
    return items + [nxt]


# Input/output specification belongs to chapter 3.
io_tbl = caption_table('Đặc tả đầu vào và đầu ra của bài toán')
io_items = [find('Phát biểu hình thức:'), io_tbl.getprevious(), io_tbl, io_tbl.getnext()]
after(h2('Đặc tả đầu vào và đầu ra'), *io_items)
after(find('Bài toán gồm hai bài toán con nối tiếp'),
      para('Đầu vào, đầu ra và ví dụ cụ thể của bài toán được đặc tả ở mục @@Đặc tả đầu vào và đầu ra@@.'))

# Chapter 2: keep the general theory; implementation details move to the matching chapter-3 sections.
body.remove(find('Đồ án hiện thực cả ba cách trả lời'))
after(find('Chunking dùng cửa sổ 200 từ'), find('Trong đồ án, chunking dùng cửa sổ 200 từ'))
set_runs(find('Encoder tạo biểu diễn cho đầu vào'),
         'Encoder tạo biểu diễn cho đầu vào. Decoder dùng các token đã sinh và thông tin từ encoder để dự đoán token '
         'tiếp theo; cơ chế che bảo đảm không đọc trước các token tương lai [10]. Attention không tự bảo đảm tính đúng '
         'sự thật của đầu ra, nên đầu ra của mô hình sinh vẫn cần được đối chiếu với nguồn.')
set_runs(find('T5 đặt các tác vụ NLP vào dạng text-to-text'),
         'T5 đặt các tác vụ NLP vào dạng text-to-text: đầu vào và mục tiêu đều là văn bản. Mô hình encoder–decoder '
         'được tiền huấn luyện trên kho văn bản lớn rồi tinh chỉnh (fine-tune) cho tác vụ cụ thể [3]. Với hỏi đáp, '
         'đầu vào là câu hỏi, có thể kèm đoạn văn bằng chứng, và mục tiêu là chuỗi đáp án.')
set_runs(find('Nhóm dùng AdamW, phương pháp tách weight decay'),
         'AdamW tách weight decay khỏi bước cập nhật gradient thích nghi của Adam, giúp điều chuẩn ổn định hơn [16]. '
         'Gradient accumulation cộng dồn gradient từ nhiều micro-batch trước một lần cập nhật, cho phép đạt batch '
         'hiệu dụng lớn khi bộ nhớ GPU hạn chế.')
set_runs(find('Checkpoint được chọn bằng dev loss'),
         'Khi suy luận, beam search giữ nhiều chuỗi ứng viên có xác suất cao nhất ở mỗi bước giải mã thay vì chỉ chọn '
         'token tốt nhất; hệ số phạt độ dài điều chỉnh xu hướng ưu tiên chuỗi ngắn, và ràng buộc không lặp n-gram ngăn '
         'mô hình lặp cụm từ. Checkpoint thường được chọn theo loss trên tập kiểm định (dev) để tránh quá khớp.')
set_runs(find('Sentence embedding ánh xạ văn bản thành vector'),
         'Sentence embedding ánh xạ văn bản thành vector có kích thước cố định. Sentence-BERT minh họa cách xây dựng '
         'biểu diễn câu thuận tiện cho so sánh độ tương đồng [5]. DPR sử dụng biểu diễn đặc cho câu hỏi và passage để '
         'phục vụ open-domain QA [4]. Kiến trúc này gọi là bi-encoder: câu hỏi và passage được mã hóa độc lập, nên '
         'vector của toàn bộ corpus có thể tính trước.')
set_runs(find('Ở đây e(q) và e(p) lần lượt là vector'),
         'Ở đây e(q) và e(p) lần lượt là vector câu hỏi và passage. Với hai vector đã chuẩn hóa, tích vô hướng bằng '
         'cosine similarity [11]. Điểm này biểu thị mức tương đồng biểu diễn, không phải xác suất câu trả lời đúng.')
set_runs(find('Reciprocal Rank Fusion cộng nghịch đảo'),
         'Reciprocal Rank Fusion cộng nghịch đảo vị trí xếp hạng thay vì cộng trực tiếp điểm của các bộ truy hồi khác '
         'thang đo [6]. Hằng số k trong mẫu số, thường đặt bằng 60, làm giảm chênh lệch giữa các thứ hạng đầu; một tài '
         'liệu chỉ xuất hiện trong một danh sách chỉ nhận một đóng góp.')
set_runs(find('DistilBERT là mô hình ngôn ngữ được rút gọn'),
         'DistilBERT là mô hình ngôn ngữ được rút gọn từ BERT bằng knowledge distillation [13]. Khi tinh chỉnh cho hỏi '
         'đáp trích xuất như SQuAD [19], mô hình ước lượng logit cho vị trí bắt đầu và kết thúc của đáp án trong đoạn '
         'văn; đáp án là khoảng token liên tiếp (span) có tổng logit cao nhất.')
p_ext = find('Trong cài đặt của nhóm, câu hỏi đi kèm')
set_runs(p_ext, 'Nhóm dùng checkpoint distilbert-base-cased-distilled-squad đã tinh chỉnh trên SQuAD v1.1 [9]. ' + text(p_ext))
after(find('Baseline extractive truy hồi bằng Dense'), p_ext)
paper_head = h2('Mô hình theo bài báo')
p_lewis = find('Đồ án giữ ý tưởng dùng bằng chứng bên ngoài')
t3 = caption_table('Đối chiếu bài báo nền tảng và cài đặt của nhóm')
after(paper_head, p_lewis, *with_source(t3))
set_runs(h2('RAG gốc và cách vận dụng'), 'Mô hình RAG của Lewis và cộng sự')
after(find('Các tập câu hỏi không trùng nhau theo ID'), find('So với các hệ trên, đồ án dùng mô hình nhỏ'))
set_runs(find('So với các hệ trên, đồ án dùng mô hình nhỏ'),
         'Đồ án dùng mô hình nhỏ (T5-base, MiniLM) và corpus đóng để chạy được trên GPU 6 GB, nên số liệu không so '
         'trực tiếp với các bảng xếp hạng đã công bố trên TriviaQA đầy đủ [2].')
after(find('Mô hình theo bài báo dùng all-MiniLM'), find('Model card của all-MiniLM-L6-v2'), find('Đồ án sử dụng IndexFlatIP'))
after(find('Hybrid RAG giữ nguyên checkpoint T5 RAG'), find('Nhánh sparse của nhóm sử dụng BM25Okapi'),
      find('Pool mỗi phương pháp có tối đa 30'))
set_runs(find('Gọi Dᵢ là tập ID tài liệu nguồn'),
         'Gọi Dᵢ là tập tài liệu liên quan (gold) của câu hỏi i và Rᵢ,ₖ là tập tài liệu nguồn của k passage truy hồi '
         'đầu. Doc hit@k cho biết có ít nhất một tài liệu liên quan trong top k hay không; doc recall@k là tỷ lệ tài '
         'liệu liên quan tìm lại được, lấy trung bình theo câu hỏi.')
set_runs(find('Answer recall@k trong đồ án là'),
         'Answer recall@k kiểm tra chuỗi đáp án, sau chuẩn hóa, có xuất hiện trong top k passage hay không; đây là chỉ '
         'báo theo từ vựng, không xác nhận passage thực sự hỗ trợ đáp án. MRR@k lấy nghịch đảo thứ hạng của passage '
         'liên quan đầu tiên, bằng 0 nếu không có trong top k.')
set_runs(find('EM bằng 1 khi dự đoán chuẩn hóa khớp'),
         'EM bằng 1 khi dự đoán sau chuẩn hóa khớp một đáp án tham chiếu. F1 đo mức trùng token giữa dự đoán và tham '
         'chiếu, lấy giá trị tốt nhất trên các tham chiếu rồi trung bình theo câu hỏi. Evaluator chính thức của '
         'TriviaQA chuẩn hóa bằng cách đưa về chữ thường, đổi dấu câu và dấu gạch dưới thành khoảng trắng, bỏ mạo từ '
         'a, an, the và gộp khoảng trắng; mỗi câu hỏi có một đáp án chính và danh sách bí danh (alias) được chấp nhận '
         '[7]. Trong các công thức, Refsᵢ là tập tham chiếu của câu hỏi i và norm là phép chuẩn hóa trên.')
set_runs(find('P và R trong công thức F1 là precision'),
         'P và R trong công thức F1 là precision và recall theo token, có tính số lần xuất hiện lặp. F1 được quy ước '
         'bằng 0 nếu một trong hai chuỗi rỗng hoặc không có token chung. Ví dụ, dự đoán “Saddam” so với tham chiếu '
         '“Saddam Hussein” có EM bằng 0 và F1 bằng 2/3; nếu “Saddam” nằm trong danh sách alias thì EM và F1 đều bằng 1 [7].')
set_runs(find('Đánh giá câu trả lời có nguồn cần tách'),
         'Đánh giá câu trả lời có nguồn cần tách mức đúng của nội dung khỏi mức nguồn thực sự hỗ trợ nội dung đó. Công '
         'trình ALCE khảo sát đánh giá sinh văn bản có trích dẫn theo nhiều khía cạnh, trong đó có chất lượng trích dẫn '
         '[14]. Faithfulness hỏi đáp án có được context hỗ trợ hay không; citation correctness hỏi từng nguồn được gắn '
         'kèm có hỗ trợ đáp án hay không. Một từ xuất hiện trong context chưa đủ chứng minh quan hệ hỏi đáp đúng.')
p_rubric = find('Rubric nội bộ gán supported')
set_runs(find('Ablation là thay đổi có chủ đích'),
         'Ablation là thay đổi có chủ đích một thành phần trong khi giữ nguyên các thành phần còn lại, để khảo sát vai '
         'trò của thành phần đó. Kết quả ablation chỉ có ý nghĩa khi điều kiện so sánh khác nhau đúng ở thành phần bị '
         'thay đổi.')
set_runs(find('Các phép so sánh trên cùng QA cần giữ quan hệ'),
         'Khi hai hệ được đánh giá trên cùng tập câu hỏi, phép so sánh cần giữ quan hệ theo cặp khi ước lượng bất định. '
         'Dror và cộng sự thảo luận lựa chọn kiểm định thống kê trong NLP [15]. Paired bootstrap lấy lại N câu hỏi có '
         'hoàn lại nhiều lần, mỗi lần tính chênh lệch trung bình của hai hệ trên cùng các câu; phân vị 2,5% và 97,5% '
         'của các chênh lệch tạo thành khoảng tin cậy 95%. Khoảng này chỉ mô tả biến thiên do lấy mẫu câu hỏi, không đo '
         'biến thiên giữa nhiều lần huấn luyện.')

# Chapter 3 evaluation: the implementation-specific parts removed from chapter 2.
after(find('Nguồn: Bộ đánh giá [E6], [E9].'),
      para('EM/F1 được chấm theo hai chính sách: official dùng đáp án chính cùng toàn bộ alias đã chuẩn hóa của '
           'TriviaQA, còn canonical chỉ dùng đáp án chính; answer recall@k cũng tính theo hai chính sách. Tài liệu liên '
           'quan (gold) của mỗi câu là các trang Wikipedia đi kèm câu hỏi trong TriviaQA, không phải nhãn liên quan do '
           'người gán; một chunk trùng nội dung có thể gắn với nhiều tài liệu nguồn và được tính đủ các liên kết đó [7], [E6].'),
      para('Mọi so sánh giữa hai hệ dùng paired bootstrap 2.000 lần theo câu hỏi với seed 42 và báo khoảng tin cậy 95% '
           'theo phân vị; chưa hiệu chỉnh cho so sánh nhiều lần và không đo biến thiên giữa các lần huấn luyện [15], [E3]. '
           'Chi phí suy luận được đo bằng thời gian thực mỗi câu trên GPU RTX 3050, batch 1, với 100 câu test sau một câu '
           'khởi động; thời gian được đo riêng cho từng thành phần rồi cộng theo cấu trúc của từng hệ [E9].'))
before(find('Mẫu nguồn gồm 50 QA test chọn bằng seed 42'), p_rubric)
after(find('Hồ sơ lưu model, ngày, quy trình và hash phiếu'),
      para('Để đánh giá thêm mô hình đề xuất, cùng 50 câu được chấm lại cho Dense RAG và mô hình đề xuất bằng một bộ '
           'chấm tự động thứ hai (Claude Opus 5.5) với cùng rubric. Hai đáp án của mỗi câu được xáo thứ tự và ẩn tên '
           'hệ; bộ chấm chỉ đọc câu hỏi, đáp án và context, không xem đáp án chuẩn. Vì Dense RAG được cả hai bộ chấm '
           'đánh giá, mức đồng thuận giữa hai bộ chấm được báo cáo cùng kết quả ở Chương 4 [E9].'))

# ================================================================ new results: faithfulness of the proposed model, cost
gd, gp = CLAUDE['agent_self_review/rag_full'], CLAUDE['agent_self_review/proposed']
agree, paired = CLAUDE_AN['grader_agreement_dense'], CLAUDE_AN['paired_supported_proposed_minus_dense']


def fr(n, d):
    return f'{n}/{d} = {pct(n / d)}%'


def faith_rows(g):
    f, c = g['faithfulness'], g['citations']
    decided = f['supported'] + f['unsupported']; cd = c['supports_answer'] + c['does_not_support']
    return [f"{f['supported']} / {f['unsupported']} / {f['unclear']}", fr(f['supported'], g['completed']),
            fr(f['supported'], decided), f"{c['supports_answer']} / {c['does_not_support']} / {c['unclear']}",
            fr(c['supports_answer'], cd)]


labels_f = ['Đầu ra S / N / U', 'Supported toàn mẫu', 'Supported đã quyết định', 'Nguồn hỗ trợ / không / chưa rõ',
            'Citation hỗ trợ đã quyết định']
after(find('Các số này là kết quả chấm bằng mô hình theo rubric nội bộ'),
      para('Bảng dưới là kết quả của bộ chấm tự động thứ hai trên cùng 50 câu, chấm Dense RAG theo bài báo và mô hình '
           'nhóm đề xuất với cùng rubric [E9].'),
      caption('table', 'Faithfulness và citation của mô hình bài báo và mô hình đề xuất'),
      table(['Chỉ số', 'Dense RAG (bài báo)', 'Mô hình đề xuất'],
            [[lab, a, b] for lab, a, b in zip(labels_f, faith_rows(gd), faith_rows(gp))], [3355, 3000, 3000], center_cols=(1, 2)),
      source('Nguồn: [E9]; S = supported, N = unsupported, U = unclear; 50 QA × 2 hệ, bộ chấm Claude Opus 5.5, chưa có nhãn người.'),
      para(f"Theo từng câu, mô hình đề xuất được gán supported ở {paired['wins']} câu mà Dense RAG không được, ngược lại "
           f"chỉ {paired['losses']} câu; chênh lệch tỷ lệ supported là {signed(100 * paired['delta'])} điểm, CI 95% "
           f"[{signed(100 * paired['ci95'][0])}; {signed(100 * paired['ci95'][1])}]. Tỷ lệ nguồn hỗ trợ đáp án trên phần "
           f"đã quyết định cũng tăng từ {pct(gd['citation_precision_assessed'])}% lên {pct(gp['citation_precision_assessed'])}%, "
           'phù hợp với việc reranker đưa đoạn chứa bằng chứng lên đầu.'),
      para(f"Trên 50 đáp án Dense RAG mà cả hai bộ chấm cùng đánh giá, nhãn faithfulness trùng nhau "
           f"{pct(agree['faithfulness_agreement'])}% (Cohen’s kappa {vn(agree['cohen_kappa'])}) và nhãn citation trùng "
           f"{pct(agree['citation_agreement'])}% trên {agree['citation_pairs']} nguồn; phần lớn bất đồng là các đáp án bộ "
           'chấm đầu gán unclear nhưng bộ chấm thứ hai gán supported. Bộ chấm thứ hai cho Dense RAG tỷ lệ supported cao '
           'hơn bộ chấm đầu một chút, nên chỉ so sánh các tỷ lệ của cùng một bộ chấm. Đây vẫn là đánh giá tự động; nhãn '
           'người chưa có.'))

comp, sysm = LAT['components'], LAT['systems_mean_ms']
paper_ms = sysm['paper_dense_rag_t5']
comp_rows = [[label, vn(comp[k]['mean_ms'], 1), vn(comp[k]['median_ms'], 1), vn(comp[k]['p90_ms'], 1)] for k, label in (
    ('dense_retrieval', 'Mã hóa câu hỏi và tìm FAISS (30 ứng viên)'), ('bm25_and_rrf', 'BM25 và RRF (cho Hybrid)'),
    ('rerank_30', 'Cross-encoder chấm 30 passage'), ('distilbert_top3', 'DistilBERT đọc 3 passage'),
    ('t5_closed_book', 'T5 closed book sinh đáp án'), ('t5_rag_v1_top2', 'T5 bài báo sinh với 2 passage'),
    ('t5_rag_new_top2', 'T5 mới sinh với 2 passage'))]
sys_rows = [[label, vn(sysm[k], 1), '—' if k == 'paper_dense_rag_t5' else f"{vn(sysm[k] / paper_ms, 2)}×"] for k, label in (
    ('baseline_1_closed_book', 'Baseline 1: T5 closed book'), ('baseline_2_dense_distilbert', 'Baseline 2: Dense + DistilBERT'),
    ('paper_dense_rag_t5', 'Mô hình bài báo: Dense RAG T5'), ('hybrid_rrf_t5', 'Hybrid RRF + T5'),
    ('proposed_rerank_t5_new', 'Mô hình đề xuất: Reranker + T5 mới'))]
after(block('Phân tích kết quả cải tiến')[-1],
      heading(2, '4.99 Chi phí suy luận'),
      para('Bảng dưới đo thời gian thực mỗi câu của từng thành phần trên 100 câu test, GPU RTX 3050, batch 1 [E9].'),
      caption('table', 'Thời gian suy luận của từng thành phần'),
      table(['Thành phần', 'Trung bình (ms)', 'Trung vị (ms)', 'p90 (ms)'], comp_rows, [4355, 1700, 1650, 1650], center_cols=(1, 2, 3)),
      source('Nguồn: [E9]; n = 100 câu test, bỏ một câu khởi động.'),
      caption('table', 'Thời gian suy luận mỗi câu của từng hệ'),
      table(['Hệ', 'Thời gian trung bình (ms)', 'So với mô hình bài báo'], sys_rows, [4355, 2500, 2500], center_cols=(1, 2)),
      source('Nguồn: [E9]; tổng thời gian các thành phần mà mỗi hệ sử dụng.'),
      para(f"Truy hồi Dense rất nhanh (khoảng {vn(comp['dense_retrieval']['mean_ms'], 0)} ms) vì FAISS tìm trên vector "
           f"đã tính trước; phần lớn thời gian là bước T5 sinh đáp án. Reranker thêm khoảng "
           f"{vn(comp['rerank_30']['mean_ms'], 0)} ms mỗi câu, nên mô hình đề xuất chậm hơn mô hình bài báo khoảng "
           f"{vn(sysm['proposed_rerank_t5_new'] / paper_ms, 2)} lần nhưng vẫn dưới 0,3 giây mỗi câu. Hybrid chậm nhất vì "
           'BM25 được tính bằng thư viện Python thuần trên toàn bộ 90.667 chunk ở mỗi câu hỏi; đây là giới hạn của cách '
           'cài đặt, không phải bản chất của BM25. Hai baseline nhanh nhất nhưng có độ chính xác thấp hơn.'))

# ================================================================ conclusion: answer each research question
rq_rows = [
    ['RQ1 Context có giúp trả lời tốt hơn', 'Có. Mô hình theo bài báo vượt rõ closed book; so với extractive chỉ nhỉnh hơn và chưa chắc chắn về thống kê.', 'Mục @@Hiệu quả của RAG so với hai baseline@@'],
    ['RQ2 Hybrid có cải thiện Dense', 'Chưa có bằng chứng. Recall tăng nhẹ nhưng EM không tăng ổn định.', 'Mục @@Hybrid cải thiện retrieval@@'],
    ['RQ3 Mô hình phụ thuộc context đến đâu', 'Rất mạnh. Bỏ context làm EM của cùng checkpoint giảm về mức closed book.', 'Mục @@Ablation bỏ context@@'],
    ['RQ4 Lỗi nằm ở bước nào và nguồn hỗ trợ ra sao', 'Lỗi chia cho truy hồi, chọn hoặc cắt context và sinh; nhóm sinh sai dù context có đáp án lớn nhất. Chưa đến một nửa nguồn được gắn thực sự hỗ trợ đáp án.', 'Mục @@Phân tích lỗi@@, @@Kết quả đánh giá mức hỗ trợ@@'],
    ['RQ5 Reranker và T5 huấn luyện với context truy hồi có cải thiện', 'Có khi kết hợp: EM và tỷ lệ đáp án được context hỗ trợ đều tăng có ý nghĩa. Reranker đóng góp chính; T5 mới đứng riêng không cải thiện. Đổi lại thời gian suy luận tăng.', 'Mục @@Kết quả mô hình nhóm đề xuất@@, @@Kết quả cải tiến và phân tích@@, @@Chi phí suy luận@@'],
]
before(caption_table('Đối chiếu yêu cầu đề tài').getprevious(),
       para('Bảng dưới trả lời lần lượt các câu hỏi nghiên cứu đặt ra ở Chương 1 và chỉ ra mục chứa bằng chứng.'),
       caption('table', 'Trả lời các câu hỏi nghiên cứu'),
       table(['Câu hỏi', 'Trả lời', 'Bằng chứng'], rq_rows, [2700, 4655, 2000]),
       source('Nguồn: Tổng hợp từ kết quả Chương 4.'))
replace_in('Phần faithfulness và citation có rubric', 'Đánh giá thủ công của tác giả là hạng mục chưa hoàn thành.',
           'Theo cả hai bộ chấm tự động, mô hình đề xuất có nhiều đáp án được context hỗ trợ hơn mô hình theo bài báo. '
           'Đánh giá thủ công của tác giả là hạng mục chưa hoàn thành.')

# ================================================================ only chapter 4 holds results; no appendices
def style_of(el):
    s = el.find(qn('w:pPr') + '/' + qn('w:pStyle')) if el.tag == P else None
    return s.get(qn('w:val')) if s is not None else ''


def set_style(p, value):
    p.find(qn('w:pPr') + '/' + qn('w:pStyle')).set(qn('w:val'), value)


def block(title):
    """A Heading2 section: its heading plus everything up to the next Heading1/Heading2."""
    hits = [p for p in body.iterchildren(P) if style_of(p) == 'Heading2' and title in text(p)]
    assert len(hits) == 1, (title, len(hits))
    items, el = [hits[0]], hits[0].getnext()
    while el is not None and el.tag != qn('w:sectPr') and style_of(el) not in ('Heading1', 'Heading2'):
        items.append(el); el = el.getnext()
    return items


def titled(p, title):
    return set_runs(p, title)


# Chapter 4 order follows the lecturer's list: preprocessing, training, baselines, proposed model,
# comparison, analysis, improvement, evidence checks, limitations. (title, new title or None, demote to H3)
order = [('Kết quả tiền xử lý', None, False), ('Môi trường và kết quả huấn luyện', None, False),
         ('Kết quả của hai baseline và mô hình theo bài báo', 'Kết quả mô hình baseline và mô hình theo bài báo', False),
         ('Kết quả truy hồi', None, True),
         ('Kết quả mô hình nhóm đề xuất và ablation', None, False),
         ('So sánh tổng hợp các mô hình', None, False), ('Hiệu quả của RAG so với hai baseline', None, True),
         ('Hybrid cải thiện retrieval', None, True), ('Ablation bỏ context', None, True),
         ('Phân rã lỗi truy hồi và sinh câu trả lời', 'Phân tích lỗi và các trường hợp tiêu biểu', False),
         ('Phân tích các trường hợp tiêu biểu', None, True),
         ('Phân tích kết quả cải tiến', 'Kết quả cải tiến và phân tích', False), ('Chi phí suy luận', None, False),
         ('Kết quả đánh giá mức hỗ trợ và nguồn', None, False), ('Vì sao EM đúng chưa bảo đảm', None, True),
         ('Kiểm chứng suy luận trên Colab', None, False), ('Hệ thống demo và kết quả vận hành', None, False)]
limits = block('Độ tin cậy và giới hạn')
blocks = [(block(t), new, demote) for t, new, demote in order]
ch4 = find('Chương 4 Kết quả thực nghiệm')
old_ch5 = find('Chương 5 So sánh và phân tích kết quả')
anchor = ch4
for items, new, demote in blocks:
    if new:
        titled(items[0], re.match(r'^[\d.]*\s*', text(items[0])).group(0) + new)
    if demote:
        set_style(items[0], 'Heading3')
    for el in items:
        anchor.addnext(el); anchor = el
# Limitations are not results: they become the "Hạn chế" section of the conclusion chapter.
titled(limits[0], re.match(r'^[\d.]*\s*', text(limits[0])).group(0) + 'Hạn chế')
limits.append(para('Đánh giá faithfulness của mô hình đề xuất dùng bộ chấm tự động. Bộ chấm không xem đáp án chuẩn '
                   'nhưng vẫn có kiến thức nền về câu hỏi, và chưa có nhãn của người chấm độc lập [E5], [E9].'))
after(block('Kết luận theo mục tiêu nghiên cứu')[-1], *limits)
assert old_ch5.getnext() is None or style_of(old_ch5.getnext()) == 'Heading1', 'chapter 5 still has content'
body.remove(old_ch5)

ch2_order = ['Bài toán hỏi đáp và vai trò', 'Tiền xử lý và phân biệt từ', 'Transformer và cơ chế', 'T5 và huấn luyện có giám sát',
             'Sentence embedding và dense retrieval', 'FAISS và chỉ mục', 'BM25 và kết hợp', 'Cross-encoder reranking',
             'DistilBERT cho trả lời', 'Mô hình RAG của Lewis', 'Huấn luyện bộ sinh với context truy hồi',
             'Chỉ số đánh giá truy hồi', 'Faithfulness và độ đúng', 'Ablation và bất định', 'Công trình liên quan']
ch2_blocks = [block(t) for t in ch2_order]
anchor = find('Chương 2 Cơ sở lý thuyết và công trình liên quan')
for items in ch2_blocks:
    for el in items:
        anchor.addnext(el); anchor = el

# Preprocessing counts belong to the results chapter: move the QA-filter figure there.
flow_cap = find('Hình 1 Luồng lọc QA')
flow = [flow_cap.getprevious(), flow_cap, flow_cap.getnext()]
after(find('Nguồn: Manifest dữ liệu [E1] và thống kê [E10].'),
      para('Hình dưới tóm tắt luồng lọc QA và ba giới hạn độ dài của pipeline với số lượng thực tế sau tiền xử lý.'), *flow)
replace_in('Chunking dùng cửa sổ 200 từ', 'Lượt dữ liệu đã chốt tạo 90.667 chunk, nằm trong giới hạn [E1], [E6].',
           'Số chunk thu được trình bày ở mục @@Kết quả tiền xử lý@@ [E1], [E6].')
set_runs(find('Đối với train, nhóm tìm positive chunk'),
         'Đối với train, nhóm tìm positive chunk có chuỗi canonical trong các tài liệu nguồn của QA; câu không đạt '
         'điều kiện được ghi lý do và loại. Sau đó kiểm tra context còn nhìn thấy trong 512 token và độ dài target '
         'không quá 32 token; câu không đạt cũng bị loại, phần còn lại dùng chung cho mọi T5 [E1], [E2]. Việc dò chuỗi '
         'chỉ tạo giám sát yếu, chưa chứng minh passage hỗ trợ đầy đủ quan hệ ngữ nghĩa. Số câu qua từng bước lọc '
         'trình bày ở mục @@Kết quả tiền xử lý@@.')
replace_in('Bộ chấm đọc câu hỏi, dự đoán', 'rubric mục 2.11', 'rubric mục @@Faithfulness và độ đúng@@')
tbl7 = caption_table('Thống kê dữ liệu và phạm vi sử dụng')
for tr in tbl7.findall(TR):
    if text(tr.findall(TC)[0]).strip() in ('Positive ban đầu', 'Bị từ chối evidence'):
        tbl7.remove(tr)
replace_in('T5-base được chọn vì kiến trúc text-to-text',
           'Cấu hình BF16, micro-batch 2 và tích lũy gradient đã chạy được trên GPU 6 GB, với đỉnh bộ nhớ cấp phát khoảng 4,20 GiB cho lượt RAG [E2].',
           'Cấu hình BF16, micro-batch 2 và tích lũy gradient được chọn để huấn luyện vừa GPU 6 GB [E2].')
for tr in caption_table('Cấu hình huấn luyện và suy luận đã chốt').findall(TR):
    cells = tr.findall(TC)
    if text(cells[0]).strip() == 'Train và chọn checkpoint':
        set_cell(cells[1], '3 epoch (351 bước cập nhật); chọn checkpoint có dev loss thấp nhất')

# Appendix A content: hashes go to the training section, verification note to the Colab section,
# the evidence list to the end of the references. Appendix B (presentation tips) is dropped.
hash_cap = [p for p in body.iterchildren(P) if 'Nhận diện dữ liệu và checkpoint đã chốt' in text(p) and not is_index(p)][0]
hash_items = with_source(hash_cap.getnext())
after(find('Nguồn: Cấu hình và manifest [E2], [E6].'),
      para('Bảng dưới ghi mã băm rút gọn của dữ liệu và các checkpoint dùng trong thực nghiệm, để nhận diện đúng '
           'artifact khi đối chiếu.'), *hash_items)
after(block('Kiểm chứng suy luận trên Colab')[-1], find('Khi rà soát báo cáo, toàn bộ EM/F1'))
evidence = [para([('Hồ sơ thực nghiệm của nhóm. ', {'b': True}),
                  'Các ký hiệu [E1]–[E10] trỏ tới hồ sơ thực nghiệm lưu trong kho mã nguồn của nhóm. Chúng dùng để '
                  'kiểm chứng số liệu và cách cài đặt, không thay cho bài báo khi giải thích một phương pháp đã công bố.'])]
for label, content in (
        ('[E1] Dữ liệu và chia tập', 'cấu hình và mã băm của bộ dữ liệu, các tập train, dev, test và danh sách câu train bị loại kèm lý do.'),
        ('[E2] Huấn luyện', 'cấu hình, nhật ký và trạng thái huấn luyện của từng mô hình T5.'),
        ('[E3] Kết quả dev và test ban đầu', 'dự đoán từng câu, chỉ số và biên bản khóa tập test của năm cấu hình ban đầu.'),
        ('[E4] Kiểm chứng trên Colab', 'kết quả chạy lại suy luận trên Google Colab và bảng đối chiếu với máy cục bộ.'),
        ('[E5] Đánh giá nguồn', 'rubric, phiếu chấm ẩn tên hệ, nhãn của bộ chấm tự động thứ nhất và phiếu chấm của tác giả.'),
        ('[E6] Mã nguồn phương pháp', 'chương trình chia đoạn, lập chỉ mục, truy hồi, huấn luyện, đánh giá và giao diện.'),
        ('[E7] Giao diện', 'mã giao diện web và ảnh chụp màn hình.'),
        ('[E8] Chẩn đoán', 'các câu thử sau khi chạy benchmark và ghi chú rà soát nhãn nghi vấn.'),
        ('[E9] Mô hình đề xuất', 'chương trình ablation và huấn luyện T5 với context truy hồi, biên bản chốt cấu hình test, kết quả dev và test, so sánh theo cặp, phiếu chấm faithfulness của bộ chấm thứ hai và kết quả đo thời gian suy luận.'),
        ('[E10] Thống kê dữ liệu', 'chương trình thống kê dữ liệu, kết quả thống kê và mã vẽ biểu đồ.')):
    evidence.append(evid([(label + ': ', {'b': True}), content]))
after(find('[29] Guu, K.'), *evidence)
appendix = find('Phụ lục A Hồ sơ bằng chứng thực nghiệm')
el = appendix
while el is not None and el.tag != qn('w:sectPr'):
    nxt = el.getnext()
    assert el.find('.//' + qn('w:sectPr')) is None
    body.remove(el); el = nxt
replace_in('Các ký hiệu [1]–[29]', 'được liệt kê ở Phụ lục A', 'được liệt kê ở cuối phần Tài liệu tham khảo')

# ================================================================ no internal names: the reader only sees the report
PLAIN = [
    ('Thực nghiệm trên TriviaQA phiên bản research_v1', 'Thực nghiệm trên tập con TriviaQA'),
    ('TriviaQA phiên bản research_v1', 'tập con TriviaQA'),
    ('Nguồn: Cài đặt và artifact', 'Nguồn: Cài đặt và định dạng dữ liệu'),
    ('schema [E1], [E3], [E6].', '[E1], [E3], [E6].'),
    ('Phiên bản research_v1 có', 'Tập dữ liệu thực nghiệm có'),
    ('2.500 đáp án research_v1 với local', '2.500 đáp án với máy cục bộ'),
    ('Kết quả chính thuộc research_v1; dữ liệu demo lịch sử', 'Kết quả chính thuộc lượt thực nghiệm đã chốt; dữ liệu demo lịch sử'),
    ('Đồ án research_v1', 'Đồ án'),
    ('Thống kê từ dữ liệu research_v1', 'Thống kê từ bộ dữ liệu thực nghiệm'),
    ('từ cài đặt research_v1', 'từ cài đặt của nhóm'),
    ('năm cấu hình research_v1 trước khi', 'năm cấu hình ban đầu trước khi'),
    ('từ metric test research_v1,', 'từ kết quả test đã chốt,'),
    ('trong năm cấu hình research_v1;', 'trong năm cấu hình ban đầu;'),
    ('với kết quả research_v1 ở mục', 'với kết quả đã chốt ở mục'),
    ('Hybrid research_v1 lần lượt sinh', 'Hybrid lần lượt sinh'),
    ('để thay kết quả research_v1.', 'để thay kết quả benchmark.'),
    ('đầu ra suy luận của research_v1', 'đầu ra suy luận của năm cấu hình ban đầu'),
    ('Cài đặt và artifact schema', 'Cài đặt và định dạng dữ liệu'),
    ('để nhận diện đúng artifact khi đối chiếu', 'để nhận diện đúng dữ liệu và mô hình khi đối chiếu'),
    ('tính nhất quán giữa artifact và bảng trình bày', 'tính nhất quán giữa dữ liệu lưu và bảng trình bày'),
    ('báo lỗi khi artifact không phù hợp', 'báo lỗi khi thiếu dữ liệu hoặc mô hình'),
    ('Corpus, chunks, QA splits, manifest', 'Corpus, chunks, các tập QA và bản ghi cấu hình'),
    ('Cài đặt và manifest huấn luyện', 'Cài đặt và nhật ký huấn luyện'),
    ('Cấu hình và manifest', 'Cấu hình và nhật ký huấn luyện'),
    ('Dataset manifest', 'Bộ dữ liệu'),
    ('Artifact', 'Thành phần'),
    ('từ manifest và bộ lọc train', 'từ bản ghi dữ liệu và bộ lọc train'),
    ('được ghi trong manifests', 'được ghi lại khi chạy'),
    ('Đúng manifest/model hashes; preflight đạt', 'Đúng mã băm dữ liệu và mô hình; kiểm tra trước khi chạy đạt'),
    ('Một câu đổi thứ tự ở hạng thấp; REVIEW_REQUIRED', 'Một câu đổi thứ tự ở hạng thấp; cần xem xét'),
    ('Phiếu human_author', 'Phiếu chấm của tác giả'),
    ('model không phải pilot', 'model không phải bản chạy thử'),
    ('Lượt pilot FP16', 'Lượt chạy thử FP16'),
    ('Nhật ký pilot được tách', 'Nhật ký chạy thử được tách'),
    ('Mô hình ngôn ngữ gpt-6.1-sol chấm', 'Một mô hình ngôn ngữ (bộ chấm tự động thứ nhất) chấm'),
]
for t in body.iter(T):
    for old, new in PLAIN:
        if t.text and old in t.text:
            t.text = t.text.replace(old, new)
names = {'generator_only': 'T5 closed book', 'retrieval_only': 'Dense + DistilBERT', 'rag_full': 'Dense RAG T5',
         'rag_hybrid': 'Hybrid RRF + T5', 'rerank + T5 v1': 'Reranker + T5 bài báo', 'dense + T5 mới': 'Dense + T5 mới',
         'rerank + T5 mới': 'Reranker + T5 mới'}
for tr in caption_table('Các hệ thống và vai trò đối chiếu').findall(TR):
    cell = tr.findall(TC)[0]
    if text(cell).strip() in names:
        set_cell(cell, names[text(cell).strip()])
words = ('research_v1', 'rag_full', 'rag_hybrid', 'generator_only', 'retrieval_only', 'REVIEW_REQUIRED',
         'human_author', 'gpt-6', 'manifest', 'artifact', 'Artifact', '.json', '.py', '.csv')
visible = ''.join(t.text or '' for el in body.iterchildren() if not (el.tag == P and is_index(el)) for t in el.iter(T))
leftover = [w for w in words if w in visible]
import sys; [print(w, "|", (t.text or "")[:160], file=sys.stderr) for w in leftover for el in body.iterchildren() if not (el.tag == P and is_index(el)) for t in el.iter(T) if w in (t.text or "")]
assert not leftover, leftover

# ================================================================ renumber chapters and sections in reading order
chapter = section = sub = None
count = 0
for p in body.iterchildren(P):
    style = style_of(p)
    if style == 'Heading1':
        m = re.match(r'Chương \d+\s+(.*)', text(p))
        if m:
            count += 1; chapter, section = count, 0
            if text(p) != f'Chương {chapter} {m.group(1)}':
                set_runs(p, f'Chương {chapter} {m.group(1)}')
        else:
            chapter = None
    elif style == 'Heading2' and chapter is not None:
        section += 1; sub = 0
        title = re.sub(r'^\d+(\.\d+)*\s+', '', text(p))
        if text(p) != f'{chapter}.{section} {title}':
            set_runs(p, f'{chapter}.{section} {title}')
    elif style == 'Heading3' and chapter is not None:
        sub += 1
        title = re.sub(r'^\d+(\.\d+)*\s+', '', text(p))
        set_runs(p, f'{chapter}.{section}.{sub} {title}')
numbered = {text(p) for p in body.iterchildren(P) if style_of(p) in ('Heading2', 'Heading3')}
for t in body.iter(T):
    while t.text and '@@' in t.text:
        m = re.search(r'@@(.+?)@@', t.text)
        hits = [h for h in numbered if re.match(r'^\d+(\.\d+)+\s', h) and m.group(1) in h]
        assert len(hits) == 1, (m.group(1), hits)
        t.text = t.text.replace(m.group(0), hits[0].split()[0], 1)
assert '@@' not in ''.join(t.text or '' for t in body.iter(T))
headings = [('    ' if style_of(p) == 'Heading3' else '') + text(p) for p in body.iterchildren(P)
            if style_of(p) in ('Heading1', 'Heading2', 'Heading3')]
print('\n'.join(headings))

# ================================================================ save
d.core_properties.revision = (d.core_properties.revision or 1) + 1
d.save(DST)
print('saved', DST)
