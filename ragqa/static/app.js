'use strict';
// One page: the three compared models side by side, the improved Model 3 below.
const $ = id => document.getElementById(id);
const SYSTEMS = ['generator_only', 'retrieval_only', 'rag'];
const SHORT = {generator_only: 'Generator', retrieval_only: 'Retrieval-only', rag: 'RAG', improved: 'RAG cải tiến'};
let ready = false, busy = false, available = false, autoLoadTried = false, polling = null, pollErrors = 0;
let cases = [], last = null, selectedCase = null;

async function request(url, options = {}, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let response;
    try {
        response = await fetch(url, {...options, signal: controller.signal});
    } catch (err) {
        if (err.name === 'AbortError') {
            throw new Error('Yêu cầu quá thời gian chờ. Máy chủ có thể đang bận, vui lòng thử lại.');
        }
        throw new Error('Không kết nối được tới máy chủ. Kiểm tra máy chủ rồi thử lại.');
    } finally {
        clearTimeout(timer);
    }
    let data = null;
    try { data = await response.json(); } catch { data = null; }
    if (!response.ok) {
        const detail = typeof data?.detail === 'string'
            ? data.detail
            : Array.isArray(data?.detail) && data.detail[0]?.msg
                ? data.detail[0].msg
                : `Máy chủ trả lỗi ${response.status}. Kiểm tra log máy chủ rồi thử lại.`;
        const err = new Error(detail);
        err.status = response.status;
        throw err;
    }
    if (data === null) throw new Error('Máy chủ trả dữ liệu không đọc được. Tải lại trang rồi thử lại.');
    return data;
}

function setQuestionError(message) {
    const box = $('question-error');
    if (!box) return;
    if (message) {
        box.textContent = message;
        box.hidden = false;
        $('question').setAttribute('aria-invalid', 'true');
    } else {
        box.textContent = '';
        box.hidden = true;
        $('question').removeAttribute('aria-invalid');
    }
}

function validateQuestion(raw) {
    const query = raw.trim();
    if (!query) return {ok: false, message: 'Vui lòng nhập câu hỏi (không chỉ khoảng trắng).'};
    if (query.length > 2000) return {ok: false, message: 'Câu hỏi tối đa 2.000 ký tự.'};
    if (!/[\p{L}\p{N}]/u.test(query)) return {ok: false, message: 'Câu hỏi phải chứa ít nhất một chữ cái hoặc chữ số.'};
    return {ok: true, query};
}

function show(state) {
    for (const id of ['empty-state', 'loading-state', 'error-state', 'results-content']) $(id).hidden = id !== state;
    $('results-panel').setAttribute('aria-busy', String(state === 'loading-state'));
}

function controls() {
    $('run-button').disabled = !ready || busy;
    $('question').disabled = busy;
    $('sample-filter').disabled = busy;
    document.querySelectorAll('.sample-button').forEach(b => { b.disabled = busy; });
    $('run-label').textContent = busy ? 'Đang chạy…' : 'So sánh ba mô hình';
}

function setModelState(text, dot) {
    $('model-state').textContent = text;
    $('model-dot').className = `status-dot ${dot}`;
}

async function refresh() {
    try {
        const data = await request('/api/info', {}, 10000);
        pollErrors = 0;
        available = data.available;
        ready = data.status === 'ready';
        if (ready) {
            setModelState('Sẵn sàng', 'online');
            $('empty-text').textContent = 'Chọn một câu hỏi mẫu bên trái hoặc nhập câu hỏi rồi bấm “So sánh ba mô hình”.';
        } else if (data.status === 'loading') {
            setModelState('Đang nạp…', 'loading');
            $('empty-text').textContent = 'Đang nạp MiniLM, ba bản T5, DistilBERT và reranker. Lần đầu có thể mất khoảng một phút.';
        } else if (data.status === 'error') {
            setModelState('Lỗi khi nạp', 'offline');
            $('empty-text').textContent = data.error || 'Chưa nạp được mô hình.';
        } else if (!available) {
            setModelState('Thiếu dữ liệu hoặc checkpoint', 'offline');
            $('empty-text').textContent = 'Máy này chưa có đủ dữ liệu và checkpoint của ba mô hình. Xem README phần chuẩn bị artifact.';
        } else {
            setModelState('Chưa nạp', '');
            $('empty-text').textContent = 'Bấm “Nạp mô hình” để khởi động các mô hình.';
        }
        const canRetryLoad = data.status === 'error' || (available && data.status === 'idle' && autoLoadTried);
        $('load-button').hidden = !canRetryLoad;
        $('load-button').textContent = data.status === 'error' ? 'Nạp lại mô hình' : 'Nạp mô hình';
        $('device-tag').textContent = `Thiết bị: ${data.device || (ready ? '—' : 'chưa nạp')}`;
        const c = data.counts || {};
        $('corpus-counts').textContent = c.documents
            ? `${c.documents.toLocaleString('vi-VN')} trang · ${c.chunks.toLocaleString('vi-VN')} đoạn · dev ${c.dev} câu`
            : '—';
        if (c.chunks && $('heading-chunks')) $('heading-chunks').textContent = c.chunks.toLocaleString('vi-VN');
        $('improved-missing').hidden = data.improved_available;
        if (!cases.length && data.cases?.length) { cases = data.cases; buildFilter(); showCases(); }
        else if (!data.cases?.length) $('samples-list').textContent = 'Chưa có danh sách câu hỏi mẫu.';
        if (available && data.status === 'idle' && !autoLoadTried) { autoLoadTried = true; await load(); return; }
        if (data.status === 'loading') { if (!polling) polling = setInterval(refresh, 3000); }
        else if (polling) { clearInterval(polling); polling = null; }
        controls();
    } catch (e) {
        pollErrors += 1;
        ready = false;
        if (polling && pollErrors >= 3) { clearInterval(polling); polling = null; }
        setModelState('Mất kết nối', 'offline');
        $('empty-text').textContent = `Không đọc được trạng thái máy chủ: ${e.message}`;
        $('load-button').hidden = false;
        $('load-button').textContent = 'Thử kết nối lại';
        controls();
    }
}

async function load() {
    $('load-button').disabled = true;
    try {
        await request('/api/load', {method: 'POST'}, 15000);
        await refresh();
    } catch (e) {
        setModelState('Lỗi khi nạp', 'offline');
        $('empty-text').textContent = e.message;
        $('load-button').hidden = false;
        $('load-button').textContent = 'Nạp lại mô hình';
    } finally {
        $('load-button').disabled = false;
        controls();
    }
}

function buildFilter() {
    const filter = $('sample-filter');
    filter.replaceChildren(new Option('Tất cả trường hợp', 'all'));
    for (const label of [...new Set(cases.map(c => c.label))]) {
        const n = cases.filter(c => c.label === label).length;
        filter.add(new Option(n > 1 ? `${label} (${n} câu)` : label, label));
    }
}

function outcomeLine(saved) {
    const line = document.createElement('span');
    line.className = 'sample-outcome';
    line.append('Khi đánh giá: ');
    ['generator_only', 'retrieval_only', 'rag', 'improved'].forEach((key, i) => {
        if (!saved[key]) return;
        if (i) line.append(' · ');
        const mark = document.createElement('span');
        mark.className = saved[key].correct ? 'ok' : 'ko';
        mark.textContent = `${SHORT[key]} ${saved[key].correct ? '✓' : '✗'}`;
        mark.title = `Trả lời: ${saved[key].answer || '(rỗng)'}`;
        line.append(mark);
    });
    return line;
}

function showCases() {
    const box = $('samples-list');
    box.replaceChildren();
    const filter = $('sample-filter').value;
    for (const item of cases.filter(c => filter === 'all' || c.label === filter)) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'sample-button' + (selectedCase === item.id ? ' is-selected' : '');
        const tag = document.createElement('span'); tag.className = 'sample-case'; tag.textContent = item.label;
        const q = document.createElement('span'); q.className = 'sample-question'; q.textContent = item.question;
        b.append(tag, q, outcomeLine(item.saved));
        b.addEventListener('click', () => {
            selectedCase = item.id;
            $('question').value = item.question;
            setQuestionError('');
            showCases();
            stale();
            if (ready && !busy) run(); else $('question').focus();
        });
        box.append(b);
    }
    controls();
}

function stale() {
    $('stale-notice').hidden = !last || $('question').value.trim() === last.query;
}

function setBadge(id, scores) {
    const badge = $(id);
    badge.className = 'model-badge';
    if (!scores) { badge.textContent = 'Chưa có nhãn'; return; }
    const ok = scores.official.em === 1;
    badge.textContent = ok ? 'Đúng' : 'Sai';
    badge.classList.add(ok ? 'is-correct' : 'is-wrong');
}

function fillAnswer(id, result, emptyText) {
    const box = $(id);
    box.classList.toggle('is-empty', !result.answer);
    box.textContent = result.answer || emptyText;
}

function scoreText(scores) {
    if (!scores) return 'Không chấm (câu hỏi ngoài tập dev)';
    const o = scores.official;
    return `Official EM ${o.em} · F1 ${(100 * o.f1).toFixed(1)}%`;
}

function fillContexts(id, passages) {
    const box = $(id);
    box.replaceChildren();
    if (!passages?.length) { box.textContent = 'Không có đoạn văn nào.'; return; }
    passages.forEach((p, i) => {
        const div = document.createElement('div'); div.className = 'ctx';
        const title = document.createElement('b');
        title.textContent = `Đoạn ${i + 1} · ${(p.visible_heading || p.title || '').replace(/^Source \[\d+\] \| /, '').trim() || p.title}`;
        const text = document.createElement('span');
        text.textContent = p.text || '(chỉ còn tiêu đề sau giới hạn 512 token)';
        div.append(title, text);
        box.append(div);
    });
}

function chunkList(id, passages, readCount, scoreName) {
    const list = $(id);
    list.replaceChildren();
    for (const p of passages || []) {
        const item = document.createElement('details');
        item.className = 'chunk-item' + (p.rank <= readCount ? ' is-read' : '');
        const summary = document.createElement('summary');
        const heading = document.createElement('span'); heading.className = 'chunk-heading';
        const title = document.createElement('span'); title.className = 'chunk-title'; title.textContent = `${p.rank}. ${p.title}`;
        const meta = document.createElement('span'); meta.className = 'chunk-meta';
        meta.textContent = p.dense_rank ? `Hạng Dense trước khi xếp lại: ${p.dense_rank}` : (p.rank <= readCount ? 'Được mô hình đọc' : 'Không được đưa vào mô hình');
        heading.append(title, meta);
        const score = document.createElement('span'); score.className = 'chunk-score';
        score.textContent = `${scoreName} ${typeof p.score === 'number' ? p.score.toFixed(4) : '—'}`;
        summary.append(heading, score);
        const body = document.createElement('div'); body.className = 'chunk-body'; body.textContent = p.text;
        item.append(summary, body);
        list.append(item);
    }
    if (!list.children.length) list.textContent = 'Không có dữ liệu.';
}

function render(data, seconds, device) {
    last = data;
    $('result-query').textContent = data.query;
    $('metric-latency').textContent = `Thời gian: ${seconds.toFixed(1)} giây`;
    $('metric-device').textContent = `Thiết bị: ${device || '—'}`;
    const ref = data.reference;
    $('reference-box').hidden = !ref;
    $('no-reference').hidden = !!ref;
    if (ref) {
        $('reference-answer').textContent = ref.answer;
        $('reference-aliases').textContent = (ref.official_answer_aliases || []).join('; ');
        $('reference-note').hidden = !ref.audit_note;
        $('reference-note').textContent = ref.audit_note || '';
    }
    const empty = {generator_only: 'Không có câu trả lời', retrieval_only: 'Không có span nào đạt ngưỡng (trả rỗng)', rag: 'Không có câu trả lời'};
    for (const key of SYSTEMS) {
        const result = data.systems[key];
        fillAnswer(`answer-${key}`, result, empty[key]);
        setBadge(`badge-${key}`, result.scores);
        $(`score-${key}`).textContent = scoreText(result.scores);
        $(`latency-${key}`).textContent = `⏱ ${typeof result.latency_ms === 'number' ? (result.latency_ms / 1000).toFixed(2) + ' giây' : '—'}`;
        if (key !== 'generator_only') fillContexts(`context-${key}`, result.used_passages);
    }
    const rag = data.systems.rag, improved = data.systems.improved;
    fillAnswer('answer-rag-compare', rag, empty.rag);
    setBadge('badge-rag-compare', rag.scores);
    $('score-rag-compare').textContent = scoreText(rag.scores);
    $('improvement-grid').hidden = !improved;
    $('rerank-table-wrap').hidden = !data.retrieval.rerank;
    $('improved-missing').hidden = !!improved;
    if (improved) {
        fillAnswer('answer-improved', improved, empty.rag);
        setBadge('badge-improved', improved.scores);
        $('score-improved').textContent = scoreText(improved.scores);
        $('latency-improved').textContent = `⏱ ${typeof improved.latency_ms === 'number' ? (improved.latency_ms / 1000).toFixed(2) + ' giây' : '—'}`;
        fillContexts('context-improved', improved.used_passages);
    }
    const body = $('rerank-body');
    body.replaceChildren();
    for (const p of data.retrieval.rerank || []) {
        const tr = document.createElement('tr');
        if (p.rank <= 2) tr.className = 'is-read';
        for (const value of [p.rank, p.dense_rank, p.title, typeof p.score === 'number' ? p.score.toFixed(2) : '—']) {
            const td = document.createElement('td'); td.textContent = value; tr.append(td);
        }
        body.append(tr);
    }
    chunkList('list-dense', data.retrieval.dense, 3, 'cosine');
    chunkList('list-rerank', data.retrieval.rerank, 2, 'điểm');
    $('tab-rerank').disabled = !data.retrieval.rerank;
    selectTab('dense');
    $('result-status').textContent = ref ? 'Câu hỏi dev · có chấm điểm' : 'Câu hỏi tự nhập';
    stale();
}

async function run() {
    if (busy || !ready) return;
    const validation = validateQuestion($('question').value);
    if (!validation.ok) {
        setQuestionError(validation.message);
        $('question').focus();
        return;
    }
    setQuestionError('');
    const query = validation.query;
    busy = true; controls(); show('loading-state');
    $('step-retrieval').className = 'step-node active';
    $('step-generation').className = 'step-node active';
    $('pipeline-status').textContent = 'Đang truy hồi và sinh câu trả lời…';
    const start = performance.now();
    try {
        const data = await request(
            '/api/execute',
            {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query})},
            90000,
        );
        render(data, (performance.now() - start) / 1000, $('device-tag').textContent.replace('Thiết bị: ', ''));
        show('results-content');
        $('step-retrieval').className = 'step-node completed';
        $('step-generation').className = 'step-node completed';
        $('pipeline-status').textContent = 'Đã chạy xong cả bốn bước';
        if (innerWidth < 900) $('results-heading').focus();
    } catch (e) {
        $('error-message').textContent = e.message;
        show('error-state');
        $('step-retrieval').className = 'step-node';
        $('step-generation').className = 'step-node';
        $('pipeline-status').textContent = 'Lần chạy chưa hoàn tất';
        $('result-status').textContent = 'Có lỗi';
        if (e.status === 409) refresh();
    } finally {
        busy = false; controls();
    }
}

function selectTab(name) {
    for (const key of ['dense', 'rerank']) {
        const on = key === name;
        $(`tab-${key}`).classList.toggle('active', on);
        $(`tab-${key}`).setAttribute('aria-selected', String(on));
        $(`tab-${key}`).tabIndex = on ? 0 : -1;
        $(`pane-${key}`).hidden = !on;
    }
}

$('question-form').addEventListener('submit', e => { e.preventDefault(); run(); });
$('question').addEventListener('input', () => { selectedCase = null; setQuestionError(''); stale(); });
$('question').addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
});
$('sample-filter').addEventListener('change', showCases);
$('retry-button').addEventListener('click', run);
$('load-button').addEventListener('click', load);
$('tab-dense').addEventListener('click', () => selectTab('dense'));
$('tab-rerank').addEventListener('click', () => selectTab('rerank'));
document.querySelector('.source-tabs').addEventListener('keydown', e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const next = $('tab-dense').classList.contains('active') && !$('tab-rerank').disabled ? 'rerank' : 'dense';
    selectTab(next);
    $(`tab-${next}`).focus();
});
refresh();
