"""Demo API: the three compared models plus the improved Model 3, using the same artifacts and
inference classes as the evaluation.

Mô hình 1 - generator không retrieval (T5 closed book)
Mô hình 2 - retrieval-only / extractive baseline (Dense + DistilBERT)
Mô hình 3 - RAG (Dense + T5)
Mô hình 3 cải tiến - Dense 30 -> cross-encoder reranker -> T5 trained on retrieved context (optional)
"""
import json
import logging
import math
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .paths import DATA_DIR, PROJECT_ROOT, RESULTS_DIR, resolve_project_path

router = APIRouter()
DATA = resolve_project_path(os.environ.get('RAG_RESEARCH_DATA_DIR', str(DATA_DIR / 'research_v1')))
MODELS = PROJECT_ROOT / 'checkpoints/research_v1'
RERANKER_DIR = PROJECT_ROOT / 'checkpoints/rerankers/ms-marco-MiniLM-L6-v2'
RETRIEVED_RAG = MODELS / 'rag_retrieved'
CASES_FILE = Path(__file__).parent / 'demo_cases.json'
REQUIRED_DATA_FILES = (
    'chunk_metadata.jsonl',
    'documents.jsonl',
    'faiss.index',
    'train_qa.jsonl',
    'dev_qa.jsonl',
    'test_qa.jsonl',
    'training_accepted.jsonl',
    'training_rejected.jsonl',
)


def _parse_timeout(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'Invalid RAG_INFERENCE_TIMEOUT_SECONDS: {raw!r}')
    return value


INFERENCE_TIMEOUT_SECONDS: float = _parse_timeout(os.environ.get('RAG_INFERENCE_TIMEOUT_SECONDS', '60'))
_state: dict[str, Any] = {'status': 'idle', 'error': None}
_runtime: Any = None
_state_lock = threading.Lock()
_lock = threading.Lock()


def available() -> bool:
    """The dataset and the two T5 checkpoints of the three compared models are complete."""
    try:
        dataset = json.loads((DATA / 'manifest.json').read_text(encoding='utf8'))
        if dataset['status'] != 'complete':
            return False
        if not all((DATA / name).is_file() for name in REQUIRED_DATA_FILES):
            return False
        for system in ('closed_book', 'rag'):
            model = MODELS / system
            info = json.loads((model / 'manifest.json').read_text(encoding='utf8'))
            if (
                info['status'] != 'complete'
                or info['pilot']
                or not (model / 'model/model.safetensors').is_file()
                or not (model / 'model/config.json').is_file()
            ):
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def improved_available() -> bool:
    """The improved Model 3 needs both the reranker and the T5 trained on retrieved context."""
    try:
        info = json.loads((RETRIEVED_RAG / 'manifest.json').read_text(encoding='utf8'))
        return (
            info['status'] == 'complete'
            and not info['pilot']
            and (RETRIEVED_RAG / 'model/model.safetensors').is_file()
            and (RETRIEVED_RAG / 'model/config.json').is_file()
            and (RERANKER_DIR / 'model.safetensors').is_file()
            and (RERANKER_DIR / 'config.json').is_file()
        )
    except (OSError, ValueError, KeyError):
        return False


@lru_cache(maxsize=1)
def demo_cases() -> list[dict[str, Any]]:
    try:
        return json.loads(CASES_FILE.read_text(encoding='utf8'))['cases']
    except (OSError, ValueError, KeyError):
        logging.warning('Cannot read demo cases from %s', CASES_FILE, exc_info=True)
        return []


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)

    @field_validator('query')
    @classmethod
    def validate_query(cls, value: str) -> str:
        if any(ord(ch) < 32 and ch not in ('\t', '\n', '\r') for ch in value) or '\x7f' in value:
            raise ValueError('Câu hỏi chứa ký tự điều khiển không hợp lệ.')
        if not any(ch.isalnum() for ch in value):
            raise ValueError('Câu hỏi phải chứa ít nhất một chữ cái hoặc chữ số.')
        return value


class DemoRuntime:
    def __init__(self) -> None:
        from experiments.research_pipeline import ResearchRetriever, ResearchGenerator, ResearchExtractor
        from experiments.research_evaluate import model_run
        from experiments.verify_dataset import digest, read_jsonl
        # ResearchRetriever verifies every frozen dataset checksum. BM25 is not needed on this page.
        self.retriever = ResearchRetriever(DATA, with_sparse=False)
        self.info = self.retriever.manifest
        self.data_hash = digest(DATA / 'manifest.json')
        closed, rag = [model_run(MODELS / system, self.data_hash, system) for system in ('closed_book', 'rag')]
        for key in ('train_ids', 'base_model', 'config', 'precision', 'prompt_template', 'source_sha256'):
            if closed[key] != rag[key]:
                raise ValueError(f'Training pair mismatch: {key}')
        self.config = self.info['config']
        self.closed = ResearchGenerator(MODELS / 'closed_book/model', self.config['generation'])
        self.rag = ResearchGenerator(MODELS / 'rag/model', self.config['generation'])
        self.extractor = ResearchExtractor(self.info['models']['extractive'])
        # Labels come from the dev split only and are attached after inference.
        self.references = {r['question'].strip().casefold(): r for r in read_jsonl(DATA / 'dev_qa.jsonl')}
        audit_path = RESULTS_DIR / 'research_v1_label_audit_dev.json'
        self.label_audit = json.loads(audit_path.read_text(encoding='utf8')) if audit_path.exists() else {}
        # The improved Model 3 is optional; the three compared models work without it.
        self.reranker = self.improved = None
        if improved_available():
            try:
                from sentence_transformers import CrossEncoder
                info = model_run(RETRIEVED_RAG, self.data_hash, 'rag')
                if info['base_model'] != rag['base_model'] or info['config'] != rag['config']:
                    raise ValueError('Retrieved-context T5 does not match the research_v1 protocol')
                self.reranker = CrossEncoder(str(RERANKER_DIR), device=self.rag.device, max_length=512)
                self.improved = ResearchGenerator(RETRIEVED_RAG / 'model', self.config['generation'])
            except Exception:
                logging.exception('Improved Model 3 failed to load')
                self.reranker = self.improved = None

    def answer(self, query: str) -> dict[str, Any]:
        from experiments.metrics import score_answer
        from experiments.research_ablation import passage_text, rerank

        normalized_query = query.strip()
        if not normalized_query or len(normalized_query) > 2000:
            raise ValueError('Câu hỏi phải có độ dài từ 1 đến 2000 ký tự.')

        retrieval = self.config['retrieval']
        dense = self.retriever.dense_many([normalized_query], retrieval['pool'])[0]
        systems = {
            'generator_only': self.closed.answer(normalized_query),
            'retrieval_only': self.extractor.answer(normalized_query, dense[:retrieval['top_k']]),
            'rag': self.rag.answer(normalized_query, dense[:retrieval['context_top_n']]),
        }
        reranked = None
        if self.improved is not None:
            scores = self.reranker.predict([(normalized_query, passage_text(p)) for p in dense], show_progress_bar=False)
            reranked = rerank(dense, [float(x) for x in scores])
            systems['improved'] = self.improved.answer(normalized_query, reranked[:retrieval['context_top_n']])
        reference = self.references.get(normalized_query.casefold())
        for output in systems.values():
            output['scores'] = ({p: score_answer(output['answer'], reference, p) for p in ('official', 'canonical')}
                                if reference else None)
        reference_result = None
        if reference:
            reference_result = {'answer': reference['answer'], 'official_answer_aliases': reference['official_answer_aliases']}
            if (self.label_audit.get('question_id') == reference['id']
                    and self.label_audit.get('dataset_manifest_sha256') == self.data_hash):
                reference_result['audit_note'] = ('Nhãn gốc của câu này đang bị nghi vấn; điểm vẫn chấm theo nhãn gốc. '
                                                  f"Nguồn đối chiếu: {self.label_audit['primary_source']}")
        return {'query': normalized_query, 'systems': systems, 'reference': reference_result,
                'retrieval': {'dense': dense[:5], 'rerank': reranked[:5] if reranked else None}}


def load_runtime() -> None:
    global _runtime
    try:
        runtime = DemoRuntime()
    except Exception:
        logging.exception('Model loading failed')
        with _state_lock:
            _runtime = None
            _state.update(
                status='error',
                error='Chưa nạp được mô hình. Kiểm tra dữ liệu, checkpoint và log máy chủ rồi thử lại.',
            )
        return
    with _state_lock:
        _runtime = runtime
        _state.update(status='ready', error=None)


@router.get('/api/info')
def info() -> dict[str, Any]:
    counts: dict[str, Any] = {}
    try:
        counts = json.loads((DATA / 'manifest.json').read_text(encoding='utf8'))['counts']
    except (OSError, ValueError, KeyError):
        pass
    with _state_lock:
        state = dict(_state)
        runtime = _runtime
    return {
        **state,
        'available': available(),
        'improved_available': improved_available(),
        'counts': counts,
        'cases': demo_cases(),
        'device': runtime.rag.device if runtime else None,
        'improved_loaded': bool(runtime and runtime.improved is not None),
    }


@router.post('/api/load', status_code=202)
def load() -> dict[str, Any]:
    with _state_lock:
        if not available():
            raise HTTPException(409, 'Thiếu dữ liệu hoặc checkpoint của ba mô hình. Xem README phần chuẩn bị artifact.')
        if _state['status'] not in ('loading', 'ready'):
            _state.update(status='loading', error=None)
            worker = threading.Thread(target=load_runtime, daemon=True, name='Research-Demo-Loader')
            try:
                worker.start()
            except Exception as exc:
                _state.update(
                    status='error',
                    error='Không thể khởi động tiến trình nạp mô hình. Kiểm tra tài nguyên máy chủ rồi thử lại.',
                )
                raise HTTPException(500, 'Không thể khởi động tiến trình nạp mô hình.') from exc
        return dict(_state)


@router.post('/api/execute')
def execute(req: QuestionRequest) -> dict[str, Any]:
    with _state_lock:
        status = _state['status']
        runtime = _runtime
    if status != 'ready' or runtime is None:
        raise HTTPException(409, 'Mô hình chưa nạp xong. Chờ trạng thái sẵn sàng rồi chạy lại.')
    # One GPU request at a time; fail clearly instead of mixing requests.
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, 'Đang xử lý câu hỏi khác. Chờ kết quả rồi thử lại.')

    result: dict[str, Any] = {}
    errors: list[Exception] = []

    def _run() -> None:
        try:
            result['payload'] = runtime.answer(req.query)
        except Exception as exc:
            errors.append(exc)
        finally:
            _lock.release()

    worker = threading.Thread(target=_run, daemon=True, name='Research-Demo-Execute')
    try:
        worker.start()
    except Exception as exc:
        _lock.release()
        logging.exception('Failed to start inference thread')
        raise HTTPException(500, 'Không khởi động được tiến trình suy luận. Thử lại sau.') from exc

    timeout = INFERENCE_TIMEOUT_SECONDS
    worker.join(timeout=timeout)
    if worker.is_alive():
        logging.error('Inference timed out after %.1fs', timeout)
        raise HTTPException(504, 'Xử lý câu hỏi vượt quá thời gian cho phép. Vui lòng thử lại sau.')
    if errors:
        err = errors[0]
        logging.error('Inference failed', exc_info=(type(err), err, err.__traceback__))
        raise HTTPException(500, 'Không chạy được câu hỏi. Kiểm tra log máy chủ và thử lại.') from err
    if 'payload' not in result:
        raise HTTPException(500, 'Không chạy được câu hỏi. Kiểm tra log máy chủ và thử lại.')
    return result['payload']
