# Ablation top-k và reranker trên dev (research_v1)

n = 200 câu dev. Mốc so sánh: `dense_top2_512` (đúng cấu hình rag_full đã chốt). Không train lại; tập test vẫn khóa.

## EM/F1 của T5 RAG

| Cấu hình | Official EM | Official F1 | Canonical EM | Canonical F1 | Token vào | % passage T5 thấy | ΔEM official [CI 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dense_top2_512 | 51.00% | 57.08% | 47.50% | 53.57% | 509 | 81% | — |
| rerank_top2_512 | 57.00% | 61.27% | 50.00% | 56.07% | 509 | 80% | +6.0 [+0.5; +12.0] |

## Retrieval: Dense so với Dense + reranker (pool 30)

| Chỉ số | Dense | Rerank |
| --- | ---: | ---: |
| doc_hit_rate@1 | 85.5% | 91.0% |
| doc_hit_rate@2 | 89.0% | 93.5% |
| doc_hit_rate@3 | 92.0% | 94.0% |
| doc_hit_rate@5 | 93.5% | 95.0% |
| doc_hit_rate@10 | 94.5% | 95.0% |
| official_answer_recall@1 | 67.0% | 75.0% |
| official_answer_recall@2 | 77.0% | 83.0% |
| official_answer_recall@3 | 78.5% | 85.5% |
| official_answer_recall@5 | 83.0% | 89.0% |
| official_answer_recall@10 | 89.0% | 91.5% |
| canonical_answer_recall@1 | 59.5% | 66.0% |
| canonical_answer_recall@2 | 68.5% | 76.0% |
| canonical_answer_recall@3 | 71.0% | 78.5% |
| canonical_answer_recall@5 | 76.5% | 82.5% |
| canonical_answer_recall@10 | 84.0% | 85.5% |

## Phân rã lỗi (official)

| Cấu hình | context_selection_or_truncation | correct | generation_wrong_with_answer_string_in_context | retrieval_answer_string_missing |
| --- | ---: | ---: | ---: | ---: |
| dense_top2_512 | 16 | 102 | 48 | 34 |
| rerank_top2_512 | 13 | 114 | 51 | 22 |

Kiểm tra tái lập: `dense_top2_512` cho 200/200 đáp án trùng với run đã chốt `research_train_dev_v2_dev`.

Giới hạn: kết quả dev, một seed, không phải bằng chứng test độc lập. CI là paired bootstrap 2.000 lần theo câu hỏi. Phân rã lỗi là proxy từ vựng.
