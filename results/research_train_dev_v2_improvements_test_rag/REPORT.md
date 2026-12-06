# Ablation top-k và reranker trên test (research_v1)

n = 300 câu test. Mốc so sánh: `dense_top2_512` (đúng cấu hình rag_full đã chốt). Chạy một lần trên test theo biên bản chốt cấu hình trước khi chạy.

## EM/F1 của T5 RAG

| Cấu hình | Official EM | Official F1 | Canonical EM | Canonical F1 | Token vào | % passage T5 thấy | ΔEM official [CI 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dense_top2_512 | 18.00% | 21.31% | 17.33% | 20.44% | 508 | 80% | — |
| rerank_top2_512 | 24.00% | 26.83% | 22.33% | 25.67% | 509 | 80% | +6.0 [+2.3; +9.7] |

## Retrieval: Dense so với Dense + reranker (pool 30)

| Chỉ số | Dense | Rerank |
| --- | ---: | ---: |
| doc_hit_rate@1 | 18.3% | 18.7% |
| doc_hit_rate@2 | 22.0% | 21.3% |
| doc_hit_rate@3 | 23.3% | 23.7% |
| doc_hit_rate@5 | 24.0% | 25.0% |
| doc_hit_rate@10 | 25.7% | 26.7% |
| official_answer_recall@1 | 23.0% | 33.3% |
| official_answer_recall@2 | 33.7% | 40.3% |
| official_answer_recall@3 | 40.0% | 45.3% |
| official_answer_recall@5 | 46.3% | 49.0% |
| official_answer_recall@10 | 53.7% | 58.0% |
| canonical_answer_recall@1 | 20.7% | 29.7% |
| canonical_answer_recall@2 | 30.7% | 36.0% |
| canonical_answer_recall@3 | 36.7% | 40.7% |
| canonical_answer_recall@5 | 41.7% | 44.3% |
| canonical_answer_recall@10 | 50.7% | 53.3% |

## Phân rã lỗi (official)

| Cấu hình | context_selection_or_truncation | corpus_answer_string_missing | correct | generation_wrong_with_answer_string_in_context | retrieval_answer_string_missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense_top2_512 | 47 | 22 | 54 | 41 | 136 |
| rerank_top2_512 | 28 | 22 | 72 | 51 | 127 |

Kiểm tra tái lập: `dense_top2_512` cho 300/300 đáp án trùng với run đã chốt `research_train_dev_v2_test`.

Giới hạn: một seed; test đã dùng một lần cho các cấu hình chốt trước. CI là paired bootstrap 2.000 lần theo câu hỏi. Phân rã lỗi là proxy từ vựng.
