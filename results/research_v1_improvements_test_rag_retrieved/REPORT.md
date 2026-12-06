# Ablation top-k và reranker trên test (research_v1)

n = 300 câu test. Mốc so sánh: `dense_top2_512` (đúng cấu hình rag_full đã chốt). Chạy một lần trên test theo biên bản chốt cấu hình trước khi chạy.

## EM/F1 của T5 RAG

| Cấu hình | Official EM | Official F1 | Canonical EM | Canonical F1 | Token vào | % passage T5 thấy | ΔEM official [CI 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dense_top2_512 | 57.00% | 61.96% | 53.00% | 59.77% | 509 | 81% | — |
| rerank_top2_512 | 63.33% | 68.07% | 59.00% | 65.82% | 509 | 81% | +6.3 [+1.7; +11.7] |

## Retrieval: Dense so với Dense + reranker (pool 30)

| Chỉ số | Dense | Rerank |
| --- | ---: | ---: |
| doc_hit_rate@1 | 84.7% | 88.7% |
| doc_hit_rate@2 | 91.7% | 92.0% |
| doc_hit_rate@3 | 93.0% | 93.7% |
| doc_hit_rate@5 | 94.0% | 95.0% |
| doc_hit_rate@10 | 96.0% | 97.0% |
| official_answer_recall@1 | 68.0% | 76.3% |
| official_answer_recall@2 | 78.3% | 83.7% |
| official_answer_recall@3 | 83.3% | 86.7% |
| official_answer_recall@5 | 88.3% | 89.3% |
| official_answer_recall@10 | 92.0% | 94.0% |
| canonical_answer_recall@1 | 62.7% | 70.0% |
| canonical_answer_recall@2 | 74.3% | 78.0% |
| canonical_answer_recall@3 | 79.0% | 82.0% |
| canonical_answer_recall@5 | 84.0% | 84.7% |
| canonical_answer_recall@10 | 88.7% | 90.7% |

## Phân rã lỗi (official)

| Cấu hình | context_selection_or_truncation | corpus_answer_string_missing | correct | generation_wrong_with_answer_string_in_context | retrieval_answer_string_missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense_top2_512 | 37 | 1 | 171 | 58 | 33 |
| rerank_top2_512 | 22 | 1 | 190 | 58 | 29 |

Giới hạn: một seed; test đã dùng một lần cho các cấu hình chốt trước. CI là paired bootstrap 2.000 lần theo câu hỏi. Phân rã lỗi là proxy từ vựng.
