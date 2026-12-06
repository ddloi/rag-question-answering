# Giao thức corpus train dev và đánh giá lại

`research_train_dev_v2` thay đổi nguồn tạo kho tra cứu: chỉ lấy các trang Wikipedia đi kèm QA train và dev. Tất cả câu hỏi, đáp án và nguồn tham chiếu của test được giữ để đánh giá; tài liệu chỉ đi kèm test không được thêm vào corpus. Ba pipeline chính vẫn là T5 closed-book, Dense + DistilBERT và Dense + T5 RAG.

## Khác biệt với research_v1

| Thành phần | research_v1 lịch sử | research_train_dev_v2 |
| --- | ---: | ---: |
| Nguồn tạo corpus | Trang đi kèm train, dev, test | Trang đi kèm train, dev |
| Số tài liệu sau loại trùng | 3.157 | 2.761 |
| Số chunk sau loại trùng | 90.667 | 81.205 |
| QA train ứng viên | 2.000 | 2.000, không đổi |
| QA train có positive chunk | 1.866 | 1.866, không đổi |
| QA dev | 200 | 200, không đổi |
| QA test nội bộ | 300 | 300, không đổi |
| Chia chunk | Tối đa 200 từ, overlap 40 | Không đổi |
| Embedding và chỉ mục | MiniLM 384 chiều, FAISS IndexFlatIP | Cùng phiên bản, chỉ giữ vector của chunk hợp lệ |

Số liệu trên lấy từ [biên bản corpus](../results/research_train_dev_corpus_audit.json), không phải ước lượng. Có 396 tài liệu và 9.462 chunk bị loại. Năm tệp QA/positive train của v2 có checksum giống bản gốc. Builder dựng lại nội dung từ raw source đã khóa, kiểm tra provenance rồi chép đúng vector theo chunk ID và văn bản; nó không học lại MiniLM và không dùng đáp án test để chọn tài liệu.

Trong 300 câu test, **100 câu có ít nhất một trang nguồn còn trong corpus**, gồm 43 câu còn đủ các trang nguồn và 57 câu chỉ còn một phần; 200 câu không còn trang nguồn được gắn sẵn trong TriviaQA. Đây là độ phủ theo mã tài liệu, **không phải tỷ lệ câu trả lời được**. Một tài liệu khác vẫn có thể chứa bằng chứng; ngược lại, chuỗi đáp án xuất hiện không bảo đảm hỗ trợ đúng quan hệ mà câu hỏi yêu cầu. Không được loại 200 câu này để nâng điểm.

Corpus chứa văn bản tri thức khác với việc đưa nhãn test vào train. Tuy vậy, corpus v1 phụ thuộc vào danh sách tài liệu của test nên không đáp ứng giao thức train/dev-only của giảng viên. Kết quả v1 vẫn được bảo toàn và ghi rõ là lịch sử; không đổi tên điểm v1 thành điểm v2.

## Kết quả đã chạy local

Đã hoàn tất huấn luyện, đánh giá 200 câu dev và đánh giá lại đủ 300 câu test nội bộ trên corpus mới. [Analysis JSON](../results/research_train_dev_v2_analysis.json) có trạng thái `complete`, kiểm tra hash và tính lại EM/F1 từ các dự đoán đã lưu. [Báo cáo Word](../reports/Nhom04_Rag-question-answering_v14.docx) trình bày các pipeline và kết quả.

| Pipeline trên 300 câu test | Official EM (%) | Official F1 (%) |
| --- | ---: | ---: |
| T5 closed-book | 8,33 | 12,82 |
| Dense + DistilBERT | 16,00 | 21,07 |
| Dense + T5 RAG | 18,00 | 21,31 |
| Hybrid RRF + T5 RAG | 23,33 | 27,04 |

Phép đối chiếu riêng của biến thể cải tiến giữ cùng corpus và 300 câu test. “T5 RAG gốc” dưới đây là checkpoint **v2** học với một positive chunk, không phải checkpoint lịch sử v1.

| Truy hồi | Cách huấn luyện T5 | Official EM (%) | Official F1 (%) |
| --- | --- | ---: | ---: |
| Dense | T5 RAG gốc của v2 | 18,00 | 21,31 |
| Dense + reranker | T5 RAG gốc của v2 | 24,00 | 26,83 |
| Dense | T5 học với context truy hồi | 19,33 | 23,47 |
| Dense + reranker | T5 học với context truy hồi | 26,33 | 29,93 |

Biến thể kết hợp đạt EM cao nhất trong bốn cấu hình này: tăng 8,33 điểm phần trăm so với Dense RAG, paired bootstrap 95% CI [4,33; 12,33], 2.000 lần lấy mẫu theo câu hỏi. Dense RAG so với extractive tăng 2,00 điểm EM nhưng CI [-1,67; 5,67] còn chứa 0. Đây là kết quả **một seed (42)** trên test đã từng được xem; CI không đo biến thiên giữa nhiều lần huấn luyện và không tạo ra bằng chứng từ một tập test giữ kín mới.

Cả ba T5 đều dùng 1.865 QA train và 200 QA dev, chạy 3 epoch, chọn checkpoint epoch 1 theo dev loss. Dev loss tốt nhất lần lượt là 2,5898 (closed-book), 1,5144 (RAG gốc) và 1,2182 (T5 học với context truy hồi). Không fine-tune thêm MiniLM, DistilBERT hay reranker.

[Chấm tự động theo rubric](../results/research_train_dev_v2_review_summary.json) trên 50 câu mỗi nhánh ghi nhận bằng chứng hỗ trợ đáp án ở **5/50 Dense RAG (10%)** và **8/50 Hybrid RAG (16%)**; Hybrid có thêm một trường hợp chưa rõ. Đây là `agent_self_review`, **chưa có chấm của người** và chưa chấm biến thể reranker + T5 cải tiến. Không dùng EM/F1 thay cho đánh giá hỗ trợ bằng chứng.

Đợt kiểm tra giao thức và mã nghiên cứu ghi nhận **86 tests PASS**. Các lượt trên chạy local; demo web và bằng chứng Colab hiện vẫn thuộc `research_v1`.

## Train dev và test dùng dữ liệu gì

- **T5 closed-book:** fine-tune trên câu hỏi train và đáp án; context rỗng. Dùng dev loss để chọn checkpoint. Test chỉ đưa câu hỏi vào mô hình.
- **Dense + DistilBERT:** không fine-tune thêm trong đồ án. Xây FAISS từ corpus train/dev bằng MiniLM cố định; dùng DistilBERT QA đã huấn luyện sẵn. Test đưa câu hỏi vào Dense rồi đưa câu hỏi và các passage được tìm thấy vào bộ trích xuất.
- **Dense + T5 RAG:** fine-tune T5 với một positive chunk tìm bằng khớp chuỗi đáp án trong tài liệu nguồn của câu train. Dev/test dùng context tự truy hồi, không thay bằng tài liệu chuẩn khi truy hồi sai. Chỉ chọn checkpoint theo dev loss.
- **Biến thể cải tiến:** reranker cố định xếp lại ứng viên; T5 khởi tạo từ T5-base và học với context truy hồi hoặc positive chunk kèm distractor theo quy tắc chỉ áp dụng cho train. Dev/test không dùng nhãn để cứu context.

V2 dùng checkpoint được huấn luyện riêng: thay corpus có thể làm thay đổi context dev và checkpoint được chọn. Evaluator kiểm tra đúng dataset manifest và checksum mô hình, không chấp nhận ghép checkpoint v1 vào kết quả v2. Các manifest huấn luyện ghi số QA thực sự dùng sau kiểm tra token; không suy ra số QA train cuối cùng chỉ từ 1.866 positive ban đầu.

## Tái lập corpus và ba pipeline

Chạy tại thư mục `RAG` với môi trường đã cài `requirements/research.txt`, model theo revision trong manifest, dữ liệu raw `research_v1` và chỉ mục gốc. Lệnh builder dùng vector gốc đã khóa để tránh mã hóa lại; vì vậy clone chỉ có source chưa đủ.

Các lệnh sau dành cho output chưa tồn tại. Chương trình từ chối ghi đè dataset/run đã hoàn tất. Nếu đã có artifact, kiểm tra manifest và dùng chúng; muốn thí nghiệm mới phải chọn đường dẫn output/run riêng và truyền nhất quán vào các bước sau.

```powershell
python -m scripts.build_train_dev_corpus
python -m experiments.research_train --system closed_book --data-dir data/research_train_dev_v2
python -m experiments.research_train --system rag --data-dir data/research_train_dev_v2
python -m experiments.research_evaluate --data-dir data/research_train_dev_v2 --split dev --run-dir results/research_train_dev_v2_dev
```

Sau khi chốt cấu hình và kiểm tra kết quả dev, đánh giá đủ 300 câu test:

```powershell
python -m experiments.research_evaluate --data-dir data/research_train_dev_v2 --split test --final --run-dir results/research_train_dev_v2_test
```

Evaluator chạy cả ba pipeline và hai cấu hình bổ sung Hybrid RAG, RAG bỏ context. Đáp án chuẩn chỉ phục vụ chấm điểm/chẩn đoán, không truyền vào bộ truy hồi hoặc bộ trả lời. Chỉ số document recall vẫn chia cho toàn bộ nguồn tham chiếu của từng câu, gồm nguồn ngoài corpus. Các trường `source_document_coverage` mô tả riêng mức thiếu nguồn; không đổi mẫu số âm thầm.

## Biến thể cải tiến và ablation

Cần thêm checkpoint reranker tại `checkpoints/rerankers/ms-marco-MiniLM-L6-v2/` theo revision đã khai báo. Huấn luyện T5 cải tiến và khảo sát dev:

```powershell
python -m experiments.research_train_retrieved --data-dir data/research_train_dev_v2 --reference-run checkpoints/research_train_dev_v2/rag
python -m experiments.research_ablation --data-dir data/research_train_dev_v2 --rag checkpoints/research_train_dev_v2/rag --run-dir results/research_train_dev_v2_ablation_dev
```

Nếu khảo sát thêm checkpoint T5 cải tiến trên dev, dùng `--rag checkpoints/research_train_dev_v2/rag_retrieved` và một `--run-dir` mới. Trước các lượt test cải tiến, biên bản `results/research_train_dev_v2_improvements_test_lock.json` phải ghi model hash, dataset hash, reranker hash, source hash và danh sách cấu hình. Không dùng lock v1 và không sửa lock theo kết quả test. Khi biên bản đã có và hợp lệ, các lệnh được kiểm tra bằng checksum:

```powershell
python -m experiments.research_ablation --data-dir data/research_train_dev_v2 --split test --lock results/research_train_dev_v2_improvements_test_lock.json --rag checkpoints/research_train_dev_v2/rag --configs dense_top2_512,rerank_top2_512 --run-dir results/research_train_dev_v2_improvements_test_rag
python -m experiments.research_ablation --data-dir data/research_train_dev_v2 --split test --lock results/research_train_dev_v2_improvements_test_lock.json --rag checkpoints/research_train_dev_v2/rag_retrieved --configs dense_top2_512,rerank_top2_512 --run-dir results/research_train_dev_v2_improvements_test_rag_retrieved
```

Đăng ký cấu hình trước một lượt chạy mới không làm 300 câu test này trở thành tập chưa từng được xem. Chúng đã được phân tích khi phát triển v1; phải gọi đây là đánh giá lại trên test nội bộ đã có, không tuyên bố thử nghiệm mù mới.

## Tổng hợp bằng chứng và kiểm tra

```powershell
python -m scripts.report_train_dev_research --refresh
python -m unittest discover -s tests -p 'test_research*.py' -v
python -m unittest tests.test_train_dev_corpus tests.test_train_dev_report -v
```

[Analysis JSON](../results/research_train_dev_v2_analysis.json) kiểm tra hash đầu vào, tính lại EM/F1 từ dự đoán, tổng hợp train/dev/test, phân nhóm độ phủ nguồn và paired bootstrap theo câu hỏi. Trạng thái `partial`/`pending` nghĩa artifact chưa đầy đủ; không coi là kết quả thành công hay thay bằng điểm 0. `--refresh` chỉ thay bản tổng hợp dẫn xuất, không sửa run gốc.

Phải báo cáo đủ điểm của mọi cấu hình, gồm trường hợp không cải thiện. So sánh v1–v2 chỉ là so sánh mô tả hai giao thức corpus và có thể cả checkpoint khác nhau; không quy toàn bộ chênh lệch cho một thay đổi mô hình. Bootstrap thể hiện bất định theo câu hỏi, chưa phản ánh nhiều seed huấn luyện. Nhãn faithfulness/citation cũ không tự chuyển sang câu trả lời mới; nhãn tự động v2 được lưu riêng, phiếu người chấm chưa hoàn thành không được tính là đã có đánh giá thủ công.

## Demo và artifact lịch sử

Trang web hiện vẫn dùng `research_v1`. Việc tạo v2 và báo cáo v2 không tự đổi đường dẫn model/index của ứng dụng; cần một lần chuyển cấu hình có kiểm thử riêng nếu muốn demo v2. Điểm Colab và các phiếu review v1 cũng chỉ chứng minh đúng phiên bản v1.

Các artifact v2 nằm trong `data/research_train_dev_v2`, `checkpoints/research_train_dev_v2` và các run `results/research_train_dev_v2_*`. Trạng thái thực tế lấy từ manifest của từng artifact, không từ việc lệnh được liệt kê trong hướng dẫn này.
