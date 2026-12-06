# RAG Question Answering

Đồ án hỏi–đáp trên controlled TriviaQA subset, so sánh **T5 closed-book**, **Dense + DistilBERT extractive** và **Dense + T5 RAG**; Hybrid và reranker là các biến thể đối chiếu. Giao thức **research_train_dev_v2** chỉ xây corpus từ tài liệu train/dev và đã chạy đầy đủ local. Xem [kết quả và cách tái lập](docs/RESEARCH_TRAIN_DEV_V2.md) và [analysis JSON](results/research_train_dev_v2_analysis.json). Demo web và bằng chứng Colab vẫn thuộc **research_v1 lịch sử**.

## Bắt đầu ở đâu?

1. [Học cấu trúc và cách vận hành](docs/HOC_VA_VAN_HANH.md).
2. [Bản đồ thư mục và lệnh chạy](docs/ARCHITECTURE.md).
3. [Giao thức và kết quả corpus train/dev](docs/RESEARCH_TRAIN_DEV_V2.md), [bằng chứng phân tích](results/research_train_dev_v2_analysis.json).
4. Lịch sử v1: [protocol](docs/RESEARCH_PROTOCOL_V1.md), [kết quả](docs/RESEARCH_RESULTS_V1.md), [case demo](docs/CASES_RESEARCH_V1.md).

[Danh mục tài liệu](docs/README.md) gom các hướng dẫn hiện tại. Nội dung v2/v3 và README dài cũ nằm trong [tài liệu lịch sử](docs/history/README_LEGACY.md).

## Chạy demo

Chạy PowerShell trong thư mục `RAG`:

```powershell
python -m pip install -r requirements/demo.txt -r requirements/research.txt
python app.py
```

Mở http://127.0.0.1:8001/. Trang tự nạp mô hình (lần đầu khoảng một phút); khi trạng thái là **Sẵn sàng**, chọn một câu hỏi mẫu hoặc tự nhập câu hỏi. Trang so sánh ba mô hình cạnh nhau: **Mô hình 1 – generator không retrieval** (T5 closed book), **Mô hình 2 – retrieval-only / extractive** (Dense + DistilBERT) và **Mô hình 3 – RAG** (Dense + T5). Bên dưới là phần cải tiến, so sánh riêng Mô hình 3 với **Mô hình 3 cải tiến** (Dense 30 → reranker → T5 huấn luyện với context truy hồi); phần này chỉ chạy khi có `checkpoints/rerankers/ms-marco-MiniLM-L6-v2/` và `checkpoints/research_v1/rag_retrieved/`. Câu hỏi mẫu (3 câu cả ba mô hình đều đúng, mỗi trường hợp khác 1 câu) lấy từ tập dev và được tạo bằng `python -m scripts.select_demo_cases`. Kiểm tra nhanh trước khi chạy: `python -m scripts.check_demo` (thêm `--neural` để chạy thử một câu). Cần corpus/index và các checkpoint research_v1; clone source riêng chưa đủ để suy luận. Xem [chuẩn bị artifact và GitHub](docs/GITHUB_UPDATE.md).

## Cấu trúc để làm việc

```text
RAG/
├── app.py              # Mở web demo
├── README.md           # Bắt đầu tại đây
├── ragqa/              # API, giao diện và adapter suy luận
├── experiments/        # Dữ liệu, retrieval, train, evaluate
├── scripts/            # Kiểm tra, báo cáo, đóng gói
├── configs/            # Cấu hình nghiên cứu
├── requirements/       # Môi trường demo, research, test
├── notebooks/          # Hai workflow Colab
├── tests/              # Kiểm thử
├── docs/               # Hướng dẫn và hồ sơ nghiên cứu
│   ├── history/        # Tài liệu các phiên bản cũ
│   └── development/    # Đặc tả sản phẩm và thiết kế
├── deployment/         # Hugging Face Space tùy chọn
├── data/               # Corpus, index, split và provenance
├── checkpoints/        # Model theo từng phiên bản nghiên cứu và reranker
├── generator_finetuned/ # Model của bản demo cũ (trang web hiện tại không dùng)
├── results/            # Kết quả và bằng chứng đã chốt
└── outputs/            # ZIP bàn giao và logs local; Git bỏ qua
```

Để học pipeline hiện tại, bắt đầu với `configs/research_train_dev_v2.json` và [giao thức train/dev](docs/RESEARCH_TRAIN_DEV_V2.md); [bản đồ experiments](experiments/README.md) giải thích các module. Các artifact nghiên cứu đã chốt được giữ theo từng phiên bản.

## Kết quả research_train_dev_v2 đã chạy local

Corpus gồm **2.761 tài liệu / 81.205 chunks**, chỉ từ train/dev. Giữ đủ **300 câu test nội bộ**; 100 câu có ít nhất một trang nguồn tham chiếu trong corpus. Điểm official được tính lại từ dự đoán trong [analysis JSON](results/research_train_dev_v2_analysis.json):

| Pipeline | EM (%) | F1 (%) |
| --- | ---: | ---: |
| T5 closed-book | 8,33 | 12,82 |
| Dense + DistilBERT | 16,00 | 21,07 |
| Dense + T5 RAG | 18,00 | 21,31 |
| Hybrid RRF + T5 RAG | 23,33 | 27,04 |

Đối chiếu bốn cấu hình cải tiến trên cùng test; tất cả checkpoint thuộc v2:

| Truy hồi | Bộ sinh | EM (%) | F1 (%) |
| --- | --- | ---: | ---: |
| Dense | T5 RAG gốc v2 | 18,00 | 21,31 |
| Dense + reranker | T5 RAG gốc v2 | 24,00 | 26,83 |
| Dense | T5 học với context truy hồi | 19,33 | 23,47 |
| Dense + reranker | T5 học với context truy hồi | 26,33 | 29,93 |

Biến thể kết hợp tăng **8,33 điểm EM**, paired bootstrap 95% CI **[4,33; 12,33]** so với Dense RAG. Thực nghiệm chỉ có **một seed (42)**; đây là đánh giá lại trên test từng được phân tích, không phải test mới giữ kín. So sánh với v1 thay cả giao thức corpus và checkpoint nên không phải đối chiếu riêng một cải tiến mô hình.

Chấm tự động `agent_self_review` trên 50 câu mỗi nhánh: **5/50 Dense RAG**, **8/50 Hybrid RAG** có bằng chứng hỗ trợ; **chưa có người chấm**. Xem [rubric summary](results/research_train_dev_v2_review_summary.json). Kết quả này không áp dụng cho nhánh reranker cải tiến chưa được chấm. Đợt kiểm tra giao thức và mã nghiên cứu ([biên bản](results/research_train_dev_v2_checks.json)): **86 tests PASS**.

## Kết quả research_v1 lịch sử và giới hạn

Đã chạy đủ 200 dev/300 test nội bộ. Điểm official trên test:

| Hệ | EM | F1 |
| --- | ---: | ---: |
| T5 closed-book | 8.33% | 12.82% |
| Dense + DistilBERT extractive | 53.33% | 60.17% |
| Dense + T5 RAG | 57.67% | 62.68% |
| Hybrid RRF + T5 RAG | 56.33% | 61.36% |
| Checkpoint RAG bỏ context — ablation | 6.67% | 12.26% |

Hybrid–Dense test EM = -1,33 điểm phần trăm, CI 95% [-6,00; +3,33] gồm 0. Chưa chứng minh Hybrid tốt hơn ổn định. Bộ truy hồi MiniLM cố định; pipeline nối context vào T5 áp dụng ý tưởng Lewis et al. (2020), chưa tái lập joint retriever training/latent-document marginalization của bài gốc.

**Mô hình nhóm đề xuất (điểm cộng):** cross-encoder reranker (`ms-marco-MiniLM-L6-v2`) chọn lại 2 passage từ 30 ứng viên Dense, cộng T5 RAG train lại với context truy hồi (cùng 1.865 QA và siêu tham số). Trên test, chạy một lần theo [biên bản chốt](results/research_v1_improvements_test_lock.json): **EM/F1 official 63,33%/68,07%**, hơn Dense RAG T5 +5,67 điểm EM, CI 95% [+0,67; +10,33]. Ablation: chỉ reranker +3,67 (CI chứa 0); chỉ train lại T5 −0,67 (không cải thiện), nên lợi ích đến từ việc kết hợp hai thành phần.

Trên dev v1 còn có ablation số passage và token budget: với 512 token, passage thứ 3 bị cắt gần hết nên không đổi đáp án nào. Chi tiết và giới hạn lịch sử: [các cải tiến v1](docs/IMPROVEMENTS_RESEARCH_V1.md).

[Colab T4](docs/COLAB_VERIFICATION_RESEARCH_V1.md) đã replay đủ 500 QA × 5 cấu hình: **2.500 raw answers và QA EM/F1 khớp local**. Một câu dev đổi thứ tự passage ở hạng thấp; context và đáp án không đổi. Chưa train lại trên Colab.

**Faithfulness/citation do người chấm còn NOT RUN**. Người dùng tự chấm [phiếu 100 dòng/50 QA](results/research_v1_test/human_review_author.csv) theo [hướng dẫn chấm](docs/REVIEW_RUBRIC.md), với loại reviewer `human_author`, dùng công cụ `scripts/review_tool.html`. Hai probe Antigonus/Fivestones vẫn sai; không thay output bằng ground truth để demo.

## Kiểm tra phần mềm

```powershell
python -m pip install -r requirements/test.txt
python -m pytest --ignore=outputs -q
python -m unittest discover -s tests -v
python -m experiments --list
```

Đợt kiểm tra cập nhật giao thức v2 đã ghi nhận **86 tests PASS** ở nhóm nghiên cứu và báo cáo (`results/research_train_dev_v2_checks.json`); bộ test đầy đủ hiện tại gồm 168 tests PASS (chạy qua `pytest --ignore=outputs` hoặc `unittest discover`). Trên clone chỉ có source, có thể chạy các nhóm nghiên cứu:

```powershell
python -m unittest discover -s tests -p 'test_research*.py' -v
python -m unittest discover -s tests -p 'test_triviaqa_metrics.py' -v
python -m unittest tests.test_train_dev_corpus tests.test_train_dev_report -v
```

Chạy toàn bộ sau khi chuẩn bị corpus demo lịch sử. Dữ liệu/model lớn và cache không đưa vào Git; không ép stage chúng. Xem [biên bản dọn](docs/CLEANUP.md) trước khi bàn giao; [trạng thái nâng cấp v1](docs/RESEARCH_UPGRADE_STATUS.md) là hồ sơ lịch sử.

Kiểm tra mã Python bằng `python -m pip install -r requirements/lint.txt`, sau đó chạy `python -m ruff check app.py ragqa experiments scripts deployment tests`. Phạm vi và ngoại lệ của mã nghiên cứu đã khóa được giải thích trong [biên bản clean code](docs/CLEAN_CODE_REVIEW.md).
