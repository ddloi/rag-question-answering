"""Oral-defence notes (vấn đáp): likely questions from the lecturer and short answers, in the student's voice.

    python docs/BaoCao/build_van_dap.py      ->  docs/BaoCao/On_tap_van_dap.docx
Numbers match the report (Chương 4); re-check them there before the defence.
"""
from pathlib import Path

import docx
from docx.shared import Pt

OUT = Path(__file__).resolve().parent / 'On_tap_van_dap.docx'

QA = [
    ('A. Tổng quan đề tài', [
        ('Đề tài của nhóm giải bài toán gì?',
         'Bài toán hỏi đáp miền mở có truy hồi. Đầu vào là một câu hỏi kiến thức tiếng Anh, đầu ra là một câu trả lời ngắn kèm '
         'các đoạn văn Wikipedia làm bằng chứng. Khác đọc hiểu kiểu SQuAD là hệ thống không được cho sẵn đoạn văn, phải tự tìm '
         'trong kho 3.157 trang (90.667 đoạn) rồi mới trả lời.'),
        ('“Mô hình” của đề tài là gì?',
         'Là toàn bộ quy trình bảy bước: bộ dữ liệu → kiểm tra và tiền xử lý → offline (huấn luyện, lập chỉ mục) → online '
         '(kiểm thử) → đánh giá → phân tích lỗi → cải tiến. Dense, BM25/Hybrid, T5, DistilBERT, reranker chỉ là phương pháp '
         'dùng bên trong các bước.'),
        ('Ba mô hình là gì, khác nhau chỗ nào?',
         'Mô hình 1 – Generator không retrieval (T5 closed book): chỉ đọc câu hỏi, trả lời bằng kiến thức trong tham số. Mô hình 2 – Retrieval-only / extractive baseline (Dense + DistilBERT): tìm '
         '3 đoạn rồi chép nguyên một cụm từ trong đoạn. Mô hình 3 – RAG (Dense + T5): tìm 2 đoạn, đặt cạnh câu hỏi rồi T5 tự '
         'sinh câu trả lời. Mô hình 3 cải tiến thêm reranker chọn 2 đoạn tốt nhất trong 30 đoạn và T5 được huấn luyện trên '
         'chính context truy hồi.'),
        ('Pipeline của mỗi mô hình gồm những bước nào?',
         'Bốn bước: chunking → embedding/index → retrieval → generation. Mô hình 1 bỏ qua ba bước đầu, chỉ có generation '
         '(T5 sinh từ câu hỏi). Mô hình 2: chunk 200 từ → MiniLM + FAISS → Dense lấy 3 đoạn → DistilBERT trích span. Mô hình '
         '3: chunk 200 từ → MiniLM + FAISS → Dense lấy 2 đoạn → T5 RAG sinh. Bản cải tiến thêm reranker vào bước retrieval '
         '(Dense 30 → cross-encoder → 2 đoạn) và thay T5 ở bước generation.'),
        ('Lấy một ví dụ cụ thể đi qua pipeline?',
         'Câu dev “In our solar system, the sun is composed of mostly which gas?” (đáp án Hydrogen). Chunking: trang “Sun” '
         '9.508 từ thành 60 đoạn. Embedding: câu hỏi thành vector 384 chiều (0,0037; 0,0707; …). Retrieval: FAISS trả '
         'Solar System 0,7058, Sun 0,6667, Sun 0,6352. Generation: Mô hình 1 trả “Nitrogen”, Mô hình 2 trả “helium”, Mô hình 3 '
         'trả “Helium” dù context có “hydrogen”; bản cải tiến (reranker đưa một đoạn Solar System từ hạng 8 lên hạng 1, T5 '
         'cải tiến) trả “Hydrogen”.'),
        ('Offline và online là gì trong đề tài?',
         'Offline là phần huấn luyện, chạy một lần trước khi có người dùng: chia đoạn, mã hóa 90.667 đoạn, dựng FAISS và '
         'BM25, fine-tune ba bản T5. Online là phần kiểm thử: mỗi câu hỏi của người dùng hoặc của 300 câu test đi qua truy hồi '
         'và sinh câu trả lời. Tách hai pha để bước tốn kém không lặp lại khi trả lời.'),
        ('Đầu vào và đầu ra của từng mô hình?',
         'Mô hình 1: vào “question: <câu hỏi> context: ” (context rỗng), ra câu trả lời, không nguồn. Mô hình 2: vào 3 cặp '
         '(câu hỏi, đoạn i), ra một span chép từ đoạn hoặc chuỗi rỗng, kèm 3 đoạn. Mô hình 3: vào một chuỗi “question: … '
         'context: Source [1] | tiêu đề, đoạn 1, Source [2] | tiêu đề, đoạn 2” cắt ở 512 token, ra câu trả lời sinh kèm các '
         'đoạn đã đọc. Mô hình 3 cải tiến cùng dạng với Mô hình 3, chỉ khác hai đoạn do reranker chọn.'),
    ]),
    ('B. Bộ dữ liệu', [
        ('Bộ dữ liệu gì, bao quát những lĩnh vực nào?',
         'TriviaQA (Joshi và cộng sự, 2017): khoảng 95 nghìn câu đố do người chơi trivia viết, ghép với tài liệu Wikipedia và '
         'web. Lĩnh vực rất rộng: lịch sử – chính trị, khoa học – tự nhiên, địa lý, văn học, nghệ thuật – âm nhạc, điện ảnh – '
         'truyền hình, thể thao, văn hóa – đời sống. Trên 800 câu nhóm gán nhãn, nhiều nhất là điện ảnh (17,9%), khoa học '
         '(14,9%), lịch sử (14,1%); không lĩnh vực nào quá 18%.'),
        ('Từ bộ gốc đến bộ của nhóm như thế nào?',
         'Cấu hình rc.wikipedia (train 61.888, validation 7.993, test 7.701). Nhóm lấy 2.000 câu train hợp lệ đầu tiên, sau lọc '
         'còn 1.865 câu; lấy 500 câu validation chia thành 200 dev và 300 test. Kho tài liệu là mọi trang đi kèm các câu đã '
         'chọn: 3.157 trang, chia thành 90.667 đoạn.'),
        ('Tại sao không dùng tập test chính thức?',
         'Tập test chính thức của TriviaQA không công bố đáp án nên không chấm được. Nhóm tách test nội bộ từ validation; vì '
         'vậy số liệu không so trực tiếp với bảng xếp hạng.'),
        ('Tại sao chỉ dùng 2.000 câu train, không dùng hết 61.888?',
         'Ba lý do: (1) kho tài liệu dựng từ trang đi kèm câu hỏi, dùng hết sẽ to khoảng 30 lần (ước tính tới 2 triệu đoạn), '
         'máy cá nhân không mã hóa và lập chỉ mục kịp; (2) ba T5 phải huấn luyện trên GPU 6 GB, dữ liệu gấp 33 lần thì mỗi lượt '
         'mất hàng chục giờ, không còn thời gian thử cải tiến; (3) mục tiêu là so sánh các mô hình trong cùng điều kiện, không '
         'phải đạt điểm cao nhất. Đổi lại điểm tuyệt đối thấp hơn – đã ghi ở Hạn chế.'),
        ('Chia dev/test thế nào để không thiên vị?',
         'Sắp 500 câu theo mã băm SHA-256 của “42:<mã câu hỏi>”, 200 câu đầu là dev, 300 câu sau là test. Cách chia ngẫu nhiên '
         'nhưng lặp lại được và không nhìn đáp án. Đã kiểm tra không câu nào trùng giữa train, dev, test theo cả ID và nội dung.'),
        ('Train và test có dùng chung tài liệu không? Có rò rỉ không?',
         'Câu hỏi không trùng, nhưng có 85 trang dùng chung giữa train và test vì cùng một kho tài liệu. Đây không phải rò rỉ '
         'đáp án, nhưng nghĩa là kết quả chưa nói được về tài liệu hoàn toàn mới – nhóm ghi rõ ở Hạn chế.'),
    ]),
    ('C. Tiền xử lý', [
        ('Làm sạch dữ liệu gồm những gì?',
         'Thay mọi khoảng trắng liên tiếp bằng một dấu cách; gán ID mỗi trang theo mã băm nội dung để loại trang trùng; chuẩn '
         'hóa câu hỏi (NFKC, chữ thường, gộp khoảng trắng) để phát hiện câu trùng; bỏ bản ghi thiếu câu hỏi, đáp án hoặc trang.'),
        ('Chunking làm thế nào, vì sao 200 từ chồng lấn 40?',
         'Cửa sổ 200 từ, đoạn sau bắt đầu lùi 40 từ (bước 160 từ). Chồng lấn giúp câu ở ranh giới không bị cắt mất. 200 từ '
         'vừa đủ ngữ cảnh mà hai đoạn vẫn gần vừa 512 token của T5. Ví dụ trang “Sun” 9.508 từ cho 60 đoạn.'),
        ('Positive chunk là gì, tìm thế nào?',
         'Là đoạn chứa đáp án dùng để huấn luyện T5 RAG. Sau khi chuẩn hóa, chương trình duyệt các đoạn của trang đi kèm câu '
         'hỏi và lấy đoạn đầu tiên chứa đáp án như một cụm từ nguyên vẹn. 134 câu không tìm được bị loại; 1 câu bị loại vì '
         'đáp án rơi ra ngoài 512 token, còn 1.865 câu.'),
        ('Cách tìm positive chunk có nhược điểm gì?',
         'Là giám sát yếu: đoạn chứa chuỗi đáp án chưa chắc nói đúng điều câu hỏi hỏi. Ví dụ câu Judi Dench sinh ở đâu (York), '
         'đoạn được chọn thuộc trang England nói về York thời La Mã. Nhóm không lọc kiểu này ở dev/test để không làm đẹp điểm.'),
        ('Ba giới hạn độ dài trong hệ thống là gì?',
         'Đoạn đo bằng từ (200 từ); MiniLM chỉ đọc 256 token (55,7% đoạn dài hơn nên bị cắt khi mã hóa); T5 đọc tối đa 512 '
         'token cho cả câu hỏi và context. Một đoạn 200 từ khoảng 290 token T5 nên đoạn 2 thường bị cắt – chỉ 6,3% câu test '
         'đọc trọn đoạn 2.'),
    ]),
    ('D. Truy hồi và chỉ mục', [
        ('Dense retrieval hoạt động thế nào?',
         'MiniLM mã hóa câu hỏi và đoạn văn thành vector 384 chiều (trung bình vector token rồi chuẩn hóa độ dài 1). Độ liên '
         'quan là tích vô hướng, bằng cosine vì vector đã chuẩn hóa. FAISS trả các đoạn có điểm cao nhất.'),
        ('Vì sao dùng IndexFlatIP mà không dùng chỉ mục xấp xỉ?',
         'Với 90.667 vector, tìm chính xác chỉ mất khoảng 12,5 ms mỗi câu. Dùng flat để không thêm sai số do tìm gần đúng vào '
         'phép so sánh các mô hình.'),
        ('BM25 và RRF là gì? Hybrid để làm gì?',
         'BM25 chấm theo từ khóa (tần suất, độ hiếm, độ dài đoạn). RRF gộp hai bảng xếp hạng: điểm = tổng 1/(60 + thứ hạng). '
         'Hybrid kỳ vọng kết hợp nghĩa (Dense) và từ khóa (BM25). Kết quả: recall tăng nhẹ nhưng EM không tăng ổn định (56,33% '
         'so với 57,67%) vì đổi thứ tự hai đoạn đầu có lúc thay mất đoạn đúng; BM25 cài bằng Python thuần nên chậm (~406 ms).'),
        ('Reranker cross-encoder khác bộ mã hóa câu (bi-encoder) chỗ nào?',
         'Bi-encoder mã hóa câu hỏi và đoạn riêng nên tính trước được, rất nhanh. Cross-encoder đọc câu hỏi và đoạn cùng lúc '
         'nên so khớp từng từ, chính xác hơn nhưng chậm, nên chỉ dùng để xếp lại 30 ứng viên (thêm ~110 ms mỗi câu).'),
    ]),
    ('E. Từng mô hình', [
        ('Mô hình 1 được huấn luyện thế nào, để làm gì?',
         'Fine-tune T5-base với đầu vào “question: <câu hỏi> context: ” để trống, nhãn là đáp án. Nó là baseline đo khả năng '
         'trả lời không cần truy hồi; dùng cùng khởi tạo và dữ liệu với Mô hình 3 để so sánh công bằng.'),
        ('Mô hình 2 chọn câu trả lời thế nào?',
         'Mỗi cặp (câu hỏi, đoạn) cho DistilBERT điểm bắt đầu và kết thúc của từng token; điểm span = điểm bắt đầu + điểm kết '
         'thúc, span dài tối đa 20 token và nằm trong đoạn. Lấy span điểm cao nhất trong 3 đoạn nếu điểm > 2, nếu không thì '
         'trả rỗng. DistilBERT dùng checkpoint SQuAD, không fine-tune thêm.'),
        ('Mô hình 3 dựng đầu vào thế nào?',
         'Lấy 2 đoạn Dense đầu, viết “Source [i] | tiêu đề” rồi văn bản, đặt sau “question: <câu hỏi> context: ”, token hóa '
         'tối đa 512 token. Khi huấn luyện, context là positive chunk; dev dùng 2 đoạn truy hồi thật để dev loss sát điều kiện '
         'kiểm thử.'),
        ('Giải mã T5 dùng tham số gì?',
         'Beam search 4 nhánh, hệ số phạt độ dài 0,8, cấm lặp cụm 3 token, tối đa 32 token mới.'),
        ('Mô hình 3 cải tiến gồm những gì? Tại sao nghĩ ra?',
         'Phân tích lỗi cho thấy (1) T5 chỉ đọc 2 đoạn nên thứ tự xếp hạng rất quan trọng, (2) T5 RAG học với đoạn đúng nhưng '
         'kiểm thử với đoạn có nhiễu. Nên nhóm thêm reranker (Dense 30 → cross-encoder → 2 đoạn) và huấn luyện lại T5 trên '
         'context sau reranker; câu nào 2 đoạn đó không chứa đáp án thì ghép đoạn đúng với một đoạn nhiễu (78% câu dùng '
         'nguyên context truy hồi, 22% dùng đoạn đúng + đoạn nhiễu).'),
    ]),
    ('F. Huấn luyện', [
        ('Cấu hình huấn luyện?',
         'T5-base, seed 42, AdamW lr 0,0003, weight decay 0,01, batch hiệu dụng 16 (2 × cộng dồn 8), 3 epoch = 351 bước, '
         'BF16, gradient checkpointing, cắt gradient 1,0; chọn checkpoint có dev loss thấp nhất.'),
        ('Loss là gì?',
         'Cross-entropy trên các token của đáp án, decoder được cho trước token đúng ở bước trước (teacher forcing).'),
        ('Vì sao checkpoint tốt nhất ở cuối epoch 1?',
         'Dev loss tăng từ epoch 1 đến 3 – mô hình bắt đầu học thuộc 1.865 câu (overfit). Vì vậy nhóm giữ checkpoint có dev '
         'loss thấp nhất thay vì checkpoint cuối.'),
        ('Vì sao dùng BF16 mà không FP16?',
         'Lượt chạy thử FP16 bị tràn số (giá trị không hữu hạn) với T5; BF16 có dải giá trị rộng hơn nên ổn định.'),
        ('Huấn luyện mất bao lâu, trên máy gì?',
         'RTX 3050 Laptop 6 GB: T5 closed book ~13 phút, T5 RAG ~11 phút, T5 cải tiến ~29 phút (thêm bước truy hồi và rerank '
         'cho câu train). Colab chỉ dùng chạy lại suy luận, khớp 2.500/2.500 đáp án.'),
    ]),
    ('G. Đánh giá', [
        ('EM và F1 tính thế nào?',
         'Chuẩn hóa (chữ thường, bỏ dấu câu, bỏ a/an/the, gộp khoảng trắng). EM = 1 nếu giống hệt; F1 theo từ chung, '
         'precision = chung/số từ dự đoán, recall = chung/số từ đáp án. Lấy max trên các đáp án tham chiếu. Ví dụ “The '
         'Hydrogen gas” với “Hydrogen”: EM 0, F1 ≈ 0,67.'),
        ('Official và canonical khác gì?',
         'Official chấp nhận đáp án chính và toàn bộ bí danh của TriviaQA; canonical chỉ đáp án chính. Ví dụ “Saddam” đúng '
         'theo official nhưng sai theo canonical (“Saddam Hussein”).'),
        ('Doc hit, doc recall, answer recall khác gì?',
         'Doc hit@k: có ít nhất một trang nguồn trong k đoạn đầu. Doc recall@k: tỷ lệ trang nguồn tìm lại được. Answer '
         'recall@k: chuỗi đáp án có xuất hiện trong k đoạn đầu.'),
        ('Bootstrap theo cặp để làm gì?',
         'Lấy mẫu lại 300 câu 2.000 lần (seed 42), mỗi lần tính chênh lệch EM của hai mô hình trên cùng câu, lấy khoảng 95%. '
         'Nếu khoảng không chứa 0 thì chênh lệch đáng tin hơn biến động ngẫu nhiên theo câu hỏi.'),
        ('Làm sao chắc không “chỉnh theo test”?',
         'Mọi lựa chọn cấu hình làm trên dev. Trước khi chạy test, nhóm ghi biên bản chốt 4 cấu hình và giả thuyết; test chạy '
         'một lần và báo cáo mọi kết quả.'),
        ('Faithfulness đánh giá thế nào?',
         'Mẫu 50 câu test; bộ chấm tự động đọc câu hỏi, câu trả lời và context (không xem đáp án chuẩn), gán supported / '
         'unsupported / unclear. Mô hình 3 cải tiến được hỗ trợ 70% so với 52% của Mô hình 3. Hai bộ chấm đồng thuận 88% '
         '(kappa 0,80). Chưa có nhãn người – đây là hạn chế.'),
    ]),
    ('H. Kết quả và lý do', [
        ('Kết quả chính?',
         'Official EM/F1 trên 300 câu test: Mô hình 1 8,33/12,82; Mô hình 2 53,33/60,17; Mô hình 3 57,67/62,68; Mô hình 3 cải '
         'tiến 63,33/68,07 (+5,67 điểm EM so với Mô hình 3, CI 95% [+0,67; +10,33]).'),
        ('Vì sao Mô hình 3 hơn Mô hình 1 nhiều vậy?',
         'Đúng 151 câu Mô hình 1 sai, ngược lại chỉ 3 câu. Kiến thức cần trả lời nằm trong tài liệu chứ không nằm trong tham '
         'số T5-base; có context thì T5 chỉ cần đọc và chép. Bằng chứng: bỏ context khỏi Mô hình 3, EM tụt còn 6,67%.'),
        ('Vì sao Mô hình 3 hơn Mô hình 2 dù Mô hình 2 đọc nhiều đoạn hơn?',
         'Mô hình 2 có đáp án trong context ở 250 câu, Mô hình 3 chỉ 229 câu, nhưng khi có đáp án thì T5 đúng 75,11% còn '
         'DistilBERT 64,00%. DistilBERT chấm từng đoạn riêng (điểm giữa các đoạn không so được), học trên SQuAD nên 31 câu trả '
         'rỗng và 39 câu lệch biên span. Chênh +4,33 điểm nhưng CI còn chứa 0 – nhóm nói rõ là chưa chắc chắn thống kê.'),
        ('Vì sao bản cải tiến tốt hơn?',
         'Reranker đưa đoạn đúng lên hạng 1 (answer recall@1 68,00% → 76,33%), mà đoạn hạng 1 gần như luôn được đọc trọn. T5 '
         'cải tiến quen với đoạn nhiễu. 38 câu sửa đúng, 21 câu làm sai. Ablation: reranker đóng góp chính; T5 cải tiến đứng '
         'riêng không giúp, chỉ giúp khi đi với reranker.'),
        ('Lỗi lớn nhất của Mô hình 3 là gì?',
         'Theo canonical: 60 câu sinh sai dù context có đáp án, 42 câu truy hồi trượt top 5, 34 câu chọn/cắt context, 3 câu kho '
         'thiếu đáp án. Nhóm lỗi “sinh sai dù có đáp án” vẫn lớn nhất kể cả ở bản cải tiến.'),
        ('Chi phí thời gian?',
         'Trung bình mỗi câu: Mô hình 2 ~45 ms, Mô hình 1 ~74 ms, Mô hình 3 ~144 ms, Mô hình 3 cải tiến ~255 ms, Hybrid ~550 ms.'),
    ]),
    ('I. Hạn chế và hướng phát triển', [
        ('Hạn chế chính?',
         'Tập con nhỏ (1.865 câu train), một seed, test nội bộ từ validation, có trang dùng chung giữa các tập, phân loại lỗi '
         'theo chuỗi, faithfulness chấm tự động chưa có nhãn người, Colab chỉ chạy lại suy luận chứ chưa huấn luyện lại.'),
        ('Nếu có thêm thời gian sẽ làm gì?',
         'Chấm thủ công mẫu faithfulness; thử Fusion-in-Decoder để đọc nhiều đoạn không bị cắt; huấn luyện với 1.024 token; '
         'thêm câu không có đáp án để mô hình học từ chối; chạy nhiều seed và tập holdout mới.'),
    ]),
    ('J. Câu hỏi bẫy thường gặp', [
        ('Nhóm có tự cài RAG của Lewis không?',
         'Không cài nguyên bản. Nhóm áp dụng ý tưởng truy hồi rồi sinh: bộ mã hóa và chỉ mục cố định, nối 2 đoạn vào một đầu '
         'vào cho T5. Không học đồng thời bộ truy hồi, không biên hóa theo tài liệu như bài gốc.'),
        ('Tại sao T5-base mà không dùng mô hình lớn?',
         'Phải chạy được trên GPU 6 GB và huấn luyện ba bản trong thời gian đồ án; T5 là text-to-text nên hợp sinh đáp án '
         'ngắn và dùng chung checkpoint cho Mô hình 1 và 3.'),
        ('Câu trả lời đúng EM có chắc đúng sự thật không?',
         'Không. EM chỉ so chuỗi với đáp án chuẩn; nhãn chuẩn cũng có thể sai (ví dụ Martina Hingis – nhãn Switzerland bị nghi '
         'vấn). Vì vậy nhóm đánh giá thêm mức hỗ trợ của nguồn.'),
        ('Nếu hỏi câu ngoài kho tài liệu thì sao?',
         'Hệ thống vẫn sinh một câu trả lời vì chưa có cơ chế từ chối; nguồn hiển thị kèm giúp người dùng tự kiểm tra. Đây là '
         'hướng phát triển.'),
    ]),
]

d = docx.Document()
style = d.styles['Normal']
style.font.name, style.font.size = 'Times New Roman', Pt(13)
d.add_heading('Ôn tập vấn đáp – Hệ thống hỏi đáp dùng RAG trên TriviaQA', level=0)
d.add_paragraph('Câu trả lời viết theo giọng sinh viên trình bày; số liệu khớp với báo cáo (Chương 4).')
n = 0
for section, items in QA:
    d.add_heading(section, level=1)
    for question, answer in items:
        n += 1
        q = d.add_paragraph()
        q.add_run(f'Câu {n}. {question}').bold = True
        d.add_paragraph(answer)
d.save(OUT)
print('saved', OUT, n, 'questions')
