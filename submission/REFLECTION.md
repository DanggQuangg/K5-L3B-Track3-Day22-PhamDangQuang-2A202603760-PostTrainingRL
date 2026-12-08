# Phản tư Day 22

## 1 · Zero-std và gradient

Với p̂=0,95, G=8: P(zero-std)=0,95⁸+0,05⁸=0.663420431328, khoảng 66,342%. Giả định 8 lần sinh độc lập cùng xác suất đúng và reward nhị phân. Khi cả nhóm cùng reward, advantage bằng 0; với beta=0, phần policy gradient của nhóm bằng 0. Format/phạt độ dài có thể tạo chênh lệch reward ngay cả khi correctness giống nhau. Dự đoán calibration thực tế GRPO=0.42274596, DAPO=0.02772162 (`results/calibration.json`, trung bình trên 240 ID/profile).

Đối chiếu log GPU (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/own/manifest.json`): ở `first5`, GRPO có `frac_reward_zero_std=0.35` (gần dự đoán 0,4227) và DAPO là `0.025` (gần dự đoán 0,0277); cuối train (`last5`), cả hai model đều đạt `correctness=1.0` nên `frac_reward_zero_std` tiến về `1.0`. Với DAPO, Dynamic Sampling giữ 48 nhóm có tín hiệu, bù 72 nhóm và bỏ 171 nhóm trên tổng 291 nhóm sinh ra.

## 2 · Format và tính đúng

Tách format_rate=P(đạt C1) và conditional accuracy=P(đúng | đạt C1). Correctness C1 gộp cả format và giá trị nên pass@1 tăng có thể chỉ do format. Để kiểm tra số học riêng hơn, cần giữ cùng tập prompt/mẫu và phân tích lỗi giá trị; conditional accuracy còn chịu ảnh hưởng việc thành phần mẫu đạt format thay đổi.

Conditional accuracy GPU: trên dev (`results/own/dev.jsonl`, n=640 mẫu thường/checkpoint), `base` có `format_rate=0.9922`, `P(đúng | đạt C1)=0.5591`; `grpo` tăng lên `0.9984` và `0.9906`; `dapo` đạt `1.0000` và `1.0000`. Trên held-out (`results/own/heldout.jsonl`, n=800 mẫu thường/checkpoint), `base` có `format_rate=0.9950`, `P(đúng | đạt C1)=0.5352`; `grpo` đạt `0.9988` và `0.9750`; `dapo` đạt `1.0000` và `0.9800` (cải thiện đến từ độ đúng số học chứ không chỉ format).

## 3 · pass@1 và pass@4

pass@1 đo xác suất đúng của một mẫu; pass@4 đo khả năng tìm được ít nhất một mẫu đúng khi lấy bốn. Một model có ít bài đúng gần như chắc chắn nhưng nhiều bài không bao giờ đúng có thể thắng pass@1, trong khi model phân bố xác suất đúng rộng hơn qua các bài thắng pass@4. Entropy cao có thể hỗ trợ đa dạng nhưng không bảo đảm đa dạng hữu ích hoặc tính đúng. Bảng checkpoint và entropy trong REPORT mục 3–4 là bằng chứng cần đối chiếu, không đủ để suy ra quan hệ nhân quả.

## 4 · CI và cỡ mẫu

CI GPU trên held-out (`results/metrics.json: comparisons`): `dapo_minus_base` có `Δpass@1=+0.4475` (`[+0.4100, +0.4863]`) và `grpo_minus_base` có `Δpass@1=+0.4413` (`[+0.4013, +0.4788]`), cho thấy lợi ích rõ rệt so với base. Tuy nhiên `dapo_minus_grpo` chỉ là `+0.00625` với CI95% `[-0.0100, +0.0200]` cắt qua 0 trên 200 bài held-out (nửa độ rộng ~1,5 điểm phần trăm nhờ thiết kế ghép cặp).

Với 200 bài độc lập, một tỷ lệ Bernoulli p có SE≈sqrt(p(1−p)/200), tối đa 0,03536 (3,54 điểm phần trăm) tại p=0,5. Chênh lệch hai tỷ lệ độc lập cùng 200 bài có SE tối đa 0,05. Trong thiết kế ghép cặp phải dùng SE=s_d/sqrt(200), d là chênh lệch theo ID; không cộng hai phương sai như dữ liệu độc lập. pass@1 từ 4 mẫu/ID cũng không phải đúng một Bernoulli/ID.

Nếu muốn nửa độ rộng CI95% của chênh lệch là 0,03, cần n≈(1,96*s_d/0,03)²; giả sử hai Bernoulli độc lập p=0,5 thì s_d²=0,5, n≈2.135 bài mỗi model. Nếu muốn phát hiện chênh lệch 0,03 với power 80%, kiểm định hai phía alpha=0,05: n≈((1,96+0,84)*s_d/0,03)², khoảng 4.356 bài với giả định trên. Cần ước lượng s_d từ pilot dev, giữ ghép cặp/phân tầng và xác định rõ mục tiêu CI hay power trước khi thu dữ liệu.

## 5 · Giới hạn so sánh và đối chứng

Chỉ kết luận về toàn bộ cấu hình GRPO/DAPO trong miền đánh giá này. Dữ liệu, loss, clip, mask, reward và sampling cùng đổi nên chưa xác định thành phần gây khác biệt. Đối chứng kế tiếp trên dev: cùng ID, seed, model ban đầu, prompt, decoding, ngân sách update và token sinh; lần lượt đổi Clip-Higher, token loss, phạt độ dài, mask và sampling. Lặp nhiều seed, ghi nhóm bị bỏ/bù và chi phí GPU. Không dùng held-out để chọn biến thể tiếp theo.

## 6 · Cảnh báo verifier yếu

Cảnh báo khi reward train tăng nhưng correctness C1 không tăng, weak−C1 inflation/FPR tăng, hoặc xuất hiện đáp án cuối sai dạng, lặp nhãn, chữ số trong mã phiếu. Bank cố định có weak FPR=25/40=0,625, strict=0/40 (`data/hack_bank.jsonl`, REPORT mục 5). Reward train tối ưu theo verifier có thể phản ánh khai thác lỗ hổng; cần đối chiếu C1, negative/positive regression, raw completion và đánh giá dev độc lập. Không thể dùng bank này chứng minh FPR ngoài miền bằng 0.

## 7 · Chọn RLVR, SFT hay DPO

RLVR phù hợp khi có reward tự động kiểm chứng đáng tin và đủ biến thiên giữa các mẫu: bài số học với đáp án chuẩn hoặc sinh code có test. SFT phù hợp khi thu được lời giải/đầu ra mẫu chất lượng, ví dụ chuẩn hóa biểu mẫu hoặc quy trình trả lời có chuyên gia làm mẫu. DPO phù hợp khi dễ thu cặp câu trả lời được ưa thích hơn là chấm đúng tuyệt đối, ví dụ văn phong trợ lý hoặc chất lượng tóm tắt. Chọn theo tín hiệu có thể thu và kiểm tra độ tin cậy của tín hiệu; với tác vụ chủ quan, không ép một verifier số học. Slide 92 không có trong repo nên phần này giải thích theo câu hỏi, chưa đối chiếu trực tiếp nội dung slide.

## Khai báo AI

Dùng OpenAI Codex và Google Antigravity để đọc tài liệu, triển khai tám module và test regression, xây dựng notebook Colab (`submission/stretch/03_colab_full_checkpoints_and_bonus.ipynb`), cài đặt bonus S3/S4 và script phân tích S1/S2 (`submission/stretch/`), thực thi kiểm tra/đánh giá trên GPU T4 và CPU, phân tích bằng chứng và hoàn thiện REPORT/REFLECTION. Kiểm lại bằng test công khai, hash dữ liệu/frozen, `check-run`, `trace`, `check CP4/CP5 --with-own`, `evaluate.py` và `submit-check`; mọi số liệu đều trích trực tiếp từ tệp kết quả được chỉ rõ. Học viên đã đọc, kiểm tra và chịu trách nhiệm giải thích mọi phần khi nộp bài.
