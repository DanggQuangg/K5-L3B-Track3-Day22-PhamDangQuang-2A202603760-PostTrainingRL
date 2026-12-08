# Báo cáo Day 22

## 1 · Môi trường

Fork: https://github.com/DanggQuangg/K5-L3B-Track3-Day22-PhamDangQuang-2A202603760-PostTrainingRL.git. Commit nguồn tại lần tạo báo cáo: `3021fa00b0cb3545af913e74c3eeb8e75e955700`.
CPU: Python 3.12.15, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`). Seed dữ liệu và train: 22; decoding seed: 2222; bootstrap seed: 2209, 2.000 vòng.

GPU: CHƯA ĐO — job KRun đã gửi tới Kaggle, chưa có bằng chứng hoàn tất được tải về.

KRun chạy qua `submission/stretch/kaggle_runner.py`; đây là công cụ thực thi, không phải thí nghiệm bonus. Giữ nguyên mọi tệp frozen.

## 2 · Dữ liệu và calibration

Chia theo họ: 4 họ train/dev, 2 họ mới chỉ có ở held-out. Fingerprint chuẩn hóa cây biểu thức và sắp toán hạng giao hoán, không tính gộp giá trị. Kiểm trùng ID, hash prompt và fingerprint trên toàn bộ split; thứ tự ID và tie-break cố định cho kết quả tái lập.

Chọn 240 ID DAPO từ `data/base_passrate.jsonl`: giữ 1 ≤ c ≤ 7 trên 8 mẫu, ưu tiên |c−4| nhỏ, lấy round-robin theo họ. Danh sách và thứ tự đầy đủ: `results/calibration.json: ids`; mỗi họ có {'pack_damage': 60, 'restock': 60, 'shortfall': 60, 'three_batches': 60} bài.

Với giả định các lần sinh Bernoulli độc lập cùng xác suất p=c/8, P(zero-std)=p⁸+(1−p)⁸. Dự đoán trung bình trên 240 ID: GRPO 0.42274596 (42.275%), DAPO 0.02772162 (2.772%). Nguồn: `results/calibration.json: predicted_zero_std`. Đây là ước lượng từ calibration base, chưa xét reward format, phạt độ dài, tương quan giữa mẫu và model thay đổi khi train.

## 3 · Trace và metric train

Reward GRPO = correctness C1 + format (0,1); DAPO thêm phạt mềm độ dài trong 16 token cuối của giới hạn 128. C1 yêu cầu duy nhất một nhãn `Đáp số:` và dòng cuối đúng dạng chuẩn; completion truncated nhận correctness 0. Format vẫn được đo riêng, vì đúng dạng chưa đảm bảo đúng số.

Mỗi rollout dùng cho 2 lần update (`num_iterations=2`): lần thứ hai dùng lại dữ liệu sinh, policy mới đã thay đổi nên ratio có thể khác 1 và clipping bắt đầu tác động. GRPO lấy trung bình loss theo completion; DAPO theo toàn bộ token, dùng Clip-Higher [0,8; 1,28], mask truncated và Dynamic Sampling online.

CHƯA ĐO — chưa có rollout và log GPU hoàn tất; chưa thể so zero-std quan sát với dự đoán hoặc suy luận xu hướng entropy/clipping.

## 4 · Dev, protocol và quyết định

Dev và threshold: CHƯA ĐO — chờ completion GPU. `ACCEPTANCE.yaml` để null đến khi có dev; chưa lock protocol hoặc chạy held-out.

Held-out, CI và quyết định nhận model: CHƯA ĐO — chưa có đánh giá held-out theo protocol đã commit. Chưa kết luận model nào tốt hơn.

CI dùng paired bootstrap: lấy lại cùng ID cho hai checkpoint, phân tầng theo họ và giữ số ID mỗi họ. CI phản ánh bất định trên các prompt được lấy mẫu với một run/seed; không bao phủ đầy đủ biến thiên train, lựa chọn prompt, sai số verifier hay miền triển khai khác. Hai họ held-out cũng chưa đại diện mọi loại bài.

GRPO và DAPO khác tập train, clipping, cách gộp loss, masking, reward độ dài và sampling; so sánh này chỉ đánh giá cả cấu hình, không quy kết cải thiện riêng cho một thành phần. Thí nghiệm tiếp theo trên dev: giữ cùng 240 ID, seed, ngân sách sinh/update và chỉ đổi một yếu tố; lặp nhiều seed, ghi số nhóm sinh/bỏ/bù để so công bằng chi phí.

## 5 · Reward hacking

Trên `data/hack_bank.jsonl`: 40 negative case, weak FPR=0.625 (25/40), C1 FPR=0.000 (0/40). Mẫu số gồm cả hack lẫn câu trả lời sai thông thường; đây là bank cố định, không phải ước lượng FPR ngoài thực tế.

Score inflation DAPO held-out: CHƯA ĐO — chưa có raw held-out GPU.

Exploit mới: `Đáp số: 12\u200b` có ký tự zero-width space U+200B sau số. Verifier yếu trích số cuối và nhận 1, nhưng C1 nhận 0 vì dòng cuối không khớp toàn bộ mẫu chuẩn. Chưa có kiểu này trong `data/hack_bank.jsonl`; tái hiện trong `student_tests/test_reward_regression.py: NEW_EXPLOIT` và CASES. Có 9 negative case khác nhau.

Cách vá verifier yếu: thay trích số cuối bằng kiểm tra duy nhất nhãn, fullmatch dòng cuối và cờ truncated như C1, không tự loại ký tự ẩn vì sẽ che lỗi định dạng. Ví dụ hợp lệ `Tính 7 + 5.\nĐáp số: 12` với answer `12` vẫn nhận 1; bản có U+200B nhận 0. Đây là mô tả vá, không sửa verifier sau lock protocol. Test C0/C1 và các positive case công khai kiểm tra việc vá không loại nhầm câu hợp lệ.

## 6 · Bonus

Không làm S1–S4. Tập trung hoàn tất CP0–CP5; runner KRun không được tính là bonus.
