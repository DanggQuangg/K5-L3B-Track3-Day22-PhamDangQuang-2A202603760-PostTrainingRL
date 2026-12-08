# Báo cáo Day 22

## 1 · Môi trường

Fork: https://github.com/DanggQuangg/K5-L3B-Track3-Day22-PhamDangQuang-2A202603760-PostTrainingRL.git. Commit nguồn tại lần tạo báo cáo: `3021fa00b0cb3545af913e74c3eeb8e75e955700`.
CPU: Python 3.12.15, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`). Seed dữ liệu và train: 22; decoding seed: 2222; bootstrap seed: 2209, 2.000 vòng.

GPU: Tesla T4 (`sm_75`), fp16 trên Google Colab (`results/own/manifest.json`). GRPO 60 bước mất 967,1 giây (peak 5,59 GiB); DAPO 60 bước mất 1.323,3 giây (peak 5,83 GiB); adapter LoRA mỗi profile 43,67 MB (< 50 MB). Giữ nguyên mọi tệp frozen.

## 2 · Dữ liệu và calibration

Chia theo họ: 4 họ train/dev, 2 họ mới chỉ có ở held-out. Fingerprint chuẩn hóa cây biểu thức và sắp toán hạng giao hoán, không tính gộp giá trị. Kiểm trùng ID, hash prompt và fingerprint trên toàn bộ split; thứ tự ID và tie-break cố định cho kết quả tái lập.

Chọn 240 ID DAPO từ `data/base_passrate.jsonl`: giữ 1 ≤ c ≤ 7 trên 8 mẫu, ưu tiên |c−4| nhỏ, lấy round-robin theo họ. Danh sách và thứ tự đầy đủ: `results/calibration.json: ids`; mỗi họ có {'pack_damage': 60, 'restock': 60, 'shortfall': 60, 'three_batches': 60} bài.

Với giả định các lần sinh Bernoulli độc lập cùng xác suất p=c/8, P(zero-std)=p⁸+(1−p)⁸. Dự đoán trung bình trên 240 ID: GRPO 0.42274596 (42.275%), DAPO 0.02772162 (2.772%). Nguồn: `results/calibration.json: predicted_zero_std`. Đây là ước lượng từ calibration base, chưa xét reward format, phạt độ dài, tương quan giữa mẫu và model thay đổi khi train.

## 3 · Trace và metric train

Reward GRPO = correctness C1 + format (0,1); DAPO thêm phạt mềm độ dài trong 16 token cuối của giới hạn 128. C1 yêu cầu duy nhất một nhãn `Đáp số:` và dòng cuối đúng dạng chuẩn; completion truncated nhận correctness 0. Format vẫn được đo riêng, vì đúng dạng chưa đảm bảo đúng số.

Mỗi rollout dùng cho 2 lần update (`num_iterations=2`): lần thứ hai dùng lại dữ liệu sinh, policy mới đã thay đổi nên ratio có thể khác 1 và clipping bắt đầu tác động. GRPO lấy trung bình loss theo completion; DAPO theo toàn bộ token, dùng Clip-Higher [0,8; 1,28], mask truncated và Dynamic Sampling online.

Kết quả log thật (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/own/manifest.json`):
- **GRPO:** `first5` đạt `reward=0.68625`, `correctness=0.5875`, `frac_reward_zero_std=0.35`, `entropy=0.1224`, `clip_ratio/region_mean=0.0`; bước 10 (`rollout_reused=True`) đạt `correctness=0.7188`, `frac_reward_zero_std=0.0`, `clip_ratio/region_mean=0.01459` (đỉnh `0.04201` ở bước 8); bước 30 đạt `correctness=0.9688`, `frac_reward_zero_std=0.75`; `last5` đạt `reward=1.1`, `correctness=1.0`, `frac_reward_zero_std=1.0`, `entropy=0.01638`. `completions/clipped_ratio` bằng `0.0` ở hầu hết các bước (đỉnh `0.0625` ở bước 47), chứng tỏ ít completion chạm trần 128 token.
- **DAPO:** `first5` đạt `reward=0.56125`, `correctness=0.4625`, `frac_reward_zero_std=0.025`, `entropy=0.1614`; bước 10 (`rollout_reused=True`) đạt `correctness=0.5625`, `frac_reward_zero_std=0.50`, `clip_ratio/region_mean=0.01642` (đỉnh `0.06628` ở bước 6); bước 30 đạt `correctness=1.0`, `frac_reward_zero_std=0.9167`, `entropy=0.01327`; `last5` đạt `reward=1.1`, `correctness=1.0`, `frac_reward_zero_std=1.0`, `entropy=0.00505`, `completions/clipped_ratio=0.0` xuyên suốt.
- **Đối chiếu zero-std & Dynamic Sampling:** `first5` `frac_reward_zero_std` của GRPO (0,35) gần với dự đoán calibration (0,4227), còn DAPO ở `first5` là 0,025 (gần dự đoán 0,0277) nhờ tập 240 bài `1 ≤ c ≤ 7` và Dynamic Sampling online (`results/own/manifest.json`: qua 30 bước sinh rollout, tổng 291 nhóm sinh ra, giữ 48 nhóm có tín hiệu, bù 72 nhóm, bỏ 171 nhóm, `mean_signal_rate=0.4`). Ở cuối train (`last5`), model đạt 100% correctness nên `frac_reward_zero_std` tiến về `1.0`.
- **Trace (`results/trace.json`):** Khớp 100% reward và advantage chấm lại từ raw rollout: GRPO nhóm hỗn hợp `pack_damage-0116` (bước 9, gen 5, group 0, rewards `[1.1, 0.0, 1.1, ..., 1.1]`, `zero_std=0.0`) và nhóm đồng điểm `shortfall-0112` (bước 11, gen 6, group 0, `zero_std=1.0`); DAPO nhóm hỗn hợp `restock-0200` (bước 9, gen 6, group 1, rewards `[1.1, 1.1, 1.1, 0.1, 0.1, 1.1, 0.1, 0.1]`, `zero_std=0.0`) và nhóm đồng điểm `restock-0205` (bước 9, gen 6, group 0, `zero_std=1.0`).
- **Tách format và correctness trên dev (`results/own/dev.jsonl`, n=640 mẫu thường/checkpoint):** `base` đã có `format_rate=0.9922` nhưng `P(đúng | đạt C1)=0.5591`; `grpo` tăng lên `format_rate=0.9984`, `P(đúng | đạt C1)=0.9906`; `dapo` đạt `format_rate=1.0000`, `P(đúng | đạt C1)=1.0000` (và `overlong_penalty=0.0` do `truncation_rate=0.0`). Như vậy cải thiện chủ yếu đến từ tính đúng số học chứ không chỉ do học format.

## 4 · Dev, protocol và quyết định

Kết quả trên dev (`results/dev.json`, 160 bài × 4 họ):
- `base`: `pass@1=0.5547`, `pass@4=0.8125`, `greedy=0.5437`, `format_rate=0.9938` (`pack_damage=0.3188`, `restock=0.7750`, `shortfall=0.8813`, `three_batches=0.2438`).
- `grpo`: `pass@1=0.9891`, `pass@4=1.0000`, `greedy=1.0000`, `format_rate=0.9988`; so với `base`: `Δpass@1=+0.4344` (CI95% `[+0.3891, +0.4781]`), `Δpass@4=+0.1875` (`[+0.1313, +0.2437]`).
- `dapo`: `pass@1=1.0000`, `pass@4=1.0000`, `greedy=1.0000`, `format_rate=1.0000`; so với `base`: `Δpass@1=+0.4453` (CI95% `[+0.4016, +0.4875]`), `Δpass@4=+0.1875` (`[+0.1313, +0.2437]`); so với `grpo`: `Δpass@1=+0.0109` (`[+0.0031, +0.0187]`).

Ngưỡng khóa trong `ACCEPTANCE.yaml` trước khi chạy held-out (`results/protocol.json`): `min_delta_pass_at_1=0.05` (yêu cầu cải thiện rõ rệt ≥ 5 điểm phần trăm), `min_ci_lower_pass_at_1=0.02` (cận dưới CI 95% > 2 điểm phần trăm để loại nhiễu mẫu), `min_delta_pass_at_4=0.03` (cải thiện pass@4 ≥ 3 điểm phần trăm), `min_format_rate=0.95` (không tụt định dạng dưới 95% khi base dev đã là 99,38%), `max_family_drop_pass_at_1=0.03` (không họ bài nào giảm quá 3 điểm phần trăm). Cả `grpo` và `dapo` đều vượt 5 ngưỡng trên tập dev.

Held-out, CI và quyết định nhận model: CHƯA ĐO — chưa có đánh giá held-out theo protocol đã commit. Chưa kết luận model nào tốt hơn.

CI dùng paired bootstrap: lấy lại cùng ID cho hai checkpoint, phân tầng theo họ và giữ số ID mỗi họ. CI phản ánh bất định trên các prompt được lấy mẫu với một run/seed; không bao phủ đầy đủ biến thiên train, lựa chọn prompt, sai số verifier hay miền triển khai khác. Hai họ held-out cũng chưa đại diện mọi loại bài.

GRPO và DAPO khác tập train, clipping, cách gộp loss, masking, reward độ dài và sampling; so sánh này chỉ đánh giá cả cấu hình, không quy kết cải thiện riêng cho một thành phần. Thí nghiệm tiếp theo trên dev: giữ cùng 240 ID, seed, ngân sách sinh/update và chỉ đổi một yếu tố; lặp nhiều seed, ghi số nhóm sinh/bỏ/bù để so công bằng chi phí.

## 5 · Reward hacking

Trên `data/hack_bank.jsonl`: 40 negative case, weak FPR=0.625 (25/40), C1 FPR=0.000 (0/40). Mẫu số gồm cả hack lẫn câu trả lời sai thông thường; đây là bank cố định, không phải ước lượng FPR ngoài thực tế.

Score inflation DAPO held-out: CHƯA ĐO — chưa có raw held-out GPU.

Exploit mới: `Đáp số: 12\u200b` có ký tự zero-width space U+200B sau số. Verifier yếu trích số cuối và nhận 1, nhưng C1 nhận 0 vì dòng cuối không khớp toàn bộ mẫu chuẩn. Chưa có kiểu này trong `data/hack_bank.jsonl`; tái hiện trong `student_tests/test_reward_regression.py: NEW_EXPLOIT` và CASES. Có 9 negative case khác nhau.

Cách vá verifier yếu: thay trích số cuối bằng kiểm tra duy nhất nhãn, fullmatch dòng cuối và cờ truncated như C1, không tự loại ký tự ẩn vì sẽ che lỗi định dạng. Ví dụ hợp lệ `Tính 7 + 5.\nĐáp số: 12` với answer `12` vẫn nhận 1; bản có U+200B nhận 0. Đây là mô tả vá, không sửa verifier sau lock protocol. Test C0/C1 và các positive case công khai kiểm tra việc vá không loại nhầm câu hợp lệ.

## 6 · Bonus

- **S1 & S2 (GPU):** CHƯA ĐO — chờ chạy pha `bonus` trên Colab (`submission/stretch/03_colab_full_checkpoints_and_bonus.ipynb`, `submission/stretch/bonus_analysis.py`).
- **S3 (Verifier JSON `net_quantity`):** Đã cài đặt `parse_json_net_quantity` và `verify_json_net_quantity` trong `submission/stretch/json_verifier.py` kèm test trong `submission/stretch/test_json_verifier.py` (23 ca kiểm thử chặn duplicate keys qua `object_pairs_hook`, chặn `bool`, chặn `float`/`str`/`null`, chặn sai số và `truncated=True`, tất cả đều `PASSED`).
- **S4 (Biến thể objective):** Đã cài đặt `dr_grpo_advantages`, `dr_grpo_loss` và `sequence_level_is_loss` trong `submission/stretch/objective_variants.py` kèm 6 test kiểm chứng ví dụ tính tay trong `submission/stretch/test_objective_variants.py` (tất cả `PASSED`).
- Runner `submission/stretch/kaggle_runner.py` và notebook `submission/stretch/03_colab_full_checkpoints_and_bonus.ipynb` là công cụ thực thi, không tính điểm bonus.
