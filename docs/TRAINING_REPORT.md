# Báo cáo phần thực hiện: Kiến trúc mô hình và Huấn luyện mạng chính sách (ResNet-16x256)

Thành viên thực hiện: Nguyễn Văn Tiến Dũng (MSSV: 20235306)
Nhóm: G14 - Lớp TTNT-172886
Vai trò: Phụ trách thiết kế kiến trúc mô hình, pipeline nạp dữ liệu huấn luyện, vòng lặp huấn luyện/đánh giá và quản lý checkpoint.

---

## 1. Chi tiết phương pháp và cấu hình huấn luyện

### 1.1. Kiến trúc mạng chính sách (ChessPolicyResNet)
Mô hình được xây dựng theo hướng kiến trúc AlphaZero-style Policy Network trong src/IT3160/models/resnet.py:

- Đầu vào: Tensor trạng thái bàn cờ đã canonical hóa kích thước 17 x 8 x 8 (12 mặt phẳng quân cờ, 4 mặt phẳng quyền nhập thành, 1 mặt phẳng ô bắt tốt qua đường).
- Khối trích xuất đặc trưng ban đầu: Conv2d(17 -> 256, kernel_size=3, padding=1, bias=False) + BatchNorm2d(256) + ReLU.
- Backbone (16 Residual Blocks): Gồm 16 khối ResBlock nối tiếp, mỗi khối duy trì 256 kênh với cấu trúc Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> cộng kết nối tắt (skip connection) -> ReLU.
- Policy Head: Lớp tích chập Conv2d(256 -> 73, kernel_size=1) chuyển 256 kênh đặc trưng thành 73 mặt phẳng hành động trên bàn cờ 8 x 8, sau đó làm phẳng thành vector 4.672 logits tương ứng toàn bộ không gian hành động.
- Tổng số tham số huấn luyện: 18.949.193 tham số (~75,8 MB ở FP32).

### 1.2. Cơ chế Legal Move Masking và hàm mất mát
- Trước khi tính phân phối xác suất và hàm mất mát, mặt nạ nước đi hợp lệ legal_mask (bool [B, 4672]) được áp dụng trực tiếp lên logits bằng masked_fill(~legal_mask, neg_inf).
- Để đảm bảo ổn định số học khi chạy Mixed Precision (FP16), giá trị che mặt nạ được tự động chọn là -1e4 cho float16 và -1e9 cho float32, tránh tràn số (overflow/NaN) trong quá trình tính softmax.
- Nhờ cơ chế này, xác suất mọi nước đi bất hợp lệ đều bằng 0 và mô hình luôn chọn nước đi hợp lệ 100%.
- Hàm mất mát: Cross-Entropy trên phân phối sau khi áp dụng legal mask (tương đương Negative Log-Likelihood - NLL):

  L_CE(s, a*) = -log pi_theta(a* | s)

### 1.3. Pipeline nạp dữ liệu HDF5 và tối ưu hóa huấn luyện
- Nạp dữ liệu (src/IT3160/models/dataset.py): Cài đặt ChessTensorDataset đọc trực tiếp các file train.h5 (1.350.000 mẫu), validation.h5 (75.000 mẫu) và test.h5 (75.000 mẫu) theo cơ chế mở file lười (lazy open) kết hợp chế độ SWMR của h5py để tiết kiệm RAM và an toàn khi chạy nhiều worker. Tensor x (uint8) được chuyển sang float32 theo từng mẫu.
- Cấu hình huấn luyện thực tế đã chạy (lưu trong checkpoint và run_train.bat):
  - Phần cứng: GPU NVIDIA RTX 3050 Ti.
  - Bộ tối ưu (Optimizer): AdamW, learning rate khởi tạo = 3e-4, weight decay = 1e-4.
  - Bộ điều chỉnh LR (Scheduler): CosineAnnealingLR với T_max = 8 epoch, eta_min = 3e-6.
  - Batch size hiệu dụng: 512 (microbatch = 128, gradient accumulation = 4 bước để phù hợp VRAM).
  - Tăng tốc và ổn định: Automatic Mixed Precision (FP16 với GradScaler) và gradient clipping (max_norm = 1.0).
  - Quản lý checkpoint và tái lập: Tự động lưu last_checkpoint.pt sau mỗi epoch (hỗ trợ tiếp tục huấn luyện bằng --resume), lưu best_model.pt theo validation loss thấp nhất và ghi toàn bộ lịch sử chỉ số ra checkpoints/history.json.

---

## 2. Chương trình đã cài đặt

| Thành phần        | Tệp nguồn                        | Chức năng chính                                                                                     |
| ----------------- | -------------------------------- | --------------------------------------------------------------------------------------------------- |
| Kiến trúc mạng    | src/IT3160/models/resnet.py      | Cài đặt ResBlock và ChessPolicyResNet (ResNet-16x256) kèm legal move masking và đếm tham số.        |
| Nạp dữ liệu       | src/IT3160/models/dataset.py     | Cài đặt ChessTensorDataset và create_dataloader đọc HDF5 (x, y, legal_mask, phase).                 |
| Chỉ số đánh giá   | src/IT3160/models/metrics.py     | Cài đặt topk_accuracy và MetricTracker thống kê NLL, Top-1/Top-3/Top-5 tổng thể và theo 3 giai đoạn.|
| Script huấn luyện | scripts/train.py                 | Vòng lặp train và validation đầy đủ (AMP, grad accumulation, clipping, cosine LR, resume, log JSON).|
| Script đánh giá   | scripts/evaluate.py              | Script độc lập tải checkpoint .pt để đánh giá trên tập validation/test và in báo cáo theo giai đoạn.|
| Script tiện ích   | run_train.bat, run_test.bat      | Script chạy nhanh huấn luyện (8 epoch) và đánh giá trên tập test (75.000 mẫu) trên Windows.         |
| Kiểm thử đơn vị   | tests/models/test_models.py      | Kiểm thử forward pass, legal mask, MetricTracker và kiểm tra dữ liệu đọc từ ChessTensorDataset.     |

---

## 3. Kết quả huấn luyện và phân tích đánh giá

### 3.1. Diễn biến huấn luyện qua 8 epoch
Quá trình huấn luyện hoàn tất 8 epoch trên 1.350.000 mẫu train (450.000 mẫu mỗi giai đoạn) và đánh giá sau mỗi epoch trên 75.000 mẫu validation (25.000 mẫu mỗi giai đoạn). Tổng thời gian huấn luyện khoảng 4 giờ 54 phút (trung bình 36,8 phút/epoch).

| Epoch    | LR      | Train Loss | Train Top-1 | Train Top-3 | Train Top-5 | Val Loss (NLL) | Val Top-1 | Val Top-3 | Val Top-5 | Thời gian |
| -------- | ------- | ---------- | ----------- | ----------- | ----------- | -------------- | --------- | --------- | --------- | --------- |
| 1        | 3,00e-4 | 2,1931     | 34,97%      | 60,65%      | 72,54%      | 2,0085         | 38,81%    | 65,79%    | 77,76%    | 41,3 phút |
| 2        | 2,89e-4 | 1,8961     | 41,54%      | 69,17%      | 80,63%      | 1,8848         | 41,74%    | 69,49%    | 80,76%    | 41,1 phút |
| 3        | 2,57e-4 | 1,7416     | 45,35%      | 73,36%      | 84,24%      | 1,8136         | 43,23%    | 71,61%    | 82,71%    | 41,1 phút |
| 4        | 2,08e-4 | 1,6008     | 49,11%      | 76,98%      | 87,09%      | 1,7897         | 44,23%    | 72,53%    | 83,48%    | 38,7 phút |
| 5 (Best) | 1,52e-4 | 1,4408     | 53,80%      | 80,78%      | 89,83%      | 1,7857         | 44,63%    | 73,05%    | 84,04%    | 34,5 phút |
| 6        | 9,47e-5 | 1,2467     | 59,74%      | 84,92%      | 92,52%      | 1,8553         | 44,42%    | 73,03%    | 83,95%    | 32,6 phút |
| 7        | 4,65e-5 | 1,0360     | 66,59%      | 88,80%      | 94,81%      | 1,9807         | 43,81%    | 72,38%    | 83,41%    | 32,5 phút |
| 8        | 1,43e-5 | 0,8697     | 72,28%      | 91,44%      | 96,22%      | 2,1334         | 43,32%    | 71,75%    | 83,09%    | 32,5 phút |

### 3.2. Kết quả chi tiết theo giai đoạn tại checkpoint tốt nhất (Epoch 5)
Checkpoint checkpoints/best_model.pt được chọn tự động tại Epoch 5 (đạt cả Validation Loss thấp nhất và Validation Top-1/Top-3/Top-5 cao nhất):

| Giai đoạn (Validation Set) | Số mẫu | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy |
| -------------------------- | ------ | -------------- | -------------- | -------------- |
| Khai cuộc (Opening)        | 25.000 | 48,02%         | 77,18%         | 87,79%         |
| Trung cuộc (Middlegame)    | 25.000 | 40,05%         | 67,48%         | 78,85%         |
| Tàn cuộc (Endgame)         | 25.000 | 45,82%         | 74,50%         | 85,49%         |
| Tổng thể (Overall)         | 75.000 | 44,63%         | 73,05%         | 84,04%         |

Validation NLL tổng thể tại Epoch 5: 1,7857.
Tỷ lệ nước đi hợp lệ: 100% nhờ cơ chế legal move masking.

### 3.3. Nhận xét và phân tích
1. Khả năng học chính sách:
   Không sử dụng cây tìm kiếm (chỉ suy luận 1 lượt qua mạng), mô hình ResNet-16x256 dự đoán khớp chính xác nước đi thực tế của kỳ thủ mạnh đạt 44,63% ở Top-1, 73,05% ở Top-3 và 84,04% ở Top-5 trên 75.000 thế cờ validation chưa từng xuất hiện trong quá trình huấn luyện.

2. Xu hướng hội tụ và hiện tượng overfitting:
   - Từ Epoch 1 đến Epoch 5, mô hình học tốt và khái quát hóa ổn định: Validation NLL giảm từ 2,0085 xuống 1,7857; Validation Top-1 tăng đều từ 38,81% lên 44,63%.
   - Từ Epoch 6 đến Epoch 8, hiện tượng overfitting xuất hiện rõ: Train Loss giảm mạnh từ 1,2467 xuống 0,8697 (Train Top-1 tăng lên 72,28%), nhưng Validation Loss tăng ngược trở lại từ 1,8553 lên 2,1334 và Validation Top-1 giảm còn 43,32%.
   - Cơ chế lưu checkpoint tự động theo Validation Loss thấp nhất đã chọn đúng mô hình tại Epoch 5, tránh đưa phiên bản bị quá khớp sang giai đoạn đánh giá cuối.

3. Sự khác biệt giữa các giai đoạn ván cờ:
   - Khai cuộc (Opening) đạt độ chính xác cao nhất (48,02% Top-1; 87,79% Top-5) do các thế cờ khai cuộc có cấu trúc lặp lại cao theo lý thuyết khai cuộc.
   - Tàn cuộc (Endgame) đứng thứ hai (45,82% Top-1; 85,49% Top-5) vì số quân còn lại ít, không gian nước đi hợp lý hẹp hơn và nhiều nước đi mang tính nguyên tắc hoặc bắt buộc.
   - Trung cuộc (Middlegame) có độ chính xác thấp nhất (40,05% Top-1; 78,85% Top-5) do tính phức tạp chiến thuật cao, thường tồn tại nhiều phương án hợp lý tương đương nhau mà một mạng chính sách suy luận 1 bước khó phân định tuyệt đối.

---

## 4. Tổng kết khối lượng công việc đã hoàn thành

- Cài đặt hoàn chỉnh kiến trúc mạng chính sách ResNet-16x256 (18.949.193 tham số) cùng cơ chế legal move masking an toàn cho cả FP16 và FP32.
- Xây dựng pipeline nạp dữ liệu HDF5 tiết kiệm bộ nhớ và bộ theo dõi chỉ số MetricTracker tách riêng theo từng giai đoạn ván cờ.
- Huấn luyện thành công mô hình trong 8 epoch trên 1.350.000 mẫu với GPU RTX 3050 Ti (sử dụng AMP và gradient accumulation), bàn giao checkpoint tốt nhất (checkpoints/best_model.pt tại Epoch 5, Val NLL = 1,7857, Val Top-1 = 44,63%) cùng đầy đủ log huấn luyện cho phần đánh giá.
- Xây dựng script đánh giá độc lập (scripts/evaluate.py), script chạy nhanh (.bat) và bộ kiểm thử đơn vị (tests/models/test_models.py).
