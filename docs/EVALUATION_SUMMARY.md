# Tóm tắt phần Evaluation

> Nhóm G14 · IT3160 · Phụ trách: Nguyễn Đức Huân · Cập nhật 14/11/2026
> Code: `src/IT3160/evaluation/` · Script: `scripts/{export_meta, evaluate, compare, play_match}.py`
> Bản dễ hiểu để trình bày cho người không chuyên: [EVAL_OVERVIEW.md](EVAL_OVERVIEW.md)

## 1. Phần evaluation làm gì?

Phần này trả lời câu hỏi chính của proposal: **model có dự đoán đúng nước người chơi mạnh đã đi
trên các ván chưa từng thấy không, và kết quả khác nhau thế nào giữa khai cuộc, trung cuộc, tàn cuộc.**
Việc đánh giá gồm hai cách bổ trợ nhau:

| Cách | Câu hỏi trả lời | Đầu vào | Đầu ra |
| --- | --- | --- | --- |
| **Offline** (trên tập test) | Model dự đoán nước đi tốt đến đâu? | `test.h5` (75.000 thế cờ, 25k mỗi phase) | Metric, khoảng tin cậy, lát cắt, so sánh model |
| **Đấu cờ** (arena) | Model chơi thực tế ra sao? | Hai người chơi + bộ khai cuộc | Thắng/hòa/thua, Elo, PGN |

Cả hai đều chạy được trên CPU máy laptop: evaluate 75k mẫu mất khoảng 6 phút, một trận 50 ván mất dưới 1 phút.

## 2. Sơ đồ hoạt động

### 2.1. Bản dễ hiểu (dùng khi trình bày, kể cả với người không chuyên)

![Quy trình đánh giá AI cờ vua](images/evaluation_simple.png)

Có thể hiểu như **cho AI làm hai bài thi**: bài 1 là đoán nước đi trên 75.000 thế cờ mà AI chưa từng
thấy, rồi chấm điểm và so với người đoán bừa; bài 2 là cho AI đánh cờ thật với các đối thủ một cách
công bằng. Kết quả hai bài thi cho biết AI giỏi và yếu ở giai đoạn nào của ván cờ.
Mã nguồn sơ đồ: [`images/evaluation_simple.mmd`](images/evaluation_simple.mmd).

### 2.2. Bản kỹ thuật (luồng dữ liệu giữa các script)

```mermaid
flowchart TD
    subgraph SRC["Nguồn dữ liệu & model"]
        H5[("test.h5<br/>x · y · legal_mask · phase")]
        HF[("Processed shards<br/>trên Hugging Face")]
        CK[["best_model.pt<br/>(train trên GPU)"]]
        TR[("train.h5")]
    end

    H5 --> META["<b>export_meta.py</b><br/>ghép FEN, nước đi, ply, Elo, game_id<br/>kiểm tra khớp nhãn từng hàng"]
    HF --> META
    META --> MP[("test_meta.parquet")]

    subgraph POL["Policy được đánh giá"]
        M["Model ResNet<br/>(tự suy kiến trúc từ checkpoint)"]
        PR["Baseline prior<br/>(tần suất nước đi theo phase)"]
        RD["Baseline random<br/>(tính bằng công thức)"]
    end
    CK --> M
    TR --> PR

    M --> INF
    PR --> INF
    H5 --> INF["<b>evaluate_full.py</b> · bước 1: inference<br/>chạy model MỘT lần, mask nước bất hợp lệ"]
    INF --> PRED[("predictions.parquet<br/>xác suất & hạng nước thật,<br/>top-5, entropy… cho từng mẫu")]

    PRED --> ANA["<b>evaluate_full.py</b> · bước 2: phân tích<br/>metric tổng & theo phase · CI bootstrap theo ván<br/>độ hiệu chuẩn · lát cắt · ví dụ sai"]
    MP --> ANA
    RD --> MET
    ANA --> MET[["metrics.json / metrics.md"]]

    PRED --> CMP["<b>compare.py</b><br/>so với model mốc:<br/>ΔTop-1, ΔNLL + CI, McNemar"]
    MP --> CMP
    CMP --> CR[["comparison.md / .json"]]

    CK --> ARENA
    MP --> OPEN["Bộ khai cuộc<br/>vị trí ply 8–12 từ ván test"]
    OPEN --> ARENA["<b>play_match.py</b><br/>mỗi khai cuộc 2 ván đổi màu<br/>model · random · greedy"]
    ARENA --> MR[["summary.json · games.pgn<br/>W/D/L, Elo + CI"]]

    MET --> REP(("Báo cáo<br/>cuối kỳ"))
    CR --> REP
    MR --> REP
```

## 3. Các thành phần

| Module | Vai trò |
| --- | --- |
| `meta.py` | Ghép metadata từng hàng của file HDF5 (đọc đúng các shard và commit HF mà file đã ghi lại, kiểm tra checksum và nhãn) |
| `checkpoint.py` | Load checkpoint, tự suy số block/kênh nên dùng được cho mọi ablation |
| `inference.py` | Chạy policy trên HDF5 theo khối liên tiếp, ghi kết quả từng mẫu |
| `metrics.py` | NLL, Top-1/3/5, hạng trung bình, MRR, entropy, ECE, tỷ lệ argmax bất hợp lệ khi bỏ mask |
| `baselines.py` | Random hợp lệ (công thức chính xác), prior theo tần suất nước đi ở tập train |
| `significance.py` | CI 95% bootstrap theo ván, chênh lệch có cặp, kiểm định McNemar |
| `slices.py` | Kết quả theo số nước hợp lệ, loại nước, quân đi, nước chiếu, ply, Elo; ví dụ sai nhất |
| `agent.py` / `arena.py` | Chọn nước từ model; tổ chức trận đấu, thống kê và xuất PGN |
| `runner.py` / `report.py` | Gộp các bước và xuất bảng Markdown |

## 4. Key points

1. **Chạy model một lần, phân tích nhiều lần.** Kết quả từng mẫu được lưu lại, nên mọi phân tích và so sánh sau đó không cần chạy lại model.
2. **Luôn có mốc so sánh.** Mọi con số của model được đặt cạnh baseline random và prior, tính riêng cho từng phase, vì độ khó mỗi phase khác nhau (tàn cuộc có ít nước hợp lệ hơn nên dễ đoán hơn).
3. **Có ý nghĩa thống kê.** Mỗi chỉ số đi kèm khoảng tin cậy 95%, lấy mẫu lại **theo ván** vì các thế cờ cùng ván có tương quan (cần chạy với `--meta`; thiếu `--meta` thì CI theo mẫu và `metrics.json` ghi `"ci_resampling": "sample"`). So sánh hai model dùng kiểm định có cặp trên cùng mẫu (McNemar cho Top-1).
4. **Tính đúng NLL theo phase.** Loss được tính trên từng mẫu rồi mới gộp theo phase. Code train cũ dùng loss trung bình của cả batch nên cho số sai.
5. **Đánh giá cả khi chơi thật.** Arena dùng khai cuộc lấy từ ván test (không model nào đã thấy), mỗi khai cuộc đánh hai ván đổi màu, áp dụng luật hòa chuẩn, và tính CI theo cặp khai cuộc.
6. **Tái lập được và có kiểm tra.** Seed cố định, metadata được đối chiếu nhãn từng hàng, mỗi file kết quả ghi lại nguồn dữ liệu và checkpoint. Có 30 test tự động cho phần evaluation.

## 5. Kết quả hiện có

**Baseline trên test** (mốc mà E1/E2 phải vượt; CI của prior lấy mẫu lại theo ván):

| Policy | NLL | Top-1 % | Top-3 % | Top-5 % |
| --- | ---: | ---: | ---: | ---: |
| Random hợp lệ | **3,225** | 6,21 | 16,25 | 24,23 |
| Prior theo tần suất | 3,561 | **9,47** | **21,26** | **31,05** |

Prior có NLL tệ hơn random dù Top-1 cao hơn: prior không nhìn vào thế cờ nên gần như cho xác suất 0
với các nước hợp lệ nhưng hiếm gặp, và bị phạt nặng ở NLL.

**Chạy thử với model smoke** (train 1 epoch trên 50k mẫu, chỉ để kiểm tra luồng chạy):

| Kiểm tra | Kết quả |
| --- | --- |
| Offline trên test | NLL 2,593 · Top-1 27,2% · Top-3 49,6% · Top-5 61,2% (vượt rõ cả hai baseline) |
| Smoke vs random (50 ván) | +25 =24 −1 · Elo +182 [+121, +254] · **23 ván stalemate** |
| Smoke vs greedy (50 ván) | +11 =32 −7 · Elo +28 [−33, +91] |

**Mô hình chính thức E1** (ResNet-16×256, `official-v1`, checkpoint Epoch 5; đánh giá trên CPU):

| Kiểm tra | Kết quả |
| --- | --- |
| Offline trên 75.000 thế cờ test | NLL 1,792 · Top-1 **44,46%** [44,09; 44,80] · Top-3 72,67% · Top-5 83,88% |
| Theo giai đoạn (Top-1) | khai cuộc 48,11% · trung cuộc 40,04% · tàn cuộc 45,22% |
| So cặp với Smoke / Prior | ΔTop-1 +17,25 / +34,99 điểm, McNemar p ≈ 0 ở mọi giai đoạn |
| Stockfish 19 trên 3.000 thế cờ | ACPL 81,9 (người chơi 38,8) · lỗi nặng ≥200 cp 11,87% (người chơi 4,93%) · 48,6% nước khác người chơi vẫn tốt (≤30 cp) |
| Elo Ladder (20 ván/đối thủ) | random 100% · greedy 97,5% · SF Elo 1320 60% · SF Elo 1500 32,5% · SF depth 1 5% → Elo neo theo Stockfish ~**1.382** |
| Hiệu chỉnh nhiệt độ | T* = 1,225 · ECE 8,35% → 1,09% · NLL 1,783 → 1,753 (15.000 thế cờ) |
| Che kênh nhập thành | Top-1 khai cuộc −1,31 điểm, trung/tàn cuộc gần như không đổi |
| 1-ply guard | vs greedy 97,5% → 100%; vs Stockfish 1320/1500 không cải thiện (45% / 15%, CI chồng nhau) |

**Quan sát:** model smoke hay tự đưa ván cờ vào thế đối phương hết nước (stalemate) khi đang thắng; E1 đã
giảm mạnh hiện tượng này (4 ván hòa bí trên 100 ván Elo Ladder). Điểm yếu còn lại của E1 là lỗi chiến
thuật cần tính nhiều nước (lỗi nặng 31% ở thế bắt buộc), đúng hạn chế của cách "một lần suy luận, không tìm kiếm".
Số liệu chi tiết: `results/e1__test/`, `results/compare_e1/`, `results/elo_ladder/e1_sf/`,
`results/elo_ladder/e1_guard_sf/`, `results/ablations/e1/`; biểu đồ: `docs/images/charts_e1/`.

## 6. Bộ thí nghiệm mở rộng & Stockfish

Ngoài quy trình eval chính ở trên, codebase đã tích hợp đầy đủ 3 nhóm thí nghiệm bổ sung:

1. **Stockfish Benchmark (`src/IT3160/evaluation/stockfish.py`):**
   - **Arena Elo Ladder (`scripts/play_match.py`, `scripts/run_elo_ladder.py`):** hỗ trợ đối thủ UCI `stockfish:elo=1320`, `stockfish:elo=1500`, `stockfish:elo=1800`, `stockfish:depth=1`, `stockfish:nodes=500` (`--stockfish-path` hoặc biến môi trường `STOCKFISH_PATH` hoặc đặt binary vào `tools/`).
   - **Offline Move Quality (`scripts/eval_stockfish.py`):** chạy Stockfish MultiPV **một lần** trên 3.000 vị trí test phân tầng (`annotate` → `test_sf_annotations.parquet`), sau đó chấm mọi model từ `predictions.parquet` (`score`) để đo **ACPL**, **Win-Probability Loss (WPL)**, **Blunder rate (≥200/300 cp)**, **SF Top-1/3/5 agreement**, tỉ lệ *nước khác người chơi nhưng ≤30 cp so với SF*, và lát cắt theo độ sắc bén thế cờ (`forced >150cp` vs `quiet <=50cp`).
2. **Ablations không cần train lại (`scripts/run_eval_ablations.py`):**
   - **Channel occlusion:** tắt kênh nhập thành (12–15), en-passant (16), hoặc toàn bộ kênh phụ lúc inference.
   - **Post-hoc Temperature Scaling:** khớp $T^*$ trên `validation.h5` trong 1 lần duyệt, đo cải thiện NLL & ECE trên `test.h5`.
   - **Arena Decoding & 1-ply Guard:** so sánh `argmax`, tắt `avoid_repetition`, sampling `T=0.2/0.5`, và `TacticalGuardPlayer` (chiếu hết 1 nước + tránh tự stalemate) để lượng hóa tác động của việc không tìm kiếm cây.
3. **Training & Component Ablations (`configs/experiments.yaml`, `scripts/run_experiment_matrix.py`, `scripts/data/export_ablation_datasets.py`):**
   - Hỗ trợ trực tiếp qua `scripts/train.py`: `--num-blocks`, `--channels`, `--policy-head linear|mlp`, `--piece-only`, `--no-train-mask`, `--seed`, và block-shuffle HDF5 nhanh.
   - Bộ tạo dữ liệu đối chứng: `natural-h5` / `natural-pgn` (phân phối phase tự nhiên, không rò rỉ vào val/test) và `non-canonical` (18 kênh cố định góc nhìn Trắng + kênh lượt đi).
   - Xuất biểu đồ SVG tự động không cần matplotlib: `scripts/plot_results.py`.

## 7. Bước tiếp theo

- E1 đã đánh giá đủ 3 lớp (offline, Stockfish, Elo Ladder) và các ablation không cần train lại.
- Khi có `best_model.pt` của E2 và các ablation: chạy `scripts/run_experiment_matrix.py --skip-train --with-stockfish --with-eval-ablations --with-ladder`.
- Cho E1 đấu E2 (50 khai cuộc × 2 màu) và tăng số ván Elo Ladder để thu hẹp khoảng tin cậy.
