# ROADMAP ĐỒ ÁN — RugBench (Nhóm 5 · Trunginator · IS355)

> **Tài liệu chung cho cả nhóm** — Đọc để hiểu nhanh đề tài đang làm gì, đã xong tới đâu và từng bước tiếp theo cần làm gì từ đầu đến cuối.
> - **Repo GitHub:** https://github.com/shaorankun/rugbench
> - **Tên đề tài:** *RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets*

---

## 1. Hiểu nhanh đồ án trong 3 câu

1. **So sánh công tâm 5 AI trên 3 bộ dữ liệu:** Các bài báo trước mỗi bài chỉ test trên 1 bộ dữ liệu riêng rồi tự nhận mô hình của họ mạnh nhất. Nhóm mình gom cả **3 bộ dữ liệu công khai** (đều có đủ cả coin lừa đảo lẫn coin sạch) và chạy chung **5 mô hình AI** theo cùng một luật chơi công bằng.
2. **Bắt lỗi "lộ đề" và "học vẹt" của các bài báo cũ:** Không chỉ chấm điểm lại, nhóm chứng minh các điểm số 95%–98% trong bài báo cũ bị thổi phồng do **lộ đề** (ở D2 – SolRPDS) và **học vẹt theo phiên bản compiler** (ở D3 – RPHunter), rồi đo xem điểm thật sự còn bao nhiêu.
3. **Đưa kết quả AI lên Blockchain (Vyper):** Thay vì chỉ chạy AI trên máy tính như các bài báo cũ, nhóm ghi điểm rủi ro từ mô hình tốt nhất lên Smart Contract (`RugRiskRegistry.vy`) để một sàn giao dịch AMM mini (`GuardedPool.vy`) tự động chặn hoặc cảnh báo khi người dùng định mua coin nguy hiểm.

---

## 2. Tóm tắt 3 bộ dữ liệu & lỗi của các bài báo tham khảo

| Bộ dữ liệu | Nội dung & Tỷ lệ | Bài báo liên quan & Lỗi cần kiểm chứng | Vai trò trong đồ án |
| :--- | :--- | :--- | :--- |
| **D1 – TM-RugPull** | **1.000 dự án** × 27 cột, 8 chuỗi EVM (59,9% scam / 40,1% normal). Gồm giao dịch on-chain + tín hiệu Google/X. | **TM-RugPull [3]** chưa chạy model nào. **LROO [2]** test quá nhỏ (200 dự án), chạy 1 lần, không chỉnh tham số cho đối thủ (thiên vị TabPFN), bảng số liệu tự mâu thuẫn. | Bộ dữ liệu sạch nhất để dựng khung benchmark chuẩn và kiểm chứng lại kết quả bài LROO. |
| **D2 – SolRPDS** | **4 file CSV theo năm** (2021–11/2024) trên **Solana** (~63,5k pool / ~33,7k token, ~65,8% inactive). | **SolRPDS [1]** bị **lộ đề** (dùng số tiền đã rút / số lần rút để đoán nhãn vốn định nghĩa từ việc rút tiền), **chia ngược thời gian** (train 2022 → test 2021), không chỉnh tham số. | Thử sức AI trên dữ liệu lớn & mạng Solana; chứng minh mức độ tụt điểm khi bỏ các cột lộ đề (**I2**). |
| **D3 – RPHunter** | **2.320 token EVM** dạng bytecode (645 rug pull = 27,8% / 1.675 benign = 72,2%). | **RPHunter [4]** bị **học vẹt** (96% coin sạch dùng compiler đời cũ vs. 92% coin lừa đảo dùng đời mới → nhìn compiler đoán trúng ~95%) và **trùng đề** (1.146 coin copy code giống hệt nhau bị chia lẫn train/test). | Kiểm tra khả năng đoán chỉ từ code; gom nhóm clone; đo **chỉ số học vẹt SDI** (**I3**). |

*(Ngoài ra có 2 bài nền tảng không dùng làm dataset train: **SoK Rug Pulls [5]** lấy phân loại 35 kiểu rug pull; **SoK AMM DEXs [6]** lấy công thức sàn AMM $x \cdot y = k$ để code `GuardedPool.vy`.)*

---

## 3. Chốt xử lý Feedback Tuần 3 của giảng viên

| Mức ưu tiên | Nhận xét của thầy | Trạng thái & Cách xử lý |
| :---: | :--- | :--- |
| **Cao** | Xác nhận bản phát hành SolRPDS (D2) có dữ liệu event-level cho cải tiến I2 không. | **Đã xác nhận 100% KHÔNG có event-level** (Hugging Face chỉ có 4 file CSV/JSON tổng hợp theo năm 2021–2024). → **Chuyển sang phương án dự phòng cho I2:** so sánh bản đủ cột gốc vs. bản bỏ các cột rút thanh khoản & `LAST_*`. |
| **Cao** | Xác nhận số cột đặc trưng và ý nghĩa `W1`, `Q1–Q4` trong D1. | **Đã xác nhận từ `dataset.xlsx` & `README.md` của `RugPull_Defender`:** 1.000 dòng × 27 cột (1 nhãn, 8 cột định danh/lộ đề gồm `project end date`, 18 cột đặc trưng). `Q1–Q4` = `MaxPrice (Quarter 1..4)`. Không có cột `W1` trong bảng (chỉ có cặp cột Google website `first day` & `duration/2`; còn `W1/W2/W3` là tên 3 nhánh mô hình của bài *Rug-Pull Defender*). |
| **Trung bình** | Chọn ngưỡng cảnh báo `7.000` từ tập validation; thảo luận rủi ro reporter ghi sai / lộ khóa; cân nhắc thời hạn hiệu lực (TTL) điểm rủi ro. | **Đã xử lý trong Báo cáo Tuần 4 & Code Vyper:** đo thử chọn ngưỡng trên tập validation D1 (ghi rõ Precision/Recall); bổ sung `score_ttl = 7 ngày` (`604.800s`) và `is_score_fresh()` vào `RugRiskRegistry.vy`; đưa kịch bản *lộ khóa/reporter ghi sai* (`T4-05`) & *hết hạn TTL* (`T4-06`) vào Test Plan. |

---

## 4. Lộ trình 10 bước từ đầu đến cuối

### Giai đoạn 1: Chuẩn bị & Dữ liệu

- [x] **Bước 1: Đọc bài mẫu, chốt đề tài & nộp kế hoạch ban đầu**
  - Hoàn thành Proposal v2 và Báo cáo Tuần 3.
  - Khởi tạo cấu trúc thư mục chuẩn và push lên GitHub.
- [x] **Bước 2: Tải đủ 3 bộ dữ liệu gốc về máy + lưu mã băm SHA-256**
  - **D1:** `data/raw/d1_tm_rugpull/dataset.xlsx` + `manifest.json` (script: `src/data/download_d1.py`, repo `mohamadpishdar/RugPull_Defender`).
  - **D2:** `data/raw/d2_solrpds/{2021,2022,2023,Jan_2024-Nov_2024}.csv` + `manifest.json` (script: `src/data/download_d2.py`).
  - **D3:** `data/raw/d3_rphunter/Dataset.zip` + `manifest.json` (script kiểm tra: `src/data/verify_d3.py`).
- [x] **Bước 2.5 (Ưu tiên nộp tuần này): Hoàn thành Báo cáo Tuần 4 (`Detailed Method & Test Plan`)**
  - Đã xuất hoàn chỉnh tiếng Anh theo đúng template tại `docs/Group5_Trunginator_IS355_Week4_Project.docx` (kèm 3 hình 300 DPI, số liệu pilot ML thật `results/tables/pilot_results.json`, và số liệu đo gas Vyper 0.4.3 thật `results/tables/pilot_gas.json`).
- [x] **Bước 3: Làm sạch dữ liệu & tạo bảng đặc trưng (`src/data/` → `data/processed/`)** *(xem chi tiết danh sách cột xóa/sửa/thêm tại `docs/DATA_CLEANING_SUMMARY.md`)*
  - **D1 (`src/data/clean_d1.py`):** xuất `features_d1.csv` (1.000 dòng × 33 features) + `d1_schema.json`.
  - **D2 (`src/data/clean_d2.py`):** xóa 4 dòng BOM rác → đúng 63.520 pool (116.304 dòng), xuất `features_d2_orig.csv` (5 features) + `features_d2_noleak.csv` (6 features, bỏ cột rút thanh khoản & `LAST_*`) + `d2_schema.json`.
  - **D3 (`src/data/build_d3_features.py`):** dịch ngược 2.320 bytecode (185 features), khớp chính xác 1.146 clone & 6 nhóm xung đột (391 token, loại 9 rug), xuất `d3_features.csv`, `d3_features_clean.csv` (2.311 dòng) + `d3_features_groups.json`.

---

### Giai đoạn 2: Chạy AI & So sánh — Phần Off-chain (`src/benchmark/`)

> **Cách làm & chia việc thông minh:** Viết **1 khung code chung** tách làm **2 lệnh riêng** (đúng Mốc M2), push lên GitHub để **3 bạn chia nhau chạy 3 dataset** (D1, D2, D3) cùng 1 luật thi công bằng (TabPFN chạy trên Google Colab GPU).

- [x] **Bước 4: Thiết lập giao thức chia tập & cấu hình thống nhất (I1)**
  - Đã tạo `configs/experiment.yaml` và chạy `src/benchmark/build_splits.py` xuất `artifacts/splits/{d1,d2,d3}_splits.json` + `split_summary.json` (đã chạy thêm Pilot ML `src/benchmark/run_pilot.py`).
  - Đã viết & biên dịch sạch 3 hợp đồng Vyper 0.4.3 (`MockToken.vy`, `RugRiskRegistry.vy`, `GuardedPool.vy`) và đo gas EVM thật qua `contracts/scripts/pilot_gas_and_tests.py`.
- [ ] **Bước 5: Hiệu chỉnh trên `val` (Lệnh 1) → Chốt cấu hình M2 → Huấn luyện 5 mô hình AI (Lệnh 2)**
  - **Vòng 1 — Hiệu chỉnh (`tune_models.py --dataset <d1|d2|d3>`):** CHỈ dùng `train` và `val` (khóa kín `test`). Chạy Optuna 50 lượt (tối ưu MCC) cho LR, RF, XGBoost, LightGBM + chọn ngưỡng cảnh báo tối ưu trên `val` → lưu vào `artifacts/params/*.json`. Nhóm kiểm tra điểm `val`, điều chỉnh nếu cần rồi **commit chốt Mốc M2**.
  - **Vòng 2 — Huấn luyện & Dự đoán (`train_eval.py --dataset <d1|d2|d3>` + Colab notebook cho TabPFN):** Đọc đúng bộ tham số đã chốt ở M2, chạy 5 seeds (`0–4`) trên cả 5 mô hình (kèm cấu hình công bằng 10.000 dòng cho TabPFN trên D2) → lưu model vào `artifacts/models/` và xác suất dự đoán trên `test`.
- [ ] **Bước 6: Chấm điểm, so sánh riêng từng dataset, giải thích SHAP & chọn model tốt nhất**
  - **So sánh riêng từng dataset** (không cộng trung bình điểm thô qua 3 bộ; chỉ dùng thứ hạng trung bình để khuyến nghị tổng quan): tính **MCC** (chính), F1, PR-AUC, ROC-AUC kèm 95% bootstrap CI, McNemar (D1, D2) và corrected resampled t-test (D3).
  - **E1 vs. E2:** Đối chiếu tái lập bài [1], [2] với giao thức công bằng của nhóm.
  - **E3 (Lộ đề D2):** So sánh điểm `orig` vs. `noleak` + lọc `unseen_mint` & `non_quote` (`T2-03`).
  - **E4 (Học vẹt D3):** Chạy 4 cấu hình (`all`, `era_only`, `no_era`, `same_era_bzzr0`) tính `SDI = F1(all) - F1(same_era)` + độ nhạy bỏ 391 token xung đột (`T2-02`).
  - **T7 (Độ bền theo thời gian & chuỗi):** D2 train 2021–2022 → test 2023 vs. 2024; D1 so sánh ETH vs. BSC.
  - Chạy **SHAP** trên mô hình cây tốt nhất để lấy top đặc trưng quan trọng.
  - Lưu mô hình EVM tốt nhất `artifacts/models/best_model.pkl` kèm mã băm SHA-256 (`model_id`) & ngưỡng `threshold_bps` → xuất `results/tables/benchmark.csv`, `shortcut.csv`, biểu đồ vào `results/figures/`.

---

### Giai đoạn 3: Smart Contract & Kết nối AI — Phần On-chain (`contracts/` & `src/reporter/`)

> *Lưu ý: Giai đoạn 3 chạy **song song** với Giai đoạn 2 từ Tuần 5.*

- [ ] **Bước 7: Hoàn thiện bộ Unit-test & Bảo mật cho Smart Contract Vyper (`contracts/`)**
  - Đã code xong & biên dịch sạch Vyper 0.4.3: `MockToken.vy`, `RugRiskRegistry.vy` (đã thêm `score_ttl = 7 ngày` & `is_score_fresh`), `GuardedPool.vy`.
  - Việc còn lại để đạt **M1**: viết đầy đủ bộ test `pytest + Hypothesis` trong `contracts/tests/` phủ kín **12 hàm chức năng (`T3-01..12`)** và **6 kịch bản bảo mật (`T4-01..06` + ≥200 input fuzzing)**, gồm cả ca rìa thiết kế *lộ khóa reporter* & *hết hạn TTL*.
- [ ] **Bước 8: Viết cầu nối Python Reporter (`src/reporter/`)**
  - Tải `best_model.pkl`, chấm điểm token (`score = round(p_rug * 10000)`), tính `feature_hash` (SHA-256 JSON chuẩn hóa) và `model_id` (SHA-256 file model).
  - Đọc private key từ biến môi trường `.env` (tuyệt đối không hardcode), gọi `submit_score` / `submit_batch` qua Ape, ghi log `results/tables/reporter_log.csv`.
- [ ] **Bước 9: Chạy thử trên Anvil & Sepolia, mô phỏng Rug Pull & đo Gas/Latency (`T5`, `T6`)**
  - Deploy lên **Anvil** (local) để chạy kịch bản mô phỏng rug pull (`E8`: Lần 1 chưa gắn cờ → 5 ví nạn nhân mua và mất tiền; Lần 2 đã gắn cờ → 5 ví bị chặn) và đo **gas** ở 3 kích thước input (1, 10, 50 token; ghi mới vs. ghi đè; so sánh swap có guard vs. không guard).
  - Deploy lên **Sepolia testnet** để đo **độ trễ xác nhận thật** (≥30 giao dịch/hàm chính ở ≥2 khung giờ, báo cáo median & p95 — không dùng Anvil làm độ trễ) và chạy kiểm thử đầu–cuối (`T6`: 3 lượt, đối chiếu hash off-chain ↔ on-chain). Xuất `results/tables/gas_report.csv`.

---

### Giai đoạn 4: Sản phẩm Demo & Báo cáo Cuối kỳ

- [ ] **Bước 10: Web demo Streamlit, Báo cáo cuối kỳ & Thuyết trình**
  - Xây trang web demo đơn giản trong `demo/` (chọn token → hiển thị điểm rủi ro, biểu đồ SHAP giải thích lý do, và trạng thái xác thực trên `RugRiskRegistry`).
  - Tổng hợp toàn bộ bảng số liệu, biểu đồ, đối chiếu kết quả thực tế với kết quả dự kiến ở Tuần 4 (giải thích mọi sai lệch nếu có).
  - Hoàn thiện báo cáo cuối kỳ, slide thuyết trình và quay video demo.

---

## 5. 4 Mốc bàn giao chính (Milestones từ Tuần 5)

- **M1 – Cài đặt xong:** Smart contract và pipeline off-chain chạy trơn tru trên Anvil; 100% test chức năng `T3` pass.
- **M2 – Chốt cấu hình:** Code, siêu tham số và ngưỡng cảnh báo được commit chốt; từ mốc này tập test chỉ dùng để đánh giá, không chỉnh sửa thêm.
- **M3 – Chạy xong kiểm thử:** Hoàn thành đủ `T1–T7` theo đúng số lượt đã đăng ký ở Tuần 4; lưu đủ bảng kết quả thô (`results/tables/`).
- **M4 – Hoàn thiện phân tích & báo cáo:** So sánh kết quả thật với dự kiến, hoàn thành bản nháp báo cáo cuối kỳ và demo.

---

## 6. Gợi ý chia việc song song từ Tuần 5 (5 thành viên)

| Vai trò | Việc phụ trách chính |
| :--- | :--- |
| **Người 1 (D1 + Khung ML)** | Hoàn thiện khung `tune_models.py` + `train_eval.py` dùng chung; chạy full 5 models + Optuna + kiểm định + SHAP cho **D1**; gom bảng kết quả cuối. |
| **Người 2 (D2)** | Dùng khung chung chạy full 5 models cho **D2** (`repro 2022->2021`, `orig` vs. `noleak`, công bằng 10k, `unseen_mint`, và độ bền theo năm `T7`). |
| **Người 3 (D3 + Colab GPU)** | Dùng khung chung chạy full 5 models cho **D3** (4 kịch bản đo `SDI` + độ nhạy 391 clone `T2-02`); phụ trách chạy **TabPFN trên Google Colab GPU**. |
| **Người 4 (Vyper & Gas/Latency)** | Hoàn thiện bộ test `pytest + Hypothesis` (`T3`, `T4`) cho 3 hợp đồng `.vy` (đạt **M1**); đo gas chi tiết (`T5-01`) & độ trễ trên Sepolia (`T5-02`). |
| **Người 5 (Reporter & Demo)** | Code Python Reporter (`src/reporter/`), chạy test đầu–cuối & dàn dựng rug pull (`T6`), làm web demo Streamlit (`demo/`) và slide/video cuối kỳ. |
