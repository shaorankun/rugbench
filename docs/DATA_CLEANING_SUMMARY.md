# Tóm tắt Bước 3 — Làm sạch Dữ liệu & Trích xuất Đặc trưng (D1, D2, D3)

> Tài liệu tra cứu nhanh cho cả nhóm: mỗi bộ dữ liệu đã **xóa / sửa / thêm cột nào**, **vì sao làm vậy**, và **mục đích phục vụ thí nghiệm gì**.
> *(Nguyên tắc chung cho cả 3 bộ: đổi nhãn về chuẩn `label = 1` là rug pull / scam / inactive, `0` là sạch / active; **KHÔNG** điền `NaN` và **KHÔNG** chuẩn hóa scale ở bước này — để Bước 5 tự fit riêng trên tập `train` nhằm chống rò rỉ dữ liệu.)*

---

## 1. Dataset D1 — TM-RugPull (`src/data/clean_d1.py`)

- **Đầu vào:** `data/raw/d1_tm_rugpull/dataset.xlsx` (`1.000 dòng × 27 cột`)
- **Đầu ra:** `data/processed/features_d1.csv` (`1.000 dòng × 36 cột` = `3` cột quản lý + **`33` features số**) & `d1_schema.json`
- **Mục đích:** Tạo bảng số sạch hoàn toàn (không lộ đáp án, không lỗi chữ/tràn số) để làm bộ chuẩn kiểm chứng lại bài LROO [2].

| Hành động | Danh sách cột cụ thể | Tại sao làm vậy? |
| :--- | :--- | :--- |
| **Đã XÓA (7 cột)** | `project end date`, `Project Title`, `Sign`, `Smart Contract (online)`, `smart Contract (offline)`, URL `website`, URL `x profile` | • `project end date` là ngày dự án sập → **lộ đáp án**.<br>• Các cột còn lại là tên/link định danh hoặc hằng số (không giúp AI học quy luật). |
| **Giữ làm quản lý (3 cột)** *(AI không học)* | `row_id`, `start_date` (từ `project starting date`), `label` (từ `class`: `scam=1`, `normal=0`) | Dùng để chia tập theo thời gian (cũ → mới) ở Bước 4 và chấm điểm. |
| **Đã SỬA ĐỔI (16 cột số)** | `max_price_q1..q4_log1p`, `n_transactions_log1p`, `token_concentration_log1p`, `total_variance_log1p`, `variance_holders_gt1pct_log1p`, `token_balance_log1p`, `first_deposits_log1p`, 6 cột `google_{title,website,x}_{day1,mid}_log1p` | • Dọn ký tự rác (`\xa0`, `\n`, `,`) để **cứu 66 con số thật** (54 ở giao dịch, 12 ở holder).<br>• Chuyển **6 ô nhập lỗi thật** (`'ROBIN HOOD'`, ngày tháng, `'-'`) thành `NaN` (để Bước 5 tự điền median trên `train`).<br>• Nén bằng **`log1p`** vì giá trị gốc lên tới `3.19e+117` (gây tràn số khi train). |
| **Đã THÊM MỚI (17 cột `0/1`)** | • 2 cờ hiện diện: `has_website`, `has_x_profile`<br>• 8 cột mạng: `chain_{arbi, base, bsc, crono, eth, ftm, polygon, snow}` *(gộp `FANTOM` → `FTM`)*<br>• 7 cột loại mạng: `chain_type_{dag, fraud_proofs, poa, pos, pos_lachesis, posa, snow}` | Mô hình AI không nhân chia được trên chữ (`"ETH"`, `"POS"`) nên bắt buộc đổi cột chữ sang dạng `0/1` (one-hot encoding). |

---

## 2. Dataset D2 — SolRPDS / Solana (`src/data/clean_d2.py`)

- **Đầu vào:** 4 file CSV `data/raw/d2_solrpds/{2021, 2022, 2023, Jan_2024-Nov_2024}.csv` (`116.308 dòng × 12 cột`)
- **Đầu ra:** `features_d2_orig.csv` (`5` features gốc), `features_d2_noleak.csv` (`6` features sạch lộ đề) — cùng **`116.304 dòng` (`63.520` pool duy nhất, `33.358` MINT)** & `d2_schema.json`
- **Mục đích:** Tạo 2 bản song song phục vụ **Cải tiến I2 (phương án dự phòng)** — đo mức tụt điểm khi xóa các cột lộ nhãn rút thanh khoản (sau khi xác nhận Hugging Face không có dữ liệu event-level).

| Hành động | Danh sách dòng / cột cụ thể | Tại sao làm vậy? |
| :--- | :--- | :--- |
| **Đã XÓA dòng rác (4 dòng)** | 4 dòng cuối toàn `NaN` (lỗi ký tự UTF-8 BOM ở cuối mỗi file CSV) | Xóa xong thu được **đúng chẵn `63.520` pool duy nhất**, khớp 100% Table 2 bài báo gốc. |
| **Đã XÓA cột lộ đề ở cả 2 bản (3 cột)** | `LAST_POOL_ACTIVITY_TIMESTAMP`, `LAST_SWAP_TIMESTAMP`, `LAST_SWAP_TX_ID` | Các cột thời gian cuối cho biết trực tiếp coin còn sống hay đã chết → lộ đáp án nghiêm trọng. |
| **Đã XÓA thêm ở bản `noleak` (3 cột)** | `TOTAL_REMOVED_LIQUIDITY`, `NUM_LIQUIDITY_REMOVES`, `ADD_TO_REMOVE_RATIO` | Mô tả đúng hành động **rút thanh khoản** dùng để định nghĩa nhãn `Inactive` → xóa để chứng minh điểm cũ bị thổi phồng (thí nghiệm `E3`). |
| **Giữ làm quản lý (7 cột)** *(AI không học)* | `row_id`, `pool_address`, `mint`, `is_major_quote` *(đánh dấu SOL/USDC/USDT)*, `source_year`, `first_activity_ts`, `label` (`Inactive=1`, `Active=0`) | Dùng để chia theo năm, lọc `unseen_mint` & `non_quote` ở bài test `T2-03` và `T7`. |
| **Đã SỬA ĐỔI (5 cột → `log1p`)** | Bản `orig`: `total_added_liquidity_log1p`, `total_removed_liquidity_log1p`, `num_liquidity_adds_log1p`, `num_liquidity_removes_log1p`, `add_to_remove_ratio_log1p` | Nén khoảng giá trị siêu lệch (`1e-9` đến `5.5e+18`) cho AI học ổn định. |
| **Đã THÊM MỚI ở bản `noleak` (4 cột)** | `avg_added_per_add_log1p` *(trung bình lượng nạp/lần)*, `first_activity_hour`, `first_activity_dayofweek`, `first_activity_month` | Tận dụng tín hiệu hợp lệ lúc khởi tạo pool (không dính tới việc rút tiền) để kết hợp cùng `total_added_liquidity_log1p` & `num_liquidity_adds_log1p`. |

---

## 3. Dataset D3 — RPHunter Bytecode (`src/data/build_d3_features.py`)

- **Đầu vào:** `data/raw/d3_rphunter/Dataset.zip` (`2.320` file `.txt` chứa mã máy hex: `645` rug + `1.675` benign — **chưa có bảng cột**)
- **Đầu ra:**
  - `d3_features.csv` (`2.320 dòng × 193 cột` = `8` cột quản lý + **`185` features**)
  - `d3_features_clean.csv` (**`2.311 dòng`** — đã xóa đúng **9 token rug pull xung đột nhãn**)
  - `d3_features_groups.json` (bản đồ 4 nhóm cột `size` / `selector` / `era` / `opcode`)
- **Mục đích:** Dịch ngược mã máy thành bảng số, gom nhóm các coin copy code giống hệt nhau để chống trùng đề, và tách riêng nhóm cột compiler (`era_*`) để đo chỉ số học vẹt **SDI** (**Cải tiến I3**).

| Hành động | Danh sách dòng / cột cụ thể | Tại sao làm vậy? |
| :--- | :--- | :--- |
| **Đã XÓA ở bản `clean` (9 dòng)** | 9 đồng coin có `is_conflict_rug = 1` (thuộc 6 nhóm clone chứa 391 coin dùng code y hệt nhau nhưng có 382 coin sạch + 9 coin rug pull) | Không thể để cùng 1 đoạn code vừa mang nhãn `0` vừa mang nhãn `1` (cũng không tự đổi nhãn rug thật thành sạch); vẫn giữ cờ `is_conflict_group` để chạy test độ nhạy bỏ hết cả 391 coin (`T2-02`). |
| **Cột quản lý tạo mới (8 cột)** *(AI không học)* | `address`, `label`, `code_hash` *(SHA-256 code đã cắt metadata)*, `dup_group`, `dup_group_size`, `is_duplicate`, `is_conflict_group`, `is_conflict_rug` | Gom đúng **1.146 coin trùng code** vào chung `dup_group` để Bước 4 chia `StratifiedGroupKFold` không bị trùng giữa `train` và `test`. |
| **Trích mới — Nhóm `size` (6 cột)** | `size_bytes`, `size_no_meta_bytes`, `n_instructions`, `n_unique_opcodes`, `n_selectors`, `push_data_ratio` | Đo độ lớn và độ phức tạp tổng thể của hợp đồng. |
| **Trích mới — Nhóm `selector` (12 cột `0/1`)** | `sel_owner`, `sel_mint`, `sel_burn`, `sel_pause`, `sel_blacklist`, `sel_whitelist`, `sel_fee_change`, `sel_fee_exclude`, `sel_trading_switch`, `sel_tx_limit`, `sel_router_pair`, `sel_admin_drain` | Soi 12 nhóm hàm rủi ro thường gặp trong hợp đồng rug pull (cấm bán, in thêm coin, đổi thuế, tắt trade, rút tiền khẩn cấp...). |
| **Trích mới — Nhóm `era` (24 cột)** | `era_old_meta_bzzr0`, `era_old_meta_bzzr1`, `era_old_meta_any`, `era_new_meta_ipfs`, `era_solc_minor`, `era_solc_0_4..0_8`, `era_init_6080/6060`, `era_old_dispatcher_push29`, `era_has_{shr,shl,chainid,push0,...}` | Tách riêng dấu vết đời trình biên dịch để chạy 4 bài test đo học vẹt (`all`, `era_only`, `no_era`, `same_era_bzzr0` → tính chỉ số `SDI`). |
| **Trích mới — Nhóm `opcode` (143 cột)** | `op_STOP`, `op_ADD`, ..., `op_SLOAD`, `op_SSTORE`, `op_CALL`, `op_SELFDESTRUCT`, `op_PUSH1..32`, `op_DUP1..16`, `op_SWAP1..16` | Tỷ lệ xuất hiện của từng câu lệnh máy EVM (đếm sau khi bỏ qua dữ liệu sau lệnh `PUSH`), mô tả cấu trúc mã máy của hợp đồng. |
