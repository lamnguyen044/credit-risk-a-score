# Capstone – Home Credit A-Score

Xây dựng mô hình A-Score (PD tại thời điểm nộp đơn) trên dữ liệu Home Credit Default Risk, từ xử lý dữ liệu, huấn luyện LightGBM, hiệu chỉnh xác suất đến chính sách duyệt vay (score band, lợi nhuận, cut-off).

## Kết quả chính

| Tập | Số hồ sơ | Bad rate | AUC | Gini | KS |
|---|---|---|---|---|---|
| Valid | 49.201 | 8,11% | 0,790 | 0,579 | 0,438 |
| Test | 49.201 | 8,11% | 0,788 | 0,577 | 0,441 |
| OOT | 61.502 | 7,94% | 0,792 | 0,584 | 0,450 |

- Mô hình: LightGBM với 386 biến (370 số, 16 phân loại), hiệu chỉnh xác suất bằng Platt (sigmoid) trên tập valid.
- Sau hiệu chỉnh, PD trung bình khớp bad rate thực tế: test 8,13% so với 8,11%; OOT 8,09% so với 7,94%.
- Chính sách đề xuất: cut-off **517 điểm**, đúng điểm hoà vốn PD = 26,3% (duyệt 94,3%, bad rate nhóm được duyệt 6,34%, OOT 6,26%; lợi nhuận kỳ vọng 5,40 tỷ trên tập test). Bootstrap cho cut-off tối ưu trong khoảng 514–518. Vùng xám 508–516 (PD 26,3%–33%, 2,3% hồ sơ) chuyển thẩm định thủ công.

## Cài đặt

```bash
pip install -r requirements.txt
```

Tải dữ liệu từ Kaggle (Home Credit Default Risk) và giải nén các file `.csv` vào thư mục `data/`:

```
data/
├── application_train.csv
├── application_test.csv
├── bureau.csv
├── bureau_balance.csv
├── previous_application.csv
├── POS_CASH_balance.csv
├── installments_payments.csv
├── credit_card_balance.csv
└── HomeCredit_columns_description.csv
```

Chạy lần lượt 4 notebook trong `notebooks/`, mỗi notebook dùng kết quả của notebook trước.

## Mốc 1 – Data pipeline & feature engineering

`notebooks/m1_features.ipynb` gộp 7 bảng dữ liệu về cấp khách hàng và tạo feature: tỷ lệ tài chính trên hồ sơ, lịch sử tín dụng ở tổ chức khác (bureau), các khoản vay trước tại Home Credit, hành vi trả góp, POS và thẻ tín dụng. Phần 3.7b bổ sung lãi suất ước tính của các khoản vay trước và chênh lệch số tiền, số ngày trả so với lịch trong 1000 ngày gần nhất.

Phần 3.7c–3.7d tổng hợp hàng loạt các bảng lịch sử: mỗi cột lấy sum, min, max, mean và số bản ghi, theo 5 cửa sổ thời gian (3, 6, 12, 24 tháng và toàn bộ) và theo nhóm (loại khoản vay, trạng thái, loại hợp đồng). Biến được lọc ngay theo missing, top_share, IV ≥ 0,02 (tính trên tập train) và tương quan. Phần này nâng Gini OOT từ 0,569 lên 0,584.

| File | Số dòng | Bad rate |
|---|---|---|
| `features/train.parquet` | 147.603 | 8,11% |
| `features/valid.parquet` | 49.201 | 8,11% |
| `features/test.parquet` | 49.201 | 8,11% |
| `features/oot.parquet` | 61.502 | 7,94% |
| `features/application_test.parquet` | 48.744 | – |

OOT là 20% hồ sơ có `SK_ID_CURR` lớn nhất; phần còn lại chia train/valid/test theo tỷ lệ 60/20/20. Định nghĩa target và cách chia tập: xem `m1_notes.md`.

## Mốc 2 – Chọn biến & huấn luyện mô hình

`notebooks/m2_model.ipynb`:

- Lọc biến theo thứ tự: thiếu dữ liệu > 95%, một giá trị chiếm > 99%, IV < 0,02, PSI train so với application_test > 0,25, nhóm `BB_*`, tương quan > 0,9.
- Huấn luyện LightGBM có early stopping trên valid. Lưu `models/lgbm_a_score.pkl` và `models/model_meta.json`.
- Danh sách biến, mô tả và mức đóng góp (gain) của từng nhóm: [`docs/feature_list.md`](docs/feature_list.md). File này được sinh lại ở bước cuối m2 (`%run ../scripts/make_feature_list.py`).

## Mốc 3 – Đánh giá & hiệu chỉnh

`notebooks/m3_evaluation.ipynb`: AUC, Gini, KS, bảng gain theo decile, so sánh hiệu chỉnh Platt và Isotonic, tỷ lệ O/E theo band. Lưu `models/calibrated_model.pkl` và các bảng kết quả trong `reports/`.

## Mốc 4 – Score & chính sách duyệt vay

`notebooks/m4_decision.ipynb`:

- Đổi PD sang điểm theo PDO: 600 điểm tương ứng odds 50:1, cứ 20 điểm thì odds tăng gấp đôi.
- Chia band điểm cố định (`<520`, `520-539`, …, `620+`) để làm chính sách, và band theo decile để đánh giá khả năng xếp hạng. Bad rate giảm đơn điệu theo band trên cả test và OOT.
- Tính tổn thất dự kiến EL = PD × LGD × EAD (LGD 70%) và lợi nhuận kỳ vọng = (1 − PD) × doanh thu − EL (doanh thu 25% số tiền vay).
- Mô phỏng cut-off từ 500 đến 680, phân tích độ nhạy theo LGD và tỷ lệ doanh thu.
- Chốt cut-off tại điểm hoà vốn: duyệt khi (1 − PD) × doanh thu > PD × LGD × EAD, tức PD < 0,25 / (0,25 + 0,70) = 26,3%, tương ứng 517 điểm. Kiểm tra lại bằng quét lợi nhuận từng điểm (tối ưu 517 trên cả test và OOT), bad rate của nhóm biên 5 điểm quanh cut-off, bootstrap 300 lần (514–518) và các ràng buộc kinh doanh (duyệt ≥ 90% → cut-off ≤ 527; bad rate ≤ 5% → cut-off ≥ 536).
- Chính sách cuối cùng lưu ở `models/decision_policy.json`.

## Cấu trúc thư mục

```
├── README.md
├── requirements.txt
├── m1_notes.md
├── submission.csv     # dự đoán cho application_test
├── data/              # csv gốc (không đưa lên repo)
├── features/          # parquet sinh ra từ m1 (không đưa lên repo)
├── notebooks/
│   ├── m1_features.ipynb
│   ├── m2_model.ipynb
│   ├── m3_evaluation.ipynb
│   └── m4_decision.ipynb
├── models/
│   ├── lgbm_a_score.pkl
│   ├── calibrated_model.pkl
│   ├── model_meta.json
│   └── decision_policy.json
├── reports/           # bảng kết quả của m3
├── docs/
│   └── feature_list.md
└── scripts/
    └── make_feature_list.py
```
