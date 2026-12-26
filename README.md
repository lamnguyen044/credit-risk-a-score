# Capstone – Home Credit A-Score

Xây dựng mô hình A-Score (PD tại thời điểm nộp đơn) trên dữ liệu Home Credit Default Risk.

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

## Mốc 1 – Data pipeline & feature engineering

Chạy `notebooks/m1_features.ipynb` từ đầu đến cuối (khoảng vài phút). Notebook tạo:

| File | Số dòng | Bad rate |
|---|---|---|
| `features/train.parquet` | 147.603 | 8,11% |
| `features/valid.parquet` | 49.201 | 8,11% |
| `features/test.parquet` | 49.201 | 8,11% |
| `features/oot.parquet` | 61.502 | 7,94% |
| `features/application_test.parquet` | 48.744 | – |

Mỗi file có 190 feature + `SK_ID_CURR` (+ `TARGET`). Target, cách chia tập và danh sách feature: xem `m1_notes.md`.

## Cấu trúc thư mục

```
├── README.md
├── requirements.txt
├── m1_notes.md
├── data/          # csv gốc (không đưa lên repo)
├── notebooks/
│   └── m1_features.ipynb
├── features/      # parquet sinh ra từ m1 (không đưa lên repo)
└── models/
```
