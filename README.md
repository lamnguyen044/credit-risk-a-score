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

Chạy lần lượt m1 → m4 trong `notebooks/` (mỗi notebook dùng kết quả của notebook trước), rồi các script ở mục Mốc 4 – Pipeline; `m5_pipeline.ipynb` tổng hợp và kiểm tra phần pipeline.

## Mốc 1 – Data pipeline & feature engineering

`notebooks/m1_features.ipynb` gộp 7 bảng dữ liệu về cấp khách hàng và tạo feature: tỷ lệ tài chính trên hồ sơ, lịch sử tín dụng ở tổ chức khác (bureau), các khoản vay trước tại Home Credit, hành vi trả góp, POS và thẻ tín dụng. Phần 3.7b bổ sung lãi suất ước tính của các khoản vay trước và chênh lệch số tiền, số ngày trả so với lịch trong 1000 ngày gần nhất.

Toàn bộ logic tạo feature nằm ở `src/credit/features.py`; m1 gọi các hàm này, và pipeline batch/API cũng gọi đúng các hàm đó nên không bị lệch giữa lúc train và lúc chấm (training–serving skew). m1 chỉ giữ phần EDA và phần chọn biến (`select_grid`).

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

## Mốc 4 – Pipeline chấm điểm batch

Đưa mô hình từ notebook thành pipeline chạy bằng một lệnh. `notebooks/m5_pipeline.ipynb` chạy và kiểm tra toàn bộ phần này (batch, PSI của điểm, parity, online store, API, độ trễ) với output sẵn.

| Thành phần | Vai trò |
|---|---|
| `src/credit/features.py` | Feature engineering dùng chung cho m1, batch và API |
| `src/credit/scoring.py` | PD → điểm → band → quyết định (đọc `decision_policy.json`); `prepare_X` ép kiểu theo danh mục lúc train |
| `src/credit/validate.py` | Kiểm tra đầu vào: trùng ID, thu nhập / số tiền vay thiếu hoặc ≤ 0, thiếu cột, cột gần như rỗng |
| `scripts/register_model.py` | Tính lại AUC/Gini/KS (`models/eval_report.json`), log mô hình lên MLflow thành `a_score`, gắn alias `champion` |
| `scripts/score_batch.py` | Nạp `a_score@champion`, tính feature, kiểm tra, chấm và ghi `output/scores_<ngày>.parquet` (kèm `model_version`, `scoring_date`, log và file `_SUCCESS`) |
| `tests/` | Parity test giữa notebook và batch, test cho hàm kiểm tra đầu vào |

```bash
python scripts/register_model.py                            # đăng ký mô hình, champion = version mới
python scripts/score_batch.py --run-date 20270102           # chấm application_test (~90 giây)

python scripts/make_parity_ref.py                           # 1.000 hồ sơ: điểm theo đường notebook + dữ liệu thô
python scripts/score_batch.py --run-date parity --input tests/parity_input.csv
python -m pytest -q tests/                                  # 7 passed
mlflow ui --backend-store-uri sqlite:///mlflow.db           # xem mô hình tại http://127.0.0.1:5000
```

Kết quả kiểm tra:

- Chỉ số tính lại khi đăng ký mô hình khớp m3 (Gini valid 0,579, test 0,577, OOT 0,584).
- Parity test: 1.000 hồ sơ chấm từ csv thô cho PD lệch dưới 1e-6 và điểm giống hệt so với đường notebook. Trên toàn bộ 48.744 hồ sơ application_test, PD của batch trùng với PD tính từ parquet của m1 (lệch 0).
- Phân phối quyết định trên application_test: duyệt 95,7%, thẩm định thủ công 2,0%, từ chối 2,4%.
- PSI của điểm giữa train và application_test: 0,005 (band cố định) và 0,005 (decile), điểm trung vị 575 so với 576: phân phối điểm ổn định.
- Lập lịch: trên server Linux dùng cron, ví dụ `0 6 * * * cd /opt/a_score && python scripts/score_batch.py --run-date $(date +\%Y\%m\%d)`; trên Windows dùng Task Scheduler với cùng lệnh.

## Mốc 4 – API chấm điểm real-time

`app.py` (FastAPI) chấm từng hồ sơ ngay khi khách nộp đơn, dùng cùng mô hình `a_score@champion` và cùng code feature với batch.

- **Online feature store**: `scripts/build_online_store.py` tính sẵn feature lịch sử của 353.895 khách bằng chính các hàm của m1, ghi vào `models/online_features.db` (SQLite, index theo `SK_ID_CURR`, 350 cột). Kiểu dữ liệu từng cột lưu ở `features/online_schema.json` để API khôi phục đúng kiểu như batch.
- **Lúc request** (`src/credit/online.py`): đọc 1 dòng lịch sử, tính feature từ đơn vay bằng `build_features()`, rồi `prepare_X` và mô hình. Khách chưa có lịch sử vẫn chấm được (biến lịch sử = missing, biến đếm = 0).
- **Endpoint**: `POST /score` trả `request_id`, `pd`, `score`, `band`, `decision`, `model_version`; `GET /health`. Mã lỗi: 401 sai API key, 422 dữ liệu sai (thu nhập / số tiền vay ≤ 0, chữ trong trường số, thiếu trường bắt buộc), 503 đang khởi động. Mỗi response có header `X-Latency-ms`.
- **Log** (`logs/api.log`): chỉ request_id, PD, điểm, band, quyết định, version, latency; không log thông tin cá nhân. API key đọc từ biến môi trường.

```bash
python scripts/build_online_store.py                        # ~2 phút, 411 MB
$env:API_KEY="demo-key"; uvicorn app:app --port 8000        # PowerShell (bash: API_KEY=demo-key uvicorn ...)
python scripts/latency_test.py                              # 200 request liên tiếp
python -m pytest -q tests/                                  # 14 passed (gồm parity API – batch)
```

Kết quả kiểm tra:

- Parity API – batch: 200 hồ sơ application_test gửi qua API cho điểm giống hệt batch, PD lệch < 1e-6 (API làm tròn PD 6 chữ số).
- Độ trễ trên máy cá nhân (200 request liên tiếp): p50 ≈ 92 ms, p95 ≈ 106 ms, p99 ≈ 120 ms. Thời gian chủ yếu ở bước ghép feature (~25 ms) và mô hình 1.431 cây + hiệu chỉnh (~27 ms).

**Docker**: `Dockerfile` cài thư viện tối thiểu (`requirements-api.txt`), copy code, mô hình, MLflow và online store, rồi chạy `scripts/relocate_mlflow.py` để đổi đường dẫn artifact trong `mlflow.db` sang `/app` (MLflow lưu đường dẫn tuyệt đối của máy đăng ký mô hình).

```bash
docker build -t a-score-api:1 .
docker run -p 8000:8000 -e API_KEY=demo-key a-score-api:1
```

**Đưa version mới vào production**: chạy song song model mới ở shadow mode, rồi champion–challenger trên một phần nhỏ lưu lượng; khi đạt thì chuyển alias `champion` sang version mới (`client.set_registered_model_alias`), lỗi thì chuyển lại version cũ. Code không cần sửa vì API luôn load `a_score@champion`.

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
│   ├── m4_decision.ipynb
│   └── m5_pipeline.ipynb
├── models/
│   ├── lgbm_a_score.pkl
│   ├── calibrated_model.pkl
│   ├── model_meta.json
│   ├── eval_report.json
│   └── decision_policy.json
├── reports/           # bảng kết quả của m3
├── docs/
│   └── feature_list.md
├── src/credit/        # features.py, scoring.py, validate.py, online.py
├── scripts/
│   ├── make_feature_list.py
│   ├── register_model.py
│   ├── score_batch.py
│   ├── make_parity_ref.py
│   ├── build_online_store.py
│   ├── latency_test.py
│   └── relocate_mlflow.py
├── app.py             # API FastAPI
├── Dockerfile, .dockerignore, requirements-api.txt
├── tests/             # test_parity.py, test_validate.py, test_api.py
├── output/            # kết quả chấm batch (không đưa lên repo)
├── logs/              # log batch (không đưa lên repo)
└── mlflow.db, mlruns/ # MLflow registry (không đưa lên repo)
```
