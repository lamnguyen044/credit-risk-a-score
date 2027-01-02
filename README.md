# Home Credit A-Score

Hệ thống chấm điểm tín dụng tại thời điểm khách nộp đơn vay, xây dựng trên bộ dữ liệu [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk). Với mỗi hồ sơ, hệ thống ước tính xác suất vỡ nợ (PD), đổi sang điểm và đề xuất quyết định: **duyệt**, **thẩm định thủ công** hoặc **từ chối**.

Dự án đi trọn quy trình, từ dữ liệu thô đến mô hình chạy được như một dịch vụ:

- **Mô hình**: LightGBM với 386 biến, tạo từ hồ sơ vay và lịch sử tín dụng của khách, có hiệu chỉnh xác suất.
- **Chính sách duyệt vay**: thang điểm, nhóm điểm và ngưỡng duyệt chọn theo điểm hoà vốn.
- **Vận hành**: chấm hàng loạt bằng một lệnh, hoặc chấm từng hồ sơ qua API đóng gói bằng Docker.

## Kiến trúc

![Kiến trúc hệ thống](docs/architecture.png)

| Khối | Cách hoạt động |
|---|---|
| **Data & Feature** | 7 bảng dữ liệu được gộp về cấp khách hàng. Feature lịch sử của 353.895 khách được tính sẵn và lưu trong online feature store để API tra cứu nhanh. |
| **Training** | Huấn luyện và hiệu chỉnh mô hình, rồi đăng ký lên MLflow. Phiên bản đang dùng được gắn alias `champion`. |
| **Serving** | Batch và API cùng nạp mô hình `champion`. Batch ghi kết quả ra file parquet, API trả kết quả ngay cho hệ thống nộp đơn. |

Huấn luyện, batch và API dùng chung một bộ code tạo biến (`src/credit/features.py`), nên một hồ sơ có cùng kết quả dù được chấm ở đâu. Muốn đổi mô hình chỉ cần chuyển alias `champion` sang phiên bản khác rồi khởi động lại API (bản Docker cần build lại image vì mô hình nằm trong image), không phải sửa code.

Bản sơ đồ chỉnh sửa được: [`docs/architecture.excalidraw`](docs/architecture.excalidraw) (mở bằng excalidraw.com).

## Kết quả

### Chất lượng mô hình

| Tập | Số hồ sơ | Tỷ lệ nợ xấu | PD trung bình | AUC | Gini | KS |
|---|---|---|---|---|---|---|
| Valid | 49.201 | 8,11% | 8,11% | 0,790 | 0,579 | 0,438 |
| Test | 49.201 | 8,11% | 8,13% | 0,788 | 0,577 | 0,441 |
| OOT | 61.502 | 7,94% | 8,09% | 0,792 | 0,584 | 0,450 |

PD trung bình sát với tỷ lệ nợ xấu thực tế, nên dùng được để tính lợi nhuận và chọn ngưỡng duyệt.

### Đối chiếu trên Kaggle

Dự đoán cho 48.744 hồ sơ `application_test` ([`submission.csv`](submission.csv)) được nộp lên Kaggle (Late Submission) để kiểm tra trên tập có nhãn ẩn:

| Tập | AUC | Gini |
|---|---|---|
| OOT | 0,7918 | 0,584 |
| Kaggle Public | 0,7885 | 0,577 |
| Kaggle Private | 0,7849 | 0,570 |

AUC Private chỉ thấp hơn OOT 0,007, nên kết quả đánh giá nội bộ không bị lạc quan quá mức.

![Điểm Kaggle](docs/kaggle_submission.png)

### Chính sách duyệt vay

| Điểm | PD | Quyết định |
|---|---|---|
| Từ 517 | Đến 26,3% | Duyệt |
| 508–516 | 26,3%–33% | Thẩm định thủ công |
| Dưới 508 | Trên 33% | Từ chối |

Trên tập test, ngưỡng 517 duyệt 94,3% hồ sơ, tỷ lệ nợ xấu của nhóm được duyệt là 6,34% (OOT 6,26%).

### Vận hành

| Kiểm tra | Kết quả |
|---|---|
| Điểm batch so với notebook | 1.000 hồ sơ: điểm giống hệt, PD lệch dưới 1e-6 |
| Điểm API so với batch | 200 hồ sơ: điểm giống hệt, PD lệch dưới 1e-6 |
| Độ ổn định của điểm (PSI, train so với application_test) | 0,005 |
| Độ trễ API trên máy cá nhân (200 request liên tiếp) | p50 ≈ 92 ms, p95 ≈ 106 ms, p99 ≈ 120 ms |
| Độ trễ API trong Docker (200 request liên tiếp) | p50 ≈ 87 ms, p95 ≈ 117 ms, p99 ≈ 139 ms |

## Phương pháp

### Dữ liệu và tạo biến

Biến được tạo từ hồ sơ vay hiện tại, khoản vay ở tổ chức khác, đơn vay cũ, lịch sử trả góp và thẻ tín dụng. Các bảng lịch sử được tổng hợp theo nhiều khoảng thời gian (3, 6, 12, 24 tháng và toàn bộ) và theo loại khoản vay; bước này nâng Gini OOT từ 0,569 lên 0,584.

Biến được lọc theo tỷ lệ thiếu, khả năng phân biệt (IV), độ ổn định (PSI) và tương quan. Ý nghĩa của từng biến: [`docs/feature_list.md`](docs/feature_list.md).

OOT là 20% hồ sơ có `SK_ID_CURR` lớn nhất; phần còn lại chia train/valid/test theo tỷ lệ 60/20/20. Bộ dữ liệu không có ngày nộp đơn, nên OOT ở đây chỉ mô phỏng dữ liệu tương lai và chưa kiểm chứng được là đúng theo thời gian. Chi tiết: [`m1_notes.md`](m1_notes.md).

### Mô hình

LightGBM huấn luyện có early stopping trên tập valid, sau đó hiệu chỉnh PD bằng phương pháp Platt. Mô hình được đánh giá bằng AUC, Gini, KS, bảng gain và tỷ lệ nợ xấu thực tế so với dự báo theo từng nhóm điểm.

### Điểm và ngưỡng duyệt

- **Thang điểm**: 600 điểm ứng với odds 50:1, cứ thêm 20 điểm thì odds tăng gấp đôi.
- **Ngưỡng duyệt**: duyệt khi lợi nhuận kỳ vọng dương. Với giả định doanh thu 25% và tổn thất khi vỡ nợ (LGD) 70% số tiền vay, điểm hoà vốn là PD = 0,25 / (0,25 + 0,70) = 26,3%, tương ứng 517 điểm.
- **Kiểm chứng**: quét lợi nhuận từng điểm cũng cho kết quả tối ưu 517 trên cả test và OOT; bootstrap 300 lần cho khoảng 514–518.

Doanh thu và LGD là giả định, không có trong dữ liệu. Khi hai con số này thay đổi thì ngưỡng duyệt cũng thay đổi.

## Cài đặt và chạy

### 1. Chuẩn bị

```bash
pip install -r requirements.txt
```

Tải dữ liệu từ [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) và giải nén các file `.csv` vào thư mục `data/`.

### 2. Huấn luyện

Chạy lần lượt các notebook, mỗi notebook dùng kết quả của notebook trước:

| Notebook | Nội dung |
|---|---|
| `m1_features.ipynb` | Khám phá dữ liệu, tạo và lọc biến |
| `m2_model.ipynb` | Chọn biến, huấn luyện LightGBM |
| `m3_evaluation.ipynb` | Đánh giá và hiệu chỉnh xác suất |
| `m4_decision.ipynb` | Thang điểm, lợi nhuận, ngưỡng duyệt |

Sau đó đăng ký mô hình lên MLflow:

```bash
python scripts/register_model.py
mlflow ui --backend-store-uri sqlite:///mlflow.db     # xem tại http://127.0.0.1:5000
```

### 3. Chấm điểm hàng loạt

```bash
python scripts/score_batch.py --run-date 20270102     # khoảng 90 giây
```

Kết quả nằm ở `output/scores_<ngày>.parquet`, gồm PD, điểm, nhóm điểm, quyết định và phiên bản mô hình. Script kiểm tra dữ liệu đầu vào trước khi chấm và dừng nếu có lỗi như trùng ID hoặc thu nhập không hợp lệ. Có thể đặt lịch chạy hằng ngày bằng cron hoặc Task Scheduler.

### 4. API chấm điểm

```bash
python scripts/build_online_store.py                  # tạo online feature store, khoảng 2 phút
```

Chạy bằng Docker:

```bash
docker build -t a-score-api:1 .
docker run --rm -p 8000:8000 -e API_KEY=demo-key a-score-api:1
```

Hoặc chạy trực tiếp (PowerShell):

```powershell
$env:API_KEY="demo-key"; uvicorn app:app --port 8000
```

| Endpoint | Chức năng |
|---|---|
| `POST /score` | Chấm một hồ sơ. Cần header `x-api-key`; trả về `request_id`, `pd`, `score`, `band`, `decision`, `model_version` |
| `GET /health` | Kiểm tra API và phiên bản mô hình đang dùng |

Ví dụ kết quả:

```json
{"request_id": "c1f16abd-c048-4468-8b86-034e35fe8ff3", "pd": 0.140348, "score": 539,
 "band": "520-539", "decision": "approve", "model_version": "1"}
```

API trả mã 401 khi sai key, 422 khi dữ liệu không hợp lệ. Khách chưa có lịch sử tín dụng vẫn chấm được. Log không chứa thông tin cá nhân. Tài liệu API tự động: http://localhost:8000/docs.

### 5. Kiểm thử

```bash
python scripts/make_parity_ref.py                     # chuẩn bị 1.000 hồ sơ đối chiếu
python scripts/score_batch.py --run-date parity --input tests/parity_input.csv
python -m pytest -q tests/
python scripts/latency_test.py                        # đo độ trễ, cần API đang chạy
```

Các test cần online feature store và một lần chấm batch ở các bước trên. `notebooks/m5_pipeline.ipynb` chạy và kiểm tra toàn bộ phần vận hành, có sẵn kết quả để xem.

## Cấu trúc thư mục

```
├── app.py               # API FastAPI
├── Dockerfile
├── src/credit/          # code dùng chung: tạo biến, tính điểm, kiểm tra dữ liệu
├── scripts/             # đăng ký mô hình, chấm batch, tạo online store, đo độ trễ
├── notebooks/           # m1–m4 huấn luyện, m5 kiểm tra vận hành
├── tests/
├── models/              # mô hình, chính sách duyệt vay, báo cáo đánh giá
├── features/            # danh sách biến và kiểu dữ liệu
├── reports/             # bảng kết quả đánh giá
└── docs/                # sơ đồ kiến trúc, ý nghĩa các biến
```

Dữ liệu gốc, online feature store, MLflow registry, log và kết quả chấm không được đưa lên repo; tất cả tạo lại được bằng các bước ở trên.
