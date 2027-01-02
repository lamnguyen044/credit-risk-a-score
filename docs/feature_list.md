# Danh sách biến của mô hình A-score

> File tự sinh bởi `scripts/make_feature_list.py` (chạy ở cuối `m2_model.ipynb`). Không sửa tay.

- Ngày cập nhật: 2027-01-02
- Mô hình: LightGBM, train ngày 2026-12-28, 1431 cây
- Số biến: **386** (370 biến số, 16 biến phân loại)
- Gini: train 0.7171 / valid 0.5792 / OOT 0.5836

## Cách đọc

**Các cột trong bảng**

- **Gain %**: biến đóng góp bao nhiêu phần vào mô hình, cộng tất cả các biến là 100%. Càng cao càng quan trọng.
- **IV**: một mình biến đó phân biệt khách trả tốt và khách vỡ nợ tốt đến đâu. Càng cao càng tốt.
- **PSI**: dữ liệu của biến có thay đổi nhiều giữa lúc train và tập application_test không. Dưới 0.1 là ổn định.
- **Miss**: bao nhiêu phần trăm khách không có thông tin này (tính trên tập train).

**Các quy ước trong phần ý nghĩa**

- *"Cách đây"* và *"gần nhất"* đều tính lùi từ ngày khách nộp đơn vay lần này.
- Biến có chữ `DAYS` nói về thời điểm trong quá khứ được lưu bằng **số âm**: -30 nghĩa là cách đây 30 ngày. Vì vậy với các biến này, `MAX` là lần gần đây nhất, `MIN` là lần lâu nhất.
- *"Xét: ..."* cho biết biến được tính trên những khoản vay (hoặc kỳ trả, hoặc tháng) nào và trong khoảng thời gian nào.

**Cách đọc tên biến dài**, ví dụ `BURG_12M_CARD_AMT_CREDIT_SUM_DEBT_SUM`

| Phần của tên | Nghĩa |
|---|---|
| `BURG` | Dữ liệu lấy từ đâu: `BURG` vay ở nơi khác, `PREVG` đơn vay cũ, `INSG` các kỳ trả góp, `POSG` tình trạng trả góp từng tháng, `CCG` thẻ tín dụng |
| `12M` | Khoảng thời gian: `3M`, `6M`, `12M`, `24M` là số tháng gần nhất, `ALL` là từ trước đến nay |
| `CARD` | Loại được xét: ở đây là thẻ tín dụng. `ALL` là tất cả, `ACTIVE` / `ACT` còn hiệu lực, `CLOSED` đã đóng, `APPR` được duyệt, `REF` bị từ chối, `CONS` vay tiêu dùng / mua hàng trả góp, `CASH` vay tiền mặt, `REV` vay theo hạn mức |
| `AMT_CREDIT_SUM_DEBT` | Thông tin được đo: ở đây là số tiền còn nợ |
| `SUM` | Cách tính: `SUM` cộng lại, `MEAN` trung bình, `MAX` lớn nhất, `MIN` nhỏ nhất, `CNT` đếm số lượng |

Ghép lại: *tổng số tiền khách còn nợ ở các thẻ tín dụng mở tại nơi khác trong 12 tháng gần nhất*.

## Tổng quan theo nhóm

| Nhóm | Số biến | Gain % |
|---|---|---|
| 1. Điểm tín dụng bên ngoài | 6 | 31.7 |
| 2. Hồ sơ vay hiện tại (application) | 23 | 10.8 |
| 3. Đơn vay cũ tại Home Credit (previous_application) | 97 | 15.7 |
| 4. Lịch sử trả góp (installments_payments) | 51 | 9.6 |
| 5. Khoản vay tại tổ chức khác (bureau) | 135 | 15.7 |
| 6. Thẻ tín dụng (credit_card_balance) | 48 | 4.4 |
| 7. Vay mua hàng trả góp (POS_CASH_balance) | 10 | 2.1 |
| 8. Biến phân loại | 16 | 10.0 |

## 1. Điểm tín dụng bên ngoài

Điểm do các tổ chức bên ngoài chấm cho khách, nằm trong khoảng 0 đến 1. Điểm càng cao thì khách càng ít rủi ro.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `EXT_MEAN` | Điểm tín dụng trung bình của khách, lấy từ 3 nguồn bên ngoài | 18.51 | 0.599 | 0.012 | 0% |
| 2 | `EXT_MIN` | Điểm thấp nhất trong 3 điểm tín dụng bên ngoài (nguồn đánh giá khách xấu nhất) | 6.15 | 0.459 | 0.016 | 0% |
| 3 | `EXT_MAX` | Điểm cao nhất trong 3 điểm tín dụng bên ngoài (nguồn đánh giá khách tốt nhất) | 2.43 | 0.441 | 0.004 | 0% |
| 4 | `EXT_SOURCE_3` | Điểm tín dụng do nguồn bên ngoài thứ 3 chấm | 2.36 | 0.326 | 0.006 | 20% |
| 5 | `EXT_SOURCE_1` | Điểm tín dụng do nguồn bên ngoài thứ 1 chấm | 1.28 | 0.159 | 0.006 | 57% |
| 6 | `EXT_SOURCE_2` | Điểm tín dụng do nguồn bên ngoài thứ 2 chấm | 1.01 | 0.300 | 0.011 | 0% |

## 2. Hồ sơ vay hiện tại (application)

Thông tin khách khai khi nộp đơn lần này: khoản vay, công việc, nơi ở. Các biến về tòa nhà đã được quy về thang 0 đến 1, nên chỉ dùng để so sánh cao hay thấp, không phải số mét vuông hay số tầng thật.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CREDIT_GOODS` | Số tiền vay gấp mấy lần giá món hàng định mua (1 = vay đúng bằng giá hàng; 1,2 = vay nhiều hơn giá hàng 20%) | 1.70 | 0.075 | 0.075 | 0% |
| 2 | `AMT_ANNUITY` | Số tiền khách phải trả mỗi kỳ cho khoản vay lần này | 1.46 | 0.032 | 0.033 | 0% |
| 3 | `EMPLOYED_YEARS` | Khách đã làm công việc hiện tại được bao nhiêu năm | 1.41 | 0.110 | 0.009 | 18% |
| 4 | `AMT_GOODS_PRICE` | Giá món hàng mà khách vay tiền để mua | 1.25 | 0.097 | 0.082 | 0% |
| 5 | `AGE` | Tuổi của khách | 0.88 | 0.081 | 0.001 | 0% |
| 6 | `OWN_CAR_AGE` | Ô tô của khách đã bao nhiêu năm tuổi (trống nếu không có xe) | 0.66 | 0.020 | 0.017 | 66% |
| 7 | `DAYS_ID_PUBLISH` | Khách đổi giấy tờ tùy thân lần gần nhất cách đây bao nhiêu ngày | 0.61 | 0.042 | 0.067 | 0% |
| 8 | `REGION_POPULATION_RELATIVE` | Nơi khách sống đông dân đến mức nào (càng cao càng đông) | 0.54 | 0.040 | 0.004 | 0% |
| 9 | `DAYS_LAST_PHONE_CHANGE` | Khách đổi số điện thoại lần gần nhất cách đây bao nhiêu ngày | 0.36 | 0.049 | 0.051 | 0% |
| 10 | `DAYS_REGISTRATION` | Khách thay đổi thông tin đăng ký lần gần nhất cách đây bao nhiêu ngày | 0.34 | 0.030 | 0.002 | 0% |
| 11 | `YEARS_BEGINEXPLUATATION_AVG` | Tòa nhà khách ở được đưa vào sử dụng lâu hay mới | 0.28 | 0.031 | 0.003 | 49% |
| 12 | `REGION_RATING_CLIENT_W_CITY` | Home Credit xếp hạng khu vực khách sống là 1, 2 hay 3, có xét thêm thành phố | 0.25 | 0.053 | 0.002 | 0% |
| 13 | `FLAG_DOCUMENT_3` | Khách có nộp giấy tờ số 3 không (1 = có, 0 = không; bộ dữ liệu không nói đó là giấy tờ gì) | 0.24 | 0.028 | 0.032 | 0% |
| 14 | `TOTALAREA_MODE` | Tổng diện tích tòa nhà khách ở lớn hay nhỏ | 0.17 | 0.037 | 0.003 | 48% |
| 15 | `APARTMENTS_AVG` | Căn hộ trong tòa nhà khách ở rộng hay hẹp | 0.16 | 0.035 | 0.003 | 51% |
| 16 | `BASEMENTAREA_AVG` | Tầng hầm của tòa nhà khách ở rộng hay hẹp | 0.12 | 0.024 | 0.002 | 59% |
| 17 | `ENTRANCES_AVG` | Tòa nhà khách ở có nhiều hay ít lối vào | 0.11 | 0.029 | 0.001 | 50% |
| 18 | `NONLIVINGAREA_AVG` | Phần diện tích không dùng để ở trong tòa nhà của khách lớn hay nhỏ | 0.08 | 0.023 | 0.000 | 55% |
| 19 | `REG_CITY_NOT_LIVE_CITY` | Khách đang sống ở thành phố khác với địa chỉ thường trú (1 = khác, 0 = giống) | 0.06 | 0.022 | 0.000 | 0% |
| 20 | `ELEVATORS_AVG` | Tòa nhà khách ở có nhiều hay ít thang máy | 0.06 | 0.033 | 0.003 | 53% |
| 21 | `FLOORSMAX_AVG` | Tòa nhà khách ở cao hay thấp (số tầng) | 0.06 | 0.039 | 0.004 | 50% |
| 22 | `REG_CITY_NOT_WORK_CITY` | Khách làm việc ở thành phố khác với địa chỉ thường trú (1 = khác, 0 = giống) | 0.00 | 0.032 | 0.000 | 0% |
| 23 | `DAYS_EMPLOYED_ANOM` | Khách không có số ngày đi làm hợp lệ, thường là người nghỉ hưu hoặc không đi làm (1 = đúng, 0 = không) | 0.00 | 0.029 | 0.001 | 0% |

## 3. Đơn vay cũ tại Home Credit (previous_application)

Khách đã từng nộp đơn vay ở Home Credit như thế nào: xin bao nhiêu, được duyệt hay bị từ chối, từ bao giờ.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `PREV_PAY_RATIO_MEAN` | Ở các khoản vay cũ được duyệt, khách phải trả lại tổng cộng gấp mấy lần số tiền vay, tính trung bình (1,2 = vay 10 triệu, trả 12 triệu) | 1.33 | 0.055 | 0.002 | 6% |
| 2 | `PREV_REFUSED_RATE` | Trong các đơn vay cũ, bao nhiêu phần bị từ chối (0,25 = cứ 4 đơn thì 1 đơn bị từ chối) | 0.77 | 0.068 | 0.003 | 5% |
| 3 | `PREVG_ALL_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: mọi đơn vay cũ, từ trước đến nay* | 0.58 | 0.068 | 0.003 | 6% |
| 4 | `PREV_RATE_LAST` | Lãi suất một năm của khoản vay được duyệt gần đây nhất (ước tính) | 0.43 | 0.067 | 0.016 | 6% |
| 5 | `PREV_RATE_MIN` | Lãi suất một năm thấp nhất trong các khoản vay cũ được duyệt (ước tính) | 0.42 | 0.066 | 0.015 | 6% |
| 6 | `PREVG_ALL_CONS_AMT_ANNUITY_MAX` | Đơn có tiền trả góp cao nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.40 | 0.039 | 0.014 | 13% |
| 7 | `PREVG_ALL_APPR_AMT_ANNUITY_SUM` | Cộng tiền trả góp mỗi kỳ của tất cả các đơn. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.38 | 0.029 | 0.029 | 0% |
| 8 | `PREVG_ALL_APPR_AMT_DOWN_PAYMENT_SUM` | Cộng tất cả các đơn, khách đã trả trước bao nhiêu tiền. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.34 | 0.046 | 0.003 | 0% |
| 9 | `PREVG_24M_CASH_CNT_PAYMENT_MEAN` | Trung bình mỗi đơn kéo dài bao nhiêu kỳ trả góp. *Xét: đơn vay tiền mặt cũ, có kết quả trong 24 tháng gần nhất* | 0.34 | 0.027 | 0.004 | 61% |
| 10 | `PREVG_ALL_CONS_AMT_APPLICATION_MAX` | Đơn xin vay nhiều nhất là bao nhiêu tiền. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.27 | 0.035 | 0.012 | 12% |
| 11 | `PREVG_ALL_APPR_AMT_ANNUITY_MEAN` | Trung bình mỗi đơn có tiền trả góp một kỳ là bao nhiêu. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.27 | 0.032 | 0.010 | 6% |
| 12 | `PREVG_ALL_CONS_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.27 | 0.046 | 0.004 | 12% |
| 13 | `PREV_FIRST_DAYS` | Đơn vay đầu tiên của khách tại Home Credit cách đây bao nhiêu ngày (khách quen lâu hay mới) | 0.26 | 0.043 | 0.029 | 5% |
| 14 | `PREVG_ALL_ALL_DAYS_DECISION_MEAN` | Trung bình các đơn có kết quả cách đây bao nhiêu ngày. *Xét: mọi đơn vay cũ, từ trước đến nay* | 0.25 | 0.043 | 0.019 | 5% |
| 15 | `PREVG_12M_APPR_AMT_ANNUITY_MAX` | Đơn có tiền trả góp cao nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay cũ được duyệt, có kết quả trong 12 tháng gần nhất* | 0.25 | 0.022 | 0.009 | 60% |
| 16 | `PREVG_ALL_APPR_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.25 | 0.034 | 0.033 | 0% |
| 17 | `PREVG_ALL_APPR_AMT_ANNUITY_MAX` | Đơn có tiền trả góp cao nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.24 | 0.033 | 0.010 | 6% |
| 18 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.24 | 0.063 | 0.004 | 26% |
| 19 | `PREVG_ALL_CONS_AMT_APPLICATION_MEAN` | Trung bình mỗi đơn khách xin vay bao nhiêu tiền. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.24 | 0.030 | 0.013 | 12% |
| 20 | `PREVG_ALL_REF_DAYS_DECISION_MAX` | Đơn gần đây nhất có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.24 | 0.063 | 0.055 | 67% |
| 21 | `PREVG_ALL_CONS_DAYS_DECISION_MEAN` | Trung bình các đơn có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.23 | 0.020 | 0.011 | 12% |
| 22 | `PREVG_ALL_CONS_AMT_APPLICATION_SUM` | Cộng tất cả các đơn, khách đã xin vay bao nhiêu tiền. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.23 | 0.028 | 0.017 | 0% |
| 23 | `PREVG_ALL_CONS_AMT_DOWN_PAYMENT_MEAN` | Trung bình mỗi đơn khách trả trước bao nhiêu tiền. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.22 | 0.034 | 0.008 | 12% |
| 24 | `PREVG_ALL_APPR_AMT_APPLICATION_MAX` | Đơn xin vay nhiều nhất là bao nhiêu tiền. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.22 | 0.035 | 0.013 | 6% |
| 25 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.22 | 0.040 | 0.006 | 26% |
| 26 | `PREVG_ALL_CONS_AMT_ANNUITY_MEAN` | Trung bình mỗi đơn có tiền trả góp một kỳ là bao nhiêu. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.22 | 0.032 | 0.015 | 13% |
| 27 | `PREVG_24M_APPR_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay cũ được duyệt, có kết quả trong 24 tháng gần nhất* | 0.21 | 0.028 | 0.013 | 30% |
| 28 | `PREV_RATE_MEAN` | Lãi suất một năm trung bình của các khoản vay cũ được duyệt (ước tính) | 0.21 | 0.057 | 0.011 | 6% |
| 29 | `PREVG_ALL_APPR_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.21 | 0.050 | 0.008 | 6% |
| 30 | `PREV_APPROVED_RATE` | Trong các đơn vay cũ, bao nhiêu phần được duyệt (0,75 = cứ 4 đơn thì 3 đơn được duyệt) | 0.20 | 0.064 | 0.014 | 5% |
| 31 | `PREVG_ALL_REV_DAYS_DECISION_MAX` | Đơn gần đây nhất có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay theo hạn mức cũ, từ trước đến nay* | 0.19 | 0.036 | 0.199 | 66% |
| 32 | `PREVG_ALL_CONS_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.18 | 0.026 | 0.004 | 12% |
| 33 | `PREVG_ALL_APPR_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.18 | 0.027 | 0.002 | 6% |
| 34 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: mọi đơn vay cũ, có kết quả trong 12 tháng gần nhất* | 0.17 | 0.041 | 0.017 | 53% |
| 35 | `PREVG_ALL_ALL_AMT_DOWN_PAYMENT_SUM` | Cộng tất cả các đơn, khách đã trả trước bao nhiêu tiền. *Xét: mọi đơn vay cũ, từ trước đến nay* | 0.17 | 0.040 | 0.003 | 0% |
| 36 | `PREVG_ALL_CONS_AMT_ANNUITY_SUM` | Cộng tiền trả góp mỗi kỳ của tất cả các đơn. *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.17 | 0.032 | 0.017 | 0% |
| 37 | `PREVG_24M_CONS_AMT_APPLICATION_MIN` | Đơn xin vay ít nhất là bao nhiêu tiền. *Xét: đơn vay mua hàng trả góp cũ, có kết quả trong 24 tháng gần nhất* | 0.17 | 0.021 | 0.004 | 51% |
| 38 | `PREVG_ALL_ALL_AMT_ANNUITY_MIN` | Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu. *Xét: mọi đơn vay cũ, từ trước đến nay* | 0.16 | 0.020 | 0.009 | 5% |
| 39 | `PREVG_24M_APPR_AMT_ANNUITY_MEAN` | Trung bình mỗi đơn có tiền trả góp một kỳ là bao nhiêu. *Xét: đơn vay cũ được duyệt, có kết quả trong 24 tháng gần nhất* | 0.16 | 0.025 | 0.002 | 29% |
| 40 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.15 | 0.062 | 0.009 | 70% |
| 41 | `PREVG_24M_ALL_AMT_ANNUITY_MIN` | Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu. *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.14 | 0.031 | 0.011 | 26% |
| 42 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay tiền mặt cũ, từ trước đến nay* | 0.14 | 0.053 | 0.006 | 51% |
| 43 | `PREVG_24M_ALL_CNT_PAYMENT_SUM` | Cộng số kỳ phải trả của tất cả các đơn. *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.14 | 0.024 | 0.002 | 0% |
| 44 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.13 | 0.026 | 0.019 | 26% |
| 45 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: mọi đơn vay cũ, có kết quả trong 12 tháng gần nhất* | 0.13 | 0.031 | 0.015 | 53% |
| 46 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay tiền mặt cũ, từ trước đến nay* | 0.13 | 0.049 | 0.001 | 51% |
| 47 | `PREVG_ALL_APPR_AMT_APPLICATION_MEAN` | Trung bình mỗi đơn khách xin vay bao nhiêu tiền. *Xét: đơn vay cũ được duyệt, từ trước đến nay* | 0.13 | 0.023 | 0.012 | 6% |
| 48 | `PREVG_24M_APPR_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay cũ được duyệt, có kết quả trong 24 tháng gần nhất* | 0.13 | 0.031 | 0.013 | 30% |
| 49 | `PREVG_24M_CONS_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay mua hàng trả góp cũ, có kết quả trong 24 tháng gần nhất* | 0.13 | 0.025 | 0.004 | 51% |
| 50 | `PREVG_ALL_REF_DAYS_DECISION_MIN` | Đơn cũ nhất có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.12 | 0.056 | 0.056 | 67% |
| 51 | `PREVG_24M_CASH_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay tiền mặt cũ, có kết quả trong 24 tháng gần nhất* | 0.12 | 0.054 | 0.009 | 61% |
| 52 | `PREVG_24M_REF_AMT_APPLICATION_MIN` | Đơn xin vay ít nhất là bao nhiêu tiền. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.11 | 0.066 | 0.011 | 78% |
| 53 | `PREVG_ALL_ALL_CNT_PAYMENT_MAX` | Đơn vay dài nhất kéo dài bao nhiêu kỳ trả góp. *Xét: mọi đơn vay cũ, từ trước đến nay* | 0.11 | 0.021 | 0.002 | 5% |
| 54 | `PREVG_12M_CASH_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay tiền mặt cũ, có kết quả trong 12 tháng gần nhất* | 0.11 | 0.025 | 0.032 | 77% |
| 55 | `PREVG_24M_REF_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.10 | 0.056 | 0.016 | 0% |
| 56 | `PREVG_12M_ALL_AMT_ANNUITY_MIN` | Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu. *Xét: mọi đơn vay cũ, có kết quả trong 12 tháng gần nhất* | 0.10 | 0.021 | 0.025 | 54% |
| 57 | `PREVG_ALL_REF_AMT_APPLICATION_MIN` | Đơn xin vay ít nhất là bao nhiêu tiền. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.10 | 0.050 | 0.011 | 67% |
| 58 | `PREVG_12M_REF_DAYS_DECISION_MIN` | Đơn cũ nhất có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay cũ bị từ chối, có kết quả trong 12 tháng gần nhất* | 0.09 | 0.045 | 0.045 | 85% |
| 59 | `PREVG_ALL_CONS_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay mua hàng trả góp cũ, từ trước đến nay* | 0.09 | 0.021 | 0.015 | 0% |
| 60 | `PREVG_24M_REF_AMT_ANNUITY_MAX` | Đơn có tiền trả góp cao nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.09 | 0.048 | 0.007 | 80% |
| 61 | `PREVG_ALL_REF_AMT_ANNUITY_MIN` | Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.08 | 0.036 | 0.006 | 70% |
| 62 | `PREVG_12M_CASH_CREDIT_APP_RATIO_MAX` | Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%). *Xét: đơn vay tiền mặt cũ, có kết quả trong 12 tháng gần nhất* | 0.08 | 0.036 | 0.086 | 77% |
| 63 | `PREVG_24M_REF_AMT_ANNUITY_MIN` | Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.08 | 0.050 | 0.012 | 80% |
| 64 | `PREVG_24M_REF_AMT_CREDIT_MAX` | Số tiền vay cuối cùng ghi trên đơn lớn nhất. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.07 | 0.059 | 0.009 | 78% |
| 65 | `PREVG_24M_REV_AMT_APPLICATION_MEAN` | Trung bình mỗi đơn khách xin vay bao nhiêu tiền. *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.07 | 0.032 | 0.064 | 77% |
| 66 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay tiền mặt cũ, từ trước đến nay* | 0.07 | 0.029 | 0.002 | 51% |
| 67 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.07 | 0.056 | 0.006 | 70% |
| 68 | `PREVG_24M_REV_AMT_CREDIT_MIN` | Số tiền vay cuối cùng ghi trên đơn nhỏ nhất. *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.07 | 0.033 | 0.081 | 77% |
| 69 | `PREVG_24M_ALL_CREDIT_APP_RATIO_SUM` | Lấy số tiền vay ghi trên đơn chia cho số tiền khách xin, rồi cộng các đơn lại (càng nhiều đơn thì tổng càng lớn). *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.07 | 0.032 | 0.005 | 0% |
| 70 | `PREVG_ALL_REV_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay theo hạn mức cũ, từ trước đến nay* | 0.07 | 0.021 | 0.033 | 0% |
| 71 | `PREVG_24M_CASH_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay tiền mặt cũ, có kết quả trong 24 tháng gần nhất* | 0.07 | 0.029 | 0.008 | 61% |
| 72 | `PREVG_24M_REV_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.06 | 0.031 | 0.025 | 0% |
| 73 | `PREVG_24M_REF_CREDIT_APP_RATIO_SUM` | Lấy số tiền vay ghi trên đơn chia cho số tiền khách xin, rồi cộng các đơn lại (càng nhiều đơn thì tổng càng lớn). *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.06 | 0.037 | 0.005 | 0% |
| 74 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: mọi đơn vay cũ, có kết quả trong 12 tháng gần nhất* | 0.06 | 0.023 | 0.012 | 53% |
| 75 | `PREVG_24M_REF_DAYS_DECISION_MIN` | Đơn cũ nhất có kết quả cách đây bao nhiêu ngày. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.06 | 0.058 | 0.088 | 78% |
| 76 | `PREVG_24M_REF_AMT_CREDIT_SUM` | Cộng số tiền vay cuối cùng ghi trên tất cả các đơn. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.05 | 0.046 | 0.010 | 0% |
| 77 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.05 | 0.046 | 0.009 | 70% |
| 78 | `PREVG_12M_REF_AMT_CREDIT_SUM` | Cộng số tiền vay cuối cùng ghi trên tất cả các đơn. *Xét: đơn vay cũ bị từ chối, có kết quả trong 12 tháng gần nhất* | 0.05 | 0.021 | 0.001 | 0% |
| 79 | `PREVG_24M_REV_AMT_APPLICATION_MAX` | Đơn xin vay nhiều nhất là bao nhiêu tiền. *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.05 | 0.033 | 0.022 | 77% |
| 80 | `PREVG_ALL_REF_AMT_ANNUITY_SUM` | Cộng tiền trả góp mỗi kỳ của tất cả các đơn. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.04 | 0.029 | 0.008 | 0% |
| 81 | `PREVG_24M_REF_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.04 | 0.052 | 0.008 | 80% |
| 82 | `PREVG_ALL_REF_CNT_PAYMENT_SUM` | Cộng số kỳ phải trả của tất cả các đơn. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.04 | 0.036 | 0.006 | 0% |
| 83 | `PREVG_24M_REV_AMT_APPLICATION_MIN` | Đơn xin vay ít nhất là bao nhiêu tiền. *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.04 | 0.031 | 0.007 | 77% |
| 84 | `PREVG_24M_REV_AMT_CREDIT_MAX` | Số tiền vay cuối cùng ghi trên đơn lớn nhất. *Xét: đơn vay theo hạn mức cũ, có kết quả trong 24 tháng gần nhất* | 0.04 | 0.035 | 0.033 | 77% |
| 85 | `PREVG_12M_REF_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay cũ bị từ chối, có kết quả trong 12 tháng gần nhất* | 0.04 | 0.031 | 0.000 | 0% |
| 86 | `PREVG_ALL_REF_DAYS_DECISION_SUM` | Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn). *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.03 | 0.036 | 0.011 | 0% |
| 87 | `PREVG_ALL_REF_CNT_PAYMENT_MIN` | Đơn vay ngắn nhất kéo dài bao nhiêu kỳ trả góp. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.03 | 0.040 | 0.005 | 70% |
| 88 | `PREVG_ALL_REF_CNT` | Khách có bao nhiêu đơn vay loại này. *Xét: đơn vay cũ bị từ chối, từ trước đến nay* | 0.02 | 0.045 | 0.006 | 0% |
| 89 | `PREVG_24M_REF_CNT_PAYMENT_MIN` | Đơn vay ngắn nhất kéo dài bao nhiêu kỳ trả góp. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.02 | 0.045 | 0.003 | 80% |
| 90 | `PREVG_6M_REF_AMT_APPLICATION_MEAN` | Trung bình mỗi đơn khách xin vay bao nhiêu tiền. *Xét: đơn vay cũ bị từ chối, có kết quả trong 6 tháng gần nhất* | 0.02 | 0.024 | 0.143 | 94% |
| 91 | `PREVG_24M_REF_CNT_PAYMENT_MAX` | Đơn vay dài nhất kéo dài bao nhiêu kỳ trả góp. *Xét: đơn vay cũ bị từ chối, có kết quả trong 24 tháng gần nhất* | 0.02 | 0.050 | 0.005 | 80% |
| 92 | `PREVG_12M_REF_CREDIT_APP_RATIO_SUM` | Lấy số tiền vay ghi trên đơn chia cho số tiền khách xin, rồi cộng các đơn lại (càng nhiều đơn thì tổng càng lớn). *Xét: đơn vay cũ bị từ chối, có kết quả trong 12 tháng gần nhất* | 0.01 | 0.026 | 0.000 | 0% |
| 93 | `PREVG_24M_ALL_CNT` | Khách có bao nhiêu đơn vay loại này. *Xét: mọi đơn vay cũ, có kết quả trong 24 tháng gần nhất* | 0.01 | 0.022 | 0.017 | 0% |
| 94 | `PREVG_ALL_REV_CNT` | Khách có bao nhiêu đơn vay loại này. *Xét: đơn vay theo hạn mức cũ, từ trước đến nay* | 0.01 | 0.021 | 0.014 | 0% |
| 95 | `PREVG_12M_REF_CNT_PAYMENT_SUM` | Cộng số kỳ phải trả của tất cả các đơn. *Xét: đơn vay cũ bị từ chối, có kết quả trong 12 tháng gần nhất* | 0.00 | 0.025 | 0.000 | 0% |
| 96 | `PREVG_ALL_REV_CREDIT_APP_RATIO_MIN` | Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin). *Xét: đơn vay theo hạn mức cũ, từ trước đến nay* | 0.00 | 0.026 | 0.005 | 81% |
| 97 | `PREVG_ALL_REV_CREDIT_APP_RATIO_MEAN` | Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn). *Xét: đơn vay theo hạn mức cũ, từ trước đến nay* | 0.00 | 0.027 | 0.001 | 81% |

## 4. Lịch sử trả góp (installments_payments)

Khách trả các kỳ góp cũ ở Home Credit ra sao: đúng hạn hay trễ, đủ hay thiếu tiền.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `INSG_24M_ALL_LATE_DAYS_MEAN` | Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.97 | 0.080 | 0.002 | 18% |
| 2 | `INSG_24M_ALL_DAYS_DIFF_MAX` | Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.62 | 0.086 | 0.004 | 18% |
| 3 | `INSG_3M_ALL_AMT_PAYMENT_MIN` | Kỳ khách trả ít tiền nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.48 | 0.056 | 0.004 | 48% |
| 4 | `INSG_12M_ALL_LATE_DAYS_MEAN` | Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.38 | 0.060 | 0.000 | 29% |
| 5 | `ANNUITY_TO_MAX_INST` | Tiền trả góp lần này gấp mấy lần kỳ trả lớn nhất khách từng phải trả (trên 1 = nặng hơn mọi kỳ trước đây) | 0.38 | 0.023 | 0.002 | 14% |
| 6 | `INSG_24M_ALL_IS_LATE_MEAN` | Bao nhiêu phần số kỳ bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.37 | 0.069 | 0.002 | 18% |
| 7 | `INSG_ALL_ALL_DAYS_DIFF_SUM` | Cộng số ngày trả sớm hoặc trễ của tất cả các kỳ (càng âm = càng hay trả sớm). *Xét: các kỳ trả góp, từ trước đến nay* | 0.37 | 0.044 | 0.020 | 0% |
| 8 | `INSG_ALL_ALL_IS_LATE_MEAN` | Bao nhiêu phần số kỳ bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ). *Xét: các kỳ trả góp, từ trước đến nay* | 0.36 | 0.054 | 0.008 | 5% |
| 9 | `INSG_24M_ALL_DAYS_DIFF_SUM` | Cộng số ngày trả sớm hoặc trễ của tất cả các kỳ (càng âm = càng hay trả sớm). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.34 | 0.036 | 0.009 | 0% |
| 10 | `INSG_ALL_ALL_AMT_INSTALMENT_MAX` | Kỳ phải trả nhiều nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, từ trước đến nay* | 0.31 | 0.030 | 0.013 | 5% |
| 11 | `INSG_6M_ALL_AMT_PAYMENT_MIN` | Kỳ khách trả ít tiền nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.31 | 0.056 | 0.003 | 40% |
| 12 | `INS_LATE_MEAN` | Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0), xét mọi kỳ từ trước đến nay | 0.30 | 0.044 | 0.010 | 5% |
| 13 | `INSG_24M_ALL_AMT_PAYMENT_MIN` | Kỳ khách trả ít tiền nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.30 | 0.052 | 0.004 | 18% |
| 14 | `INSG_3M_ALL_DAYS_DIFF_MEAN` | Trung bình khách trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.27 | 0.041 | 0.004 | 48% |
| 15 | `INSG_ALL_ALL_AMT_PAYMENT_MEAN` | Trung bình mỗi kỳ khách thực trả bao nhiêu tiền. *Xét: các kỳ trả góp, từ trước đến nay* | 0.27 | 0.022 | 0.014 | 5% |
| 16 | `INSG_3M_ALL_AMT_PAYMENT_MEAN` | Trung bình mỗi kỳ khách thực trả bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.26 | 0.032 | 0.005 | 48% |
| 17 | `INSG_12M_ALL_DAYS_DIFF_MAX` | Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.25 | 0.077 | 0.007 | 29% |
| 18 | `INSG_ALL_ALL_DAYS_DIFF_MEAN` | Trung bình khách trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). *Xét: các kỳ trả góp, từ trước đến nay* | 0.24 | 0.038 | 0.004 | 5% |
| 19 | `INSG_12M_ALL_AMT_PAYMENT_MIN` | Kỳ khách trả ít tiền nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.22 | 0.050 | 0.003 | 29% |
| 20 | `INS1000_DAYS_DIFF_MEAN` | Trong 1.000 ngày gần nhất, khách thường trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). Tính trung bình từng khoản vay trước, rồi trung bình các khoản | 0.21 | 0.037 | 0.003 | 14% |
| 21 | `INSG_ALL_ALL_AMT_PAYMENT_MIN` | Kỳ khách trả ít tiền nhất là bao nhiêu tiền. *Xét: các kỳ trả góp, từ trước đến nay* | 0.21 | 0.035 | 0.009 | 5% |
| 22 | `INSG_24M_ALL_DAYS_DIFF_MEAN` | Trung bình khách trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.21 | 0.038 | 0.001 | 18% |
| 23 | `INSG_6M_ALL_DAYS_DIFF_MAX` | Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn). *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.17 | 0.066 | 0.007 | 40% |
| 24 | `INS1000_DAYS_DIFF_MAX` | Trong 1.000 ngày gần nhất, ở khoản vay khách trả chậm nhất, trung bình mỗi kỳ trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ) | 0.16 | 0.046 | 0.005 | 14% |
| 25 | `INSG_12M_ALL_DAYS_DIFF_SUM` | Cộng số ngày trả sớm hoặc trễ của tất cả các kỳ (càng âm = càng hay trả sớm). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.16 | 0.029 | 0.001 | 0% |
| 26 | `INSG_ALL_ALL_DAYS_DIFF_MAX` | Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn). *Xét: các kỳ trả góp, từ trước đến nay* | 0.14 | 0.033 | 0.005 | 5% |
| 27 | `INSG_12M_ALL_DAYS_DIFF_MEAN` | Trung bình khách trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.14 | 0.034 | 0.004 | 29% |
| 28 | `INSG_12M_ALL_IS_LATE_MEAN` | Bao nhiêu phần số kỳ bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.13 | 0.050 | 0.001 | 29% |
| 29 | `INSG_6M_ALL_IS_LATE_MEAN` | Bao nhiêu phần số kỳ bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ). *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.12 | 0.044 | 0.003 | 40% |
| 30 | `INSG_6M_ALL_AMT_PAYMENT_MEAN` | Trung bình mỗi kỳ khách thực trả bao nhiêu tiền. *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.12 | 0.025 | 0.004 | 40% |
| 31 | `INSG_24M_ALL_LATE_DAYS_SUM` | Cộng tất cả các kỳ, khách đã trả trễ bao nhiêu ngày. *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.12 | 0.072 | 0.001 | 0% |
| 32 | `INSG_6M_ALL_LATE_DAYS_MEAN` | Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0). *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.11 | 0.047 | 0.001 | 40% |
| 33 | `INSG_ALL_ALL_IS_LATE_SUM` | Khách trả trễ bao nhiêu kỳ. *Xét: các kỳ trả góp, từ trước đến nay* | 0.10 | 0.025 | 0.001 | 0% |
| 34 | `INSG_3M_ALL_DAYS_DIFF_SUM` | Cộng số ngày trả sớm hoặc trễ của tất cả các kỳ (càng âm = càng hay trả sớm). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.09 | 0.028 | 0.000 | 0% |
| 35 | `INSG_12M_ALL_LATE_DAYS_SUM` | Cộng tất cả các kỳ, khách đã trả trễ bao nhiêu ngày. *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.09 | 0.061 | 0.001 | 0% |
| 36 | `INSG_3M_ALL_DAYS_DIFF_MAX` | Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.08 | 0.057 | 0.004 | 48% |
| 37 | `INSG_3M_ALL_LATE_DAYS_MEAN` | Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.05 | 0.028 | 0.000 | 48% |
| 38 | `INSG_ALL_ALL_LATE_DAYS_SUM` | Cộng tất cả các kỳ, khách đã trả trễ bao nhiêu ngày. *Xét: các kỳ trả góp, từ trước đến nay* | 0.05 | 0.031 | 0.004 | 0% |
| 39 | `INS180_LATE_MAX` | Trong 180 ngày gần nhất, lần trả trễ nặng nhất là bao nhiêu ngày | 0.05 | 0.049 | 0.001 | 40% |
| 40 | `INSG_12M_ALL_LATE_DAYS_MAX` | Lần trả trễ nặng nhất là bao nhiêu ngày (0 = chưa từng trễ). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.04 | 0.065 | 0.002 | 29% |
| 41 | `INSG_3M_ALL_LATE_DAYS_MAX` | Lần trả trễ nặng nhất là bao nhiêu ngày (0 = chưa từng trễ). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.02 | 0.030 | 0.000 | 48% |
| 42 | `INSG_3M_ALL_CNT` | Khách có bao nhiêu kỳ phải trả. *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.01 | 0.027 | 0.002 | 0% |
| 43 | `INSG_6M_ALL_LATE_DAYS_SUM` | Cộng tất cả các kỳ, khách đã trả trễ bao nhiêu ngày. *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.01 | 0.038 | 0.000 | 0% |
| 44 | `INSG_12M_ALL_IS_LATE_MAX` | Khách có trả trễ lần nào không (1 = có, 0 = không). *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.01 | 0.089 | 0.000 | 29% |
| 45 | `INSG_24M_ALL_IS_LATE_SUM` | Khách trả trễ bao nhiêu kỳ. *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.01 | 0.056 | 0.001 | 0% |
| 46 | `INSG_6M_ALL_IS_LATE_MAX` | Khách có trả trễ lần nào không (1 = có, 0 = không). *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.00 | 0.081 | 0.001 | 40% |
| 47 | `INSG_3M_ALL_IS_LATE_MAX` | Khách có trả trễ lần nào không (1 = có, 0 = không). *Xét: các kỳ trả góp, đến hạn trong 3 tháng gần nhất* | 0.00 | 0.067 | 0.000 | 48% |
| 48 | `INSG_6M_ALL_IS_LATE_SUM` | Khách trả trễ bao nhiêu kỳ. *Xét: các kỳ trả góp, đến hạn trong 6 tháng gần nhất* | 0.00 | 0.028 | 0.000 | 0% |
| 49 | `INSG_24M_ALL_IS_LATE_MAX` | Khách có trả trễ lần nào không (1 = có, 0 = không). *Xét: các kỳ trả góp, đến hạn trong 24 tháng gần nhất* | 0.00 | 0.076 | 0.000 | 18% |
| 50 | `INSG_12M_ALL_IS_LATE_SUM` | Khách trả trễ bao nhiêu kỳ. *Xét: các kỳ trả góp, đến hạn trong 12 tháng gần nhất* | 0.00 | 0.045 | 0.001 | 0% |
| 51 | `INSG_ALL_ALL_IS_LATE_MAX` | Khách có trả trễ lần nào không (1 = có, 0 = không). *Xét: các kỳ trả góp, từ trước đến nay* | 0.00 | 0.027 | 0.001 | 5% |

## 5. Khoản vay tại tổ chức khác (bureau)

Khách vay ở ngân hàng, tổ chức khác ra sao, theo dữ liệu của trung tâm tín dụng. Trong bảng gọi tắt là "nơi khác".

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `BUR_DEBT_RATIO` | Ở các khoản vay đang còn hiệu lực tại nơi khác, khách còn nợ bao nhiêu phần so với tổng số tiền đã vay (0,8 = còn nợ 80%) | 0.84 | 0.053 | 0.012 | 30% |
| 2 | `BURG_ALL_CARD_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.59 | 0.061 | 0.003 | 48% |
| 3 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 24 tháng gần nhất* | 0.50 | 0.030 | 0.024 | 42% |
| 4 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 24 tháng gần nhất* | 0.50 | 0.028 | 0.002 | 0% |
| 5 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MAX` | Khoản vay mới nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.36 | 0.061 | 0.057 | 29% |
| 6 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.35 | 0.037 | 0.005 | 26% |
| 7 | `BURG_ALL_ALL_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.35 | 0.127 | 0.011 | 14% |
| 8 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.30 | 0.046 | 0.011 | 20% |
| 9 | `BURG_ALL_ALL_DAYS_CREDIT_MAX` | Khoản vay mới nhất được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.29 | 0.081 | 0.045 | 14% |
| 10 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MEAN` | Trung bình mỗi khoản khách vay bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.29 | 0.054 | 0.004 | 25% |
| 11 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.28 | 0.082 | 0.003 | 0% |
| 12 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 24 tháng gần nhất* | 0.28 | 0.024 | 0.003 | 42% |
| 13 | `BURG_ALL_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Số tiền quá hạn cao nhất khách từng để xảy ra ở một khoản vay. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.25 | 0.030 | 0.007 | 62% |
| 14 | `BURG_ALL_ACTIVE_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.25 | 0.026 | 0.002 | 29% |
| 15 | `BURG_12M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.25 | 0.033 | 0.046 | 61% |
| 16 | `BURG_24M_CONS_AMT_CREDIT_MAX_OVERDUE_MEAN` | Lấy số tiền quá hạn cao nhất từng có của mỗi khoản rồi tính trung bình. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 24 tháng gần nhất* | 0.24 | 0.021 | 0.001 | 67% |
| 17 | `BURG_ALL_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.23 | 0.034 | 0.003 | 0% |
| 18 | `BURG_ALL_ALL_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.23 | 0.025 | 0.007 | 14% |
| 19 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.23 | 0.055 | 0.006 | 25% |
| 20 | `BURG_ALL_ALL_AMT_CREDIT_SUM_MEAN` | Trung bình mỗi khoản khách vay bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.23 | 0.021 | 0.003 | 14% |
| 21 | `BURG_ALL_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MEAN` | Lấy số tiền quá hạn cao nhất từng có của mỗi khoản rồi tính trung bình. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.22 | 0.029 | 0.010 | 62% |
| 22 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.21 | 0.045 | 0.024 | 58% |
| 23 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_SUM` | Cộng tất cả các khoản, khách đã vay bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.21 | 0.056 | 0.010 | 0% |
| 24 | `BURG_12M_ALL_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.20 | 0.032 | 0.056 | 51% |
| 25 | `BURG_6M_CONS_AMT_CREDIT_SUM_MEAN` | Trung bình mỗi khoản khách vay bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 6 tháng gần nhất* | 0.20 | 0.021 | 0.047 | 79% |
| 26 | `BURG_6M_ALL_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 6 tháng gần nhất* | 0.19 | 0.046 | 0.055 | 73% |
| 27 | `BURG_ALL_CONS_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.19 | 0.020 | 0.006 | 20% |
| 28 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MAX` | Ở khoản đang quá hạn nhiều tiền nhất, số tiền quá hạn là bao nhiêu (0 = không quá hạn khoản nào). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.18 | 0.030 | 0.000 | 55% |
| 29 | `BURG_24M_CARD_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.17 | 0.024 | 0.036 | 66% |
| 30 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.17 | 0.084 | 0.006 | 20% |
| 31 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.16 | 0.044 | 0.013 | 15% |
| 32 | `BURG_24M_ALL_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.16 | 0.036 | 0.002 | 36% |
| 33 | `BURG_ALL_CLOSED_DAYS_CREDIT_MAX` | Khoản vay mới nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.16 | 0.049 | 0.012 | 25% |
| 34 | `BURG_24M_ACTIVE_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 24 tháng gần nhất* | 0.16 | 0.046 | 0.006 | 41% |
| 35 | `BUR_ACTIVE_RATIO` | Trong các khoản vay ở nơi khác, bao nhiêu phần đang còn hiệu lực (0,5 = một nửa chưa đóng) | 0.16 | 0.089 | 0.005 | 14% |
| 36 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.16 | 0.037 | 0.011 | 25% |
| 37 | `BURG_ALL_CLOSED_AMT_CREDIT_MAX_OVERDUE_MAX` | Số tiền quá hạn cao nhất khách từng để xảy ra ở một khoản vay. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.16 | 0.025 | 0.027 | 52% |
| 38 | `BURG_24M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Số tiền quá hạn cao nhất khách từng để xảy ra ở một khoản vay. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 24 tháng gần nhất* | 0.16 | 0.034 | 0.006 | 71% |
| 39 | `BURG_24M_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.16 | 0.034 | 0.004 | 36% |
| 40 | `BURG_ALL_CLOSED_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.16 | 0.083 | 0.012 | 25% |
| 41 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.15 | 0.022 | 0.042 | 29% |
| 42 | `BURG_ALL_CARD_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.13 | 0.040 | 0.033 | 44% |
| 43 | `BURG_24M_ALL_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.13 | 0.032 | 0.003 | 34% |
| 44 | `BURG_12M_ALL_AMT_CREDIT_SUM_DEBT_MIN` | Khoản còn nợ ít nhất thì còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.13 | 0.022 | 0.005 | 55% |
| 45 | `BURG_ALL_ACTIVE_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.13 | 0.021 | 0.015 | 32% |
| 46 | `BURG_ALL_CARD_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.13 | 0.063 | 0.024 | 44% |
| 47 | `BURG_ALL_CARD_DAYS_CREDIT_MAX` | Khoản vay mới nhất được mở cách đây bao nhiêu ngày. *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.12 | 0.060 | 0.028 | 44% |
| 48 | `BURG_12M_CONS_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.12 | 0.020 | 0.019 | 61% |
| 49 | `BURG_12M_CONS_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.12 | 0.024 | 0.002 | 61% |
| 50 | `BURG_ALL_ALL_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.12 | 0.081 | 0.029 | 14% |
| 51 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.12 | 0.033 | 0.020 | 58% |
| 52 | `BURG_ALL_CARD_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: thẻ tín dụng ở nơi khác, từ trước đến nay* | 0.12 | 0.027 | 0.045 | 51% |
| 53 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.12 | 0.069 | 0.003 | 15% |
| 54 | `BURG_24M_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.11 | 0.047 | 0.000 | 0% |
| 55 | `BURG_12M_ALL_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.11 | 0.021 | 0.056 | 51% |
| 56 | `BURG_ALL_CONS_DAYS_CREDIT_MAX` | Khoản vay mới nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.11 | 0.056 | 0.045 | 20% |
| 57 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.11 | 0.066 | 0.012 | 26% |
| 58 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.11 | 0.048 | 0.002 | 17% |
| 59 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.11 | 0.039 | 0.006 | 17% |
| 60 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.10 | 0.059 | 0.008 | 26% |
| 61 | `BURG_12M_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.10 | 0.039 | 0.003 | 55% |
| 62 | `BURG_ALL_CLOSED_DAYS_CREDIT_SUM` | Cộng số ngày từ lúc mở mỗi khoản đến nay (càng nhiều khoản và khoản càng cũ thì tổng càng lớn). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.10 | 0.066 | 0.006 | 0% |
| 63 | `BURG_24M_ACTIVE_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 24 tháng gần nhất* | 0.10 | 0.026 | 0.045 | 41% |
| 64 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.10 | 0.049 | 0.025 | 29% |
| 65 | `BURG_12M_CONS_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.10 | 0.023 | 0.004 | 64% |
| 66 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.10 | 0.054 | 0.010 | 55% |
| 67 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.10 | 0.030 | 0.005 | 23% |
| 68 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.09 | 0.035 | 0.002 | 23% |
| 69 | `BURG_12M_CONS_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.09 | 0.024 | 0.005 | 61% |
| 70 | `BURG_ALL_ACTIVE_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.09 | 0.021 | 0.008 | 33% |
| 71 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.09 | 0.059 | 0.014 | 20% |
| 72 | `BURG_24M_ACTIVE_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 24 tháng gần nhất* | 0.09 | 0.049 | 0.000 | 0% |
| 73 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.09 | 0.063 | 0.012 | 15% |
| 74 | `BURG_24M_ALL_DAYS_CREDIT_MEAN` | Trung bình các khoản vay được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.09 | 0.027 | 0.033 | 32% |
| 75 | `BURG_6M_ACTIVE_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.09 | 0.030 | 0.056 | 74% |
| 76 | `BURG_12M_CARD_AMT_CREDIT_SUM_MIN` | Khoản vay nhỏ nhất là bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.08 | 0.043 | 0.038 | 80% |
| 77 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.08 | 0.066 | 0.005 | 0% |
| 78 | `BURG_24M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.08 | 0.041 | 0.010 | 34% |
| 79 | `BURG_6M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 6 tháng gần nhất* | 0.08 | 0.023 | 0.061 | 79% |
| 80 | `BURG_12M_CARD_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.08 | 0.033 | 0.056 | 80% |
| 81 | `BURG_12M_ALL_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.07 | 0.028 | 0.003 | 51% |
| 82 | `BURG_3M_ALL_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.07 | 0.027 | 0.037 | 89% |
| 83 | `BUR_ACTIVE_CNT` | Khách đang có bao nhiêu khoản vay còn hiệu lực ở nơi khác | 0.07 | 0.020 | 0.002 | 0% |
| 84 | `BURG_6M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, mở trong 6 tháng gần nhất* | 0.06 | 0.034 | 0.042 | 74% |
| 85 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.06 | 0.049 | 0.004 | 0% |
| 86 | `BURG_6M_ACTIVE_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.06 | 0.033 | 0.028 | 76% |
| 87 | `BURG_ALL_ACTIVE_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: khoản vay còn hiệu lực ở nơi khác, từ trước đến nay* | 0.05 | 0.020 | 0.005 | 0% |
| 88 | `BURG_6M_ALL_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 6 tháng gần nhất* | 0.05 | 0.033 | 0.050 | 73% |
| 89 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MAX` | Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.05 | 0.029 | 0.000 | 29% |
| 90 | `BURG_12M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MIN` | Lấy số tiền quá hạn cao nhất từng có của mỗi khoản, rồi chọn khoản có số này nhỏ nhất (trên 0 = khoản nào cũng từng quá hạn). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.05 | 0.025 | 0.000 | 79% |
| 91 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_SUM` | Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.05 | 0.058 | 0.004 | 0% |
| 92 | `BURG_12M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Số tiền quá hạn cao nhất khách từng để xảy ra ở một khoản vay. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.04 | 0.041 | 0.005 | 79% |
| 93 | `BURG_6M_CONS_DAYS_CREDIT_ENDDATE_MIN` | Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước). *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 6 tháng gần nhất* | 0.04 | 0.026 | 0.050 | 79% |
| 94 | `BURG_12M_ACTIVE_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.04 | 0.031 | 0.069 | 55% |
| 95 | `BURG_3M_ALL_AMT_CREDIT_SUM_MAX` | Khoản vay lớn nhất là bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.04 | 0.029 | 0.044 | 87% |
| 96 | `BURG_6M_ALL_AMT_CREDIT_SUM_DEBT_SUM` | Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 6 tháng gần nhất* | 0.03 | 0.025 | 0.018 | 0% |
| 97 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MIN` | Khoản còn nợ ít nhất thì còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, từ trước đến nay* | 0.03 | 0.034 | 0.002 | 17% |
| 98 | `BURG_3M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước). *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.03 | 0.029 | 0.034 | 89% |
| 99 | `BURG_12M_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.03 | 0.041 | 0.001 | 0% |
| 100 | `BURG_3M_ALL_DAYS_CREDIT_MIN` | Khoản vay cũ nhất được mở cách đây bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.03 | 0.025 | 0.008 | 87% |
| 101 | `BURG_3M_ALL_AMT_CREDIT_SUM_DEBT_SUM` | Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền. *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.03 | 0.022 | 0.003 | 0% |
| 102 | `BURG_24M_ALL_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: mọi khoản vay ở nơi khác, mở trong 24 tháng gần nhất* | 0.02 | 0.032 | 0.002 | 0% |
| 103 | `BURG_24M_CARD_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.02 | 0.030 | 0.000 | 0% |
| 104 | `BURG_24M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MIN` | Lấy số tiền quá hạn cao nhất từng có của mỗi khoản, rồi chọn khoản có số này nhỏ nhất (trên 0 = khoản nào cũng từng quá hạn). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 24 tháng gần nhất* | 0.02 | 0.031 | 0.007 | 71% |
| 105 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MIN` | Khoản còn nợ ít nhất thì còn nợ bao nhiêu tiền. *Xét: khoản vay tiêu dùng ở nơi khác, từ trước đến nay* | 0.01 | 0.025 | 0.001 | 23% |
| 106 | `BURG_12M_ALL_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.01 | 0.045 | 0.001 | 0% |
| 107 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình mỗi khoản khách còn nợ bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.01 | 0.029 | 0.000 | 29% |
| 108 | `BURG_12M_ACTIVE_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.01 | 0.050 | 0.002 | 0% |
| 109 | `BURG_24M_CARD_CREDIT_DAY_OVERDUE_MIN` | Khoản đang quá hạn ít ngày nhất là bao nhiêu ngày (trên 0 = khoản nào cũng đang quá hạn). *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.00 | 0.021 | 0.000 | 66% |
| 110 | `BURG_6M_ACTIVE_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.039 | 0.026 | 0% |
| 111 | `BURG_3M_ACTIVE_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 3 tháng gần nhất* | 0.00 | 0.026 | 0.007 | 0% |
| 112 | `BURG_12M_ALL_CREDIT_DAY_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.020 | 0.000 | 51% |
| 113 | `BURG_24M_CARD_CNT_CREDIT_PROLONG_MEAN` | Trung bình mỗi khoản được gia hạn nợ bao nhiêu lần. *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.00 | 0.021 | 0.000 | 66% |
| 114 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MIN` | Ở khoản đang quá hạn ít tiền nhất, số tiền quá hạn là bao nhiêu (trên 0 = khoản nào cũng đang quá hạn). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.030 | 0.000 | 55% |
| 115 | `BURG_ALL_CLOSED_CNT_CREDIT_PROLONG_MEAN` | Trung bình mỗi khoản được gia hạn nợ bao nhiêu lần. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.00 | 0.033 | 0.000 | 25% |
| 116 | `BURG_ALL_CLOSED_CREDIT_DAY_OVERDUE_MAX` | Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào). *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.00 | 0.033 | 0.000 | 25% |
| 117 | `BURG_ALL_CLOSED_CREDIT_DAY_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn bao nhiêu ngày. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.00 | 0.033 | 0.000 | 25% |
| 118 | `BURG_12M_CARD_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.037 | 0.003 | 0% |
| 119 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn chưa trả bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.00 | 0.033 | 0.000 | 25% |
| 120 | `BURG_12M_CARD_CREDIT_DAY_OVERDUE_MAX` | Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào). *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.031 | 0.000 | 80% |
| 121 | `BURG_12M_CARD_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn chưa trả bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.031 | 0.000 | 80% |
| 122 | `BURG_6M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MAX` | Ở khoản đang quá hạn nhiều tiền nhất, số tiền quá hạn là bao nhiêu (0 = không quá hạn khoản nào). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.029 | 0.000 | 74% |
| 123 | `BURG_6M_ACTIVE_CREDIT_DAY_OVERDUE_MIN` | Khoản đang quá hạn ít ngày nhất là bao nhiêu ngày (trên 0 = khoản nào cũng đang quá hạn). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.029 | 0.000 | 74% |
| 124 | `BURG_12M_ACTIVE_CREDIT_DAY_OVERDUE_MIN` | Khoản đang quá hạn ít ngày nhất là bao nhiêu ngày (trên 0 = khoản nào cũng đang quá hạn). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.030 | 0.000 | 55% |
| 125 | `BURG_12M_ACTIVE_CREDIT_DAY_OVERDUE_MAX` | Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.030 | 0.000 | 55% |
| 126 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MIN` | Khoản còn nợ ít nhất thì còn nợ bao nhiêu tiền. *Xét: khoản vay đã đóng ở nơi khác, từ trước đến nay* | 0.00 | 0.029 | 0.000 | 29% |
| 127 | `BURG_6M_ACTIVE_CREDIT_DAY_OVERDUE_MAX` | Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào). *Xét: khoản vay còn hiệu lực ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.029 | 0.000 | 74% |
| 128 | `BURG_6M_ALL_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: mọi khoản vay ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.028 | 0.005 | 0% |
| 129 | `BURG_24M_CARD_AMT_CREDIT_SUM_OVERDUE_MIN` | Ở khoản đang quá hạn ít tiền nhất, số tiền quá hạn là bao nhiêu (trên 0 = khoản nào cũng đang quá hạn). *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.00 | 0.021 | 0.000 | 66% |
| 130 | `BURG_3M_ALL_CREDIT_DAY_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn bao nhiêu ngày. *Xét: mọi khoản vay ở nơi khác, mở trong 3 tháng gần nhất* | 0.00 | 0.024 | 0.000 | 87% |
| 131 | `BURG_6M_CARD_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: thẻ tín dụng ở nơi khác, mở trong 6 tháng gần nhất* | 0.00 | 0.024 | 0.011 | 0% |
| 132 | `BURG_12M_CONS_CNT` | Khách có bao nhiêu khoản vay loại này. *Xét: khoản vay tiêu dùng ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.021 | 0.001 | 0% |
| 133 | `BURG_24M_CARD_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình mỗi khoản đang quá hạn chưa trả bao nhiêu tiền. *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.00 | 0.021 | 0.000 | 66% |
| 134 | `BURG_24M_CARD_CREDIT_DAY_OVERDUE_MAX` | Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào). *Xét: thẻ tín dụng ở nơi khác, mở trong 24 tháng gần nhất* | 0.00 | 0.021 | 0.000 | 66% |
| 135 | `BURG_12M_ALL_CNT_CREDIT_PROLONG_MEAN` | Trung bình mỗi khoản được gia hạn nợ bao nhiêu lần. *Xét: mọi khoản vay ở nơi khác, mở trong 12 tháng gần nhất* | 0.00 | 0.020 | 0.000 | 51% |

## 6. Thẻ tín dụng (credit_card_balance)

Khách dùng thẻ tín dụng của Home Credit ra sao: tiêu bao nhiêu, nợ bao nhiêu, trả bao nhiêu mỗi tháng.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CCG_3M_ALL_UTIL_MAX` | Tháng dùng thẻ nhiều nhất, khách dùng bao nhiêu phần hạn mức (1 = dùng hết hạn mức). *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 1.38 | 0.087 | 0.004 | 79% |
| 2 | `CCG_24M_ALL_UTIL_MAX` | Tháng dùng thẻ nhiều nhất, khách dùng bao nhiêu phần hạn mức (1 = dùng hết hạn mức). *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.30 | 0.077 | 0.011 | 74% |
| 3 | `CC_ATM_CNT_MEAN` | Trung bình mỗi tháng khách dùng thẻ tín dụng rút tiền mặt ở ATM mấy lần | 0.25 | 0.052 | 0.029 | 80% |
| 4 | `CCG_6M_ALL_AMT_DRAWINGS_ATM_CURRENT_MEAN` | Trung bình mỗi tháng khách dùng thẻ rút bao nhiêu tiền mặt ở ATM. *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.18 | 0.035 | 0.022 | 80% |
| 5 | `CCG_12M_ALL_CNT_DRAWINGS_CURRENT_MAX` | Tháng dùng thẻ nhiều lần nhất là bao nhiêu lần. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.14 | 0.060 | 0.003 | 72% |
| 6 | `CCG_3M_ALL_PAY_TO_MIN_MAX` | Ở tháng trả tốt nhất, khách trả gấp mấy lần mức tối thiểu phải trả (1 = vừa đủ mức tối thiểu). *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.14 | 0.054 | 0.010 | 90% |
| 7 | `CCG_6M_ALL_CNT_DRAWINGS_CURRENT_MAX` | Tháng dùng thẻ nhiều lần nhất là bao nhiêu lần. *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.14 | 0.049 | 0.005 | 72% |
| 8 | `CCG_3M_ALL_CNT_DRAWINGS_CURRENT_MEAN` | Trung bình mỗi tháng khách dùng thẻ bao nhiêu lần. *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.13 | 0.030 | 0.000 | 72% |
| 9 | `CCG_3M_ALL_PAY_TO_MIN_MIN` | Ở tháng trả kém nhất, khách trả gấp mấy lần mức tối thiểu phải trả (dưới 1 = trả không đủ mức tối thiểu). *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.11 | 0.055 | 0.013 | 90% |
| 10 | `CC_ATM_MONTH_RATE` | Trong các tháng có thẻ, bao nhiêu phần số tháng khách có rút tiền mặt ở ATM (0,5 = cứ 2 tháng thì 1 tháng có rút) | 0.10 | 0.054 | 0.026 | 72% |
| 11 | `CCG_12M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Tháng rút tiền mặt ở ATM nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.09 | 0.038 | 0.004 | 80% |
| 12 | `CCG_ALL_ALL_UTIL_MEAN` | Trung bình mỗi tháng khách dùng bao nhiêu phần hạn mức thẻ (0,9 = dùng 90%, gần cạn thẻ). *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.09 | 0.067 | 0.017 | 72% |
| 13 | `CC_ATM_SHARE` | Trong tổng số tiền khách tiêu từ thẻ, bao nhiêu phần là rút tiền mặt ở ATM (1 = chỉ dùng thẻ để rút tiền mặt) | 0.09 | 0.023 | 0.014 | 81% |
| 14 | `CCG_3M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Tháng rút tiền mặt ở ATM nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.08 | 0.026 | 0.008 | 80% |
| 15 | `CCG_24M_ALL_UTIL_MEAN` | Trung bình mỗi tháng khách dùng bao nhiêu phần hạn mức thẻ (0,9 = dùng 90%, gần cạn thẻ). *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.08 | 0.070 | 0.009 | 74% |
| 16 | `CCG_ALL_ALL_UTIL_MAX` | Tháng dùng thẻ nhiều nhất, khách dùng bao nhiêu phần hạn mức (1 = dùng hết hạn mức). *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.07 | 0.045 | 0.019 | 72% |
| 17 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_MEAN` | Trung bình mỗi tháng khách dùng thẻ rút bao nhiêu tiền mặt ở ATM. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.07 | 0.044 | 0.009 | 80% |
| 18 | `CCG_ALL_ALL_CNT_DRAWINGS_CURRENT_MEAN` | Trung bình mỗi tháng khách dùng thẻ bao nhiêu lần. *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.06 | 0.060 | 0.007 | 72% |
| 19 | `CCG_ALL_ALL_AMT_BALANCE_MIN` | Tháng nợ thẻ ít nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.06 | 0.036 | 0.004 | 72% |
| 20 | `CCG_12M_ALL_AMT_BALANCE_MEAN` | Trung bình mỗi tháng khách nợ thẻ bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.06 | 0.054 | 0.006 | 72% |
| 21 | `CCG_24M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MEAN` | Trung bình mỗi tháng khách trả nợ thẻ bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.05 | 0.045 | 0.003 | 72% |
| 22 | `CCG_12M_ALL_PAY_TO_MIN_MIN` | Ở tháng trả kém nhất, khách trả gấp mấy lần mức tối thiểu phải trả (dưới 1 = trả không đủ mức tối thiểu). *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.05 | 0.047 | 0.007 | 88% |
| 23 | `CCG_24M_ALL_AMT_BALANCE_MAX` | Tháng nợ thẻ nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.05 | 0.041 | 0.006 | 72% |
| 24 | `CCG_ALL_ALL_UTIL_MIN` | Tháng dùng thẻ ít nhất, khách dùng bao nhiêu phần hạn mức (cao = tháng nào cũng nợ thẻ nhiều). *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.04 | 0.038 | 0.005 | 72% |
| 25 | `CCG_12M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Tháng trả nợ thẻ nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.04 | 0.034 | 0.003 | 72% |
| 26 | `CCG_6M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Tháng rút tiền mặt ở ATM nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.04 | 0.034 | 0.018 | 80% |
| 27 | `CCG_3M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MIN` | Tháng trả nợ thẻ ít nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.04 | 0.025 | 0.001 | 72% |
| 28 | `CCG_24M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Tháng trả nợ thẻ nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.04 | 0.051 | 0.003 | 72% |
| 29 | `CCG_12M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.03 | 0.048 | 0.003 | 72% |
| 30 | `CCG_6M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MEAN` | Trung bình mỗi tháng khách trả nợ thẻ bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.03 | 0.046 | 0.006 | 72% |
| 31 | `CCG_6M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Tháng trả nợ thẻ nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.03 | 0.047 | 0.008 | 72% |
| 32 | `CCG_24M_ALL_AMT_DRAWINGS_CURRENT_MEAN` | Trung bình mỗi tháng khách tiêu từ thẻ bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.03 | 0.050 | 0.009 | 72% |
| 33 | `CCG_6M_ALL_UTIL_MIN` | Tháng dùng thẻ ít nhất, khách dùng bao nhiêu phần hạn mức (cao = tháng nào cũng nợ thẻ nhiều). *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.03 | 0.044 | 0.005 | 78% |
| 34 | `CCG_24M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.03 | 0.047 | 0.003 | 72% |
| 35 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_SUM` | Khách đã dùng thẻ rút tiền mặt ở ATM tổng cộng bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.03 | 0.039 | 0.001 | 0% |
| 36 | `CCG_ALL_ALL_AMT_DRAWINGS_CURRENT_MAX` | Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, từ trước đến nay* | 0.02 | 0.022 | 0.014 | 72% |
| 37 | `CCG_6M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.02 | 0.033 | 0.011 | 72% |
| 38 | `CCG_6M_ALL_PAY_TO_MIN_MIN` | Ở tháng trả kém nhất, khách trả gấp mấy lần mức tối thiểu phải trả (dưới 1 = trả không đủ mức tối thiểu). *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.02 | 0.049 | 0.011 | 89% |
| 39 | `CCG_3M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Tháng trả nợ thẻ nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.02 | 0.047 | 0.001 | 72% |
| 40 | `CCG_3M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 3 tháng gần nhất* | 0.02 | 0.047 | 0.003 | 72% |
| 41 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Tháng rút tiền mặt ở ATM nhiều nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.02 | 0.038 | 0.005 | 80% |
| 42 | `CCG_12M_ALL_AMT_DRAWINGS_CURRENT_SUM` | Khách đã tiêu từ thẻ tổng cộng bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.02 | 0.038 | 0.002 | 0% |
| 43 | `CCG_12M_ALL_UTIL_MIN` | Tháng dùng thẻ ít nhất, khách dùng bao nhiêu phần hạn mức (cao = tháng nào cũng nợ thẻ nhiều). *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.02 | 0.026 | 0.001 | 77% |
| 44 | `CCG_24M_ALL_UTIL_MIN` | Tháng dùng thẻ ít nhất, khách dùng bao nhiêu phần hạn mức (cao = tháng nào cũng nợ thẻ nhiều). *Xét: các tháng có thẻ tín dụng, trong 24 tháng gần nhất* | 0.01 | 0.021 | 0.002 | 74% |
| 45 | `CCG_6M_ALL_AMT_DRAWINGS_CURRENT_SUM` | Khách đã tiêu từ thẻ tổng cộng bao nhiêu tiền (gồm cả rút tiền mặt). *Xét: các tháng có thẻ tín dụng, trong 6 tháng gần nhất* | 0.01 | 0.039 | 0.001 | 0% |
| 46 | `CCG_12M_ALL_AMT_BALANCE_MIN` | Tháng nợ thẻ ít nhất là bao nhiêu tiền. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.01 | 0.028 | 0.002 | 72% |
| 47 | `CCG_12M_ALL_CNT_DRAWINGS_CURRENT_SUM` | Khách đã dùng thẻ tổng cộng bao nhiêu lần. *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.01 | 0.044 | 0.001 | 0% |
| 48 | `CCG_12M_ALL_UTIL_SUM` | Lấy phần hạn mức thẻ đã dùng ở mỗi tháng rồi cộng lại (càng nhiều tháng và dùng càng nhiều thì càng lớn). *Xét: các tháng có thẻ tín dụng, trong 12 tháng gần nhất* | 0.01 | 0.049 | 0.001 | 0% |

## 7. Vay mua hàng trả góp (POS_CASH_balance)

Tình trạng từng tháng của các khoản vay trả góp và vay tiền mặt cũ ở Home Credit.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `POSG_ALL_ALL_REMAIN_RATIO_MEAN` | Trung bình khách còn phải trả bao nhiêu phần số kỳ (1 = chưa trả kỳ nào, 0 = đã trả hết). *Xét: các tháng có khoản trả góp, từ trước đến nay* | 0.86 | 0.028 | 0.007 | 6% |
| 2 | `POSG_ALL_ACT_CNT` | Khách có bao nhiêu tháng như vậy (cộng qua mọi khoản vay). *Xét: các tháng mà khoản trả góp còn hiệu lực, từ trước đến nay* | 0.42 | 0.029 | 0.009 | 0% |
| 3 | `POSG_ALL_ACT_SK_DPD_DEF_MEAN` | Trung bình mỗi tháng khách đang quá hạn bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể). *Xét: các tháng mà khoản trả góp còn hiệu lực, từ trước đến nay* | 0.23 | 0.023 | 0.002 | 6% |
| 4 | `POS_LOAN_CNT` | Khách từng có bao nhiêu khoản vay trả góp tại Home Credit | 0.17 | 0.027 | 0.007 | 0% |
| 5 | `POS_DPD_DEF_RATE` | Trong các tháng có khoản trả góp, bao nhiêu phần số tháng bị quá hạn (bỏ qua các món nợ nhỏ không đáng kể) | 0.16 | 0.023 | 0.003 | 6% |
| 6 | `POS_DPD_DEF_MAX` | Lần quá hạn nặng nhất là bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể) | 0.09 | 0.020 | 0.002 | 6% |
| 7 | `POSG_24M_ACT_IS_DPD_MAX` | Khách có tháng nào bị quá hạn không (1 = có, 0 = không). *Xét: các tháng mà khoản trả góp còn hiệu lực, trong 24 tháng gần nhất* | 0.06 | 0.041 | 0.000 | 21% |
| 8 | `POSG_12M_ACT_IS_DPD_MAX` | Khách có tháng nào bị quá hạn không (1 = có, 0 = không). *Xét: các tháng mà khoản trả góp còn hiệu lực, trong 12 tháng gần nhất* | 0.04 | 0.033 | 0.000 | 35% |
| 9 | `POSG_6M_ACT_IS_DPD_MAX` | Khách có tháng nào bị quá hạn không (1 = có, 0 = không). *Xét: các tháng mà khoản trả góp còn hiệu lực, trong 6 tháng gần nhất* | 0.04 | 0.026 | 0.000 | 49% |
| 10 | `POSG_3M_ACT_IS_DPD_MAX` | Khách có tháng nào bị quá hạn không (1 = có, 0 = không). *Xét: các tháng mà khoản trả góp còn hiệu lực, trong 3 tháng gần nhất* | 0.02 | 0.023 | 0.000 | 57% |

## 8. Biến phân loại

Thông tin dạng lựa chọn (không phải con số), ví dụ nghề nghiệp hay giới tính.

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `ORGANIZATION_TYPE` | Khách làm việc ở loại cơ quan, công ty nào (trường học, ngân hàng, xây dựng...) | 6.42 | – | – | – |
| 2 | `OCCUPATION_TYPE` | Khách làm nghề gì (tài xế, kế toán, lao động phổ thông...) | 1.27 | – | – | – |
| 3 | `CODE_GENDER` | Khách là nam hay nữ | 0.75 | – | – | – |
| 4 | `NAME_EDUCATION_TYPE` | Khách học đến bậc nào | 0.74 | – | – | – |
| 5 | `NAME_FAMILY_STATUS` | Khách độc thân, đã kết hôn, ly hôn... | 0.32 | – | – | – |
| 6 | `WEEKDAY_APPR_PROCESS_START` | Khách nộp hồ sơ vào thứ mấy trong tuần | 0.14 | – | – | – |
| 7 | `NAME_INCOME_TYPE` | Thu nhập của khách đến từ đâu (đi làm, lương hưu, kinh doanh...) | 0.13 | – | – | – |
| 8 | `WALLSMATERIAL_MODE` | Tường tòa nhà khách ở làm bằng gì (gạch, gỗ, tấm bê tông...) | 0.08 | – | – | – |
| 9 | `FLAG_OWN_CAR` | Khách có ô tô không | 0.06 | – | – | – |
| 10 | `NAME_TYPE_SUITE` | Ai đi cùng khách khi nộp hồ sơ (đi một mình, vợ chồng, con cái...) | 0.03 | – | – | – |
| 11 | `NAME_HOUSING_TYPE` | Khách ở nhà riêng, nhà thuê, ở cùng bố mẹ... | 0.02 | – | – | – |
| 12 | `NAME_CONTRACT_TYPE` | Khách xin vay tiền mặt hay vay theo hạn mức (rút và trả nhiều lần) | 0.01 | – | – | – |
| 13 | `FONDKAPREMONT_MODE` | Tòa nhà khách ở dùng loại quỹ sửa chữa nào | 0.01 | – | – | – |
| 14 | `FLAG_OWN_REALTY` | Khách có sở hữu nhà hoặc căn hộ không | 0.00 | – | – | – |
| 15 | `EMERGENCYSTATE_MODE` | Tòa nhà khách ở có bị xếp vào tình trạng nguy hiểm, khẩn cấp không | 0.00 | – | – | – |
| 16 | `HOUSETYPE_MODE` | Khách ở kiểu nhà nào (chung cư, nhà liền kề...) | 0.00 | – | – | – |
