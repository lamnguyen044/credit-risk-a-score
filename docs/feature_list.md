# Danh sách biến của mô hình A-score

> File tự sinh bởi `scripts/make_feature_list.py` (chạy ở cuối `m2_model.ipynb`). Không sửa tay.

- Ngày cập nhật: 2026-12-28
- Mô hình: LightGBM, train ngày 2026-12-28, 1431 cây
- Số biến: **386** (370 biến số, 16 biến phân loại)
- Gini: train 0.7171 / valid 0.5792 / OOT 0.5836

Cột: **Gain %** = tỷ trọng đóng góp trong mô hình (tổng 100%); **IV** = sức phân biệt tốt/xấu; **PSI** = lệch phân phối train vs application_test (< 0.1 là ổn định); **Miss** = tỷ lệ thiếu trên train.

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

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `EXT_MEAN` | Trung bình 3 điểm EXT_SOURCE | 18.51 | 0.599 | 0.012 | 0% |
| 2 | `EXT_MIN` | Điểm EXT thấp nhất | 6.15 | 0.459 | 0.016 | 0% |
| 3 | `EXT_MAX` | Điểm EXT cao nhất | 2.43 | 0.441 | 0.004 | 0% |
| 4 | `EXT_SOURCE_3` | Điểm nguồn ngoài 3 | 2.36 | 0.326 | 0.006 | 20% |
| 5 | `EXT_SOURCE_1` | Điểm nguồn ngoài 1 | 1.28 | 0.159 | 0.006 | 57% |
| 6 | `EXT_SOURCE_2` | Điểm nguồn ngoài 2 | 1.01 | 0.300 | 0.011 | 0% |

## 2. Hồ sơ vay hiện tại (application)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CREDIT_GOODS` | Số tiền vay / giá hàng hóa | 1.70 | 0.075 | 0.075 | 0% |
| 2 | `AMT_ANNUITY` | Số tiền trả góp mỗi kỳ | 1.46 | 0.032 | 0.033 | 0% |
| 3 | `EMPLOYED_YEARS` | Số năm làm việc | 1.41 | 0.110 | 0.009 | 18% |
| 4 | `AMT_GOODS_PRICE` | Giá hàng hóa | 1.25 | 0.097 | 0.082 | 0% |
| 5 | `AGE` | Tuổi | 0.88 | 0.081 | 0.001 | 0% |
| 6 | `OWN_CAR_AGE` | Tuổi xe ô tô | 0.66 | 0.020 | 0.017 | 66% |
| 7 | `DAYS_ID_PUBLISH` | Số ngày từ lần đổi giấy tờ tùy thân | 0.61 | 0.042 | 0.067 | 0% |
| 8 | `REGION_POPULATION_RELATIVE` | Mật độ dân số vùng sinh sống | 0.54 | 0.040 | 0.004 | 0% |
| 9 | `DAYS_LAST_PHONE_CHANGE` | Số ngày từ lần đổi số điện thoại | 0.36 | 0.049 | 0.051 | 0% |
| 10 | `DAYS_REGISTRATION` | Số ngày từ lần đổi đăng ký cư trú | 0.34 | 0.030 | 0.002 | 0% |
| 11 | `YEARS_BEGINEXPLUATATION_AVG` | Tòa nhà nơi ở: số năm đã đưa vào sử dụng | 0.28 | 0.031 | 0.003 | 49% |
| 12 | `REGION_RATING_CLIENT_W_CITY` | Xếp hạng vùng có tính thành phố (1–3) | 0.25 | 0.053 | 0.002 | 0% |
| 13 | `FLAG_DOCUMENT_3` | Có nộp giấy tờ số 3 | 0.24 | 0.028 | 0.032 | 0% |
| 14 | `TOTALAREA_MODE` | Tòa nhà nơi ở: tổng diện tích | 0.17 | 0.037 | 0.003 | 48% |
| 15 | `APARTMENTS_AVG` | Tòa nhà nơi ở: diện tích căn hộ | 0.16 | 0.035 | 0.003 | 51% |
| 16 | `BASEMENTAREA_AVG` | Tòa nhà nơi ở: diện tích tầng hầm | 0.12 | 0.024 | 0.002 | 59% |
| 17 | `ENTRANCES_AVG` | Tòa nhà nơi ở: số lối vào | 0.11 | 0.029 | 0.001 | 50% |
| 18 | `NONLIVINGAREA_AVG` | Tòa nhà nơi ở: diện tích không để ở | 0.08 | 0.023 | 0.000 | 55% |
| 19 | `REG_CITY_NOT_LIVE_CITY` | Thành phố đăng ký khác nơi sống | 0.06 | 0.022 | 0.000 | 0% |
| 20 | `ELEVATORS_AVG` | Tòa nhà nơi ở: số thang máy | 0.06 | 0.033 | 0.003 | 53% |
| 21 | `FLOORSMAX_AVG` | Tòa nhà nơi ở: số tầng tối đa | 0.06 | 0.039 | 0.004 | 50% |
| 22 | `REG_CITY_NOT_WORK_CITY` | Thành phố đăng ký khác nơi làm việc | 0.00 | 0.032 | 0.000 | 0% |
| 23 | `DAYS_EMPLOYED_ANOM` | Cờ DAYS_EMPLOYED = 365243 (hưu trí / không đi làm) | 0.00 | 0.029 | 0.001 | 0% |

## 3. Đơn vay cũ tại Home Credit (previous_application)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `PREV_PAY_RATIO_MEAN` | TB (tổng phải trả / tiền vay) các khoản đã duyệt | 1.33 | 0.055 | 0.002 | 6% |
| 2 | `PREV_REFUSED_RATE` | Tỷ lệ đơn bị từ chối | 0.77 | 0.068 | 0.003 | 5% |
| 3 | `PREVG_ALL_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, toàn bộ lịch sử) | 0.58 | 0.068 | 0.003 | 6% |
| 4 | `PREV_RATE_LAST` | Lãi suất năm ước lượng của khoản được duyệt gần nhất | 0.43 | 0.067 | 0.016 | 6% |
| 5 | `PREV_RATE_MIN` | Lãi suất năm ước lượng thấp nhất | 0.42 | 0.066 | 0.015 | 6% |
| 6 | `PREVG_ALL_CONS_AMT_ANNUITY_MAX` | Lớn nhất tiền trả góp mỗi kỳ (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.40 | 0.039 | 0.014 | 13% |
| 7 | `PREVG_ALL_APPR_AMT_ANNUITY_SUM` | Tổng tiền trả góp mỗi kỳ (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.38 | 0.029 | 0.029 | 0% |
| 8 | `PREVG_ALL_APPR_AMT_DOWN_PAYMENT_SUM` | Tổng tiền trả trước (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.34 | 0.046 | 0.003 | 0% |
| 9 | `PREVG_24M_CASH_CNT_PAYMENT_MEAN` | Trung bình số kỳ trả (đơn vay cũ vay tiền mặt, quyết định trong 24 tháng gần nhất) | 0.34 | 0.027 | 0.004 | 61% |
| 10 | `PREVG_ALL_CONS_AMT_APPLICATION_MAX` | Lớn nhất số tiền xin vay (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.27 | 0.035 | 0.012 | 12% |
| 11 | `PREVG_ALL_APPR_AMT_ANNUITY_MEAN` | Trung bình tiền trả góp mỗi kỳ (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.27 | 0.032 | 0.010 | 6% |
| 12 | `PREVG_ALL_CONS_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.27 | 0.046 | 0.004 | 12% |
| 13 | `PREV_FIRST_DAYS` | Đơn đầu tiên cách đây bao nhiêu ngày | 0.26 | 0.043 | 0.029 | 5% |
| 14 | `PREVG_ALL_ALL_DAYS_DECISION_MEAN` | Trung bình ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ, toàn bộ lịch sử) | 0.25 | 0.043 | 0.019 | 5% |
| 15 | `PREVG_12M_APPR_AMT_ANNUITY_MAX` | Lớn nhất tiền trả góp mỗi kỳ (đơn vay cũ được duyệt, quyết định trong 12 tháng gần nhất) | 0.25 | 0.022 | 0.009 | 60% |
| 16 | `PREVG_ALL_APPR_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.25 | 0.034 | 0.033 | 0% |
| 17 | `PREVG_ALL_APPR_AMT_ANNUITY_MAX` | Lớn nhất tiền trả góp mỗi kỳ (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.24 | 0.033 | 0.010 | 6% |
| 18 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.24 | 0.063 | 0.004 | 26% |
| 19 | `PREVG_ALL_CONS_AMT_APPLICATION_MEAN` | Trung bình số tiền xin vay (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.24 | 0.030 | 0.013 | 12% |
| 20 | `PREVG_ALL_REF_DAYS_DECISION_MAX` | Lớn nhất ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.24 | 0.063 | 0.055 | 67% |
| 21 | `PREVG_ALL_CONS_DAYS_DECISION_MEAN` | Trung bình ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.23 | 0.020 | 0.011 | 12% |
| 22 | `PREVG_ALL_CONS_AMT_APPLICATION_SUM` | Tổng số tiền xin vay (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.23 | 0.028 | 0.017 | 0% |
| 23 | `PREVG_ALL_CONS_AMT_DOWN_PAYMENT_MEAN` | Trung bình tiền trả trước (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.22 | 0.034 | 0.008 | 12% |
| 24 | `PREVG_ALL_APPR_AMT_APPLICATION_MAX` | Lớn nhất số tiền xin vay (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.22 | 0.035 | 0.013 | 6% |
| 25 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.22 | 0.040 | 0.006 | 26% |
| 26 | `PREVG_ALL_CONS_AMT_ANNUITY_MEAN` | Trung bình tiền trả góp mỗi kỳ (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.22 | 0.032 | 0.015 | 13% |
| 27 | `PREVG_24M_APPR_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ được duyệt, quyết định trong 24 tháng gần nhất) | 0.21 | 0.028 | 0.013 | 30% |
| 28 | `PREV_RATE_MEAN` | Lãi suất năm ước lượng trung bình | 0.21 | 0.057 | 0.011 | 6% |
| 29 | `PREVG_ALL_APPR_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.21 | 0.050 | 0.008 | 6% |
| 30 | `PREV_APPROVED_RATE` | Tỷ lệ đơn được duyệt | 0.20 | 0.064 | 0.014 | 5% |
| 31 | `PREVG_ALL_REV_DAYS_DECISION_MAX` | Lớn nhất ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ vay hạn mức, toàn bộ lịch sử) | 0.19 | 0.036 | 0.199 | 66% |
| 32 | `PREVG_ALL_CONS_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.18 | 0.026 | 0.004 | 12% |
| 33 | `PREVG_ALL_APPR_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.18 | 0.027 | 0.002 | 6% |
| 34 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 12 tháng gần nhất) | 0.17 | 0.041 | 0.017 | 53% |
| 35 | `PREVG_ALL_ALL_AMT_DOWN_PAYMENT_SUM` | Tổng tiền trả trước (đơn vay cũ, toàn bộ lịch sử) | 0.17 | 0.040 | 0.003 | 0% |
| 36 | `PREVG_ALL_CONS_AMT_ANNUITY_SUM` | Tổng tiền trả góp mỗi kỳ (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.17 | 0.032 | 0.017 | 0% |
| 37 | `PREVG_24M_CONS_AMT_APPLICATION_MIN` | Nhỏ nhất số tiền xin vay (đơn vay cũ vay tiêu dùng, quyết định trong 24 tháng gần nhất) | 0.17 | 0.021 | 0.004 | 51% |
| 38 | `PREVG_ALL_ALL_AMT_ANNUITY_MIN` | Nhỏ nhất tiền trả góp mỗi kỳ (đơn vay cũ, toàn bộ lịch sử) | 0.16 | 0.020 | 0.009 | 5% |
| 39 | `PREVG_24M_APPR_AMT_ANNUITY_MEAN` | Trung bình tiền trả góp mỗi kỳ (đơn vay cũ được duyệt, quyết định trong 24 tháng gần nhất) | 0.16 | 0.025 | 0.002 | 29% |
| 40 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.15 | 0.062 | 0.009 | 70% |
| 41 | `PREVG_24M_ALL_AMT_ANNUITY_MIN` | Nhỏ nhất tiền trả góp mỗi kỳ (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.14 | 0.031 | 0.011 | 26% |
| 42 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, toàn bộ lịch sử) | 0.14 | 0.053 | 0.006 | 51% |
| 43 | `PREVG_24M_ALL_CNT_PAYMENT_SUM` | Tổng số kỳ trả (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.14 | 0.024 | 0.002 | 0% |
| 44 | `PREVG_24M_ALL_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.13 | 0.026 | 0.019 | 26% |
| 45 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 12 tháng gần nhất) | 0.13 | 0.031 | 0.015 | 53% |
| 46 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, toàn bộ lịch sử) | 0.13 | 0.049 | 0.001 | 51% |
| 47 | `PREVG_ALL_APPR_AMT_APPLICATION_MEAN` | Trung bình số tiền xin vay (đơn vay cũ được duyệt, toàn bộ lịch sử) | 0.13 | 0.023 | 0.012 | 6% |
| 48 | `PREVG_24M_APPR_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ được duyệt, quyết định trong 24 tháng gần nhất) | 0.13 | 0.031 | 0.013 | 30% |
| 49 | `PREVG_24M_CONS_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiêu dùng, quyết định trong 24 tháng gần nhất) | 0.13 | 0.025 | 0.004 | 51% |
| 50 | `PREVG_ALL_REF_DAYS_DECISION_MIN` | Nhỏ nhất ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.12 | 0.056 | 0.056 | 67% |
| 51 | `PREVG_24M_CASH_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, quyết định trong 24 tháng gần nhất) | 0.12 | 0.054 | 0.009 | 61% |
| 52 | `PREVG_24M_REF_AMT_APPLICATION_MIN` | Nhỏ nhất số tiền xin vay (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.11 | 0.066 | 0.011 | 78% |
| 53 | `PREVG_ALL_ALL_CNT_PAYMENT_MAX` | Lớn nhất số kỳ trả (đơn vay cũ, toàn bộ lịch sử) | 0.11 | 0.021 | 0.002 | 5% |
| 54 | `PREVG_12M_CASH_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, quyết định trong 12 tháng gần nhất) | 0.11 | 0.025 | 0.032 | 77% |
| 55 | `PREVG_24M_REF_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.10 | 0.056 | 0.016 | 0% |
| 56 | `PREVG_12M_ALL_AMT_ANNUITY_MIN` | Nhỏ nhất tiền trả góp mỗi kỳ (đơn vay cũ, quyết định trong 12 tháng gần nhất) | 0.10 | 0.021 | 0.025 | 54% |
| 57 | `PREVG_ALL_REF_AMT_APPLICATION_MIN` | Nhỏ nhất số tiền xin vay (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.10 | 0.050 | 0.011 | 67% |
| 58 | `PREVG_12M_REF_DAYS_DECISION_MIN` | Nhỏ nhất ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, quyết định trong 12 tháng gần nhất) | 0.09 | 0.045 | 0.045 | 85% |
| 59 | `PREVG_ALL_CONS_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ vay tiêu dùng, toàn bộ lịch sử) | 0.09 | 0.021 | 0.015 | 0% |
| 60 | `PREVG_24M_REF_AMT_ANNUITY_MAX` | Lớn nhất tiền trả góp mỗi kỳ (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.09 | 0.048 | 0.007 | 80% |
| 61 | `PREVG_ALL_REF_AMT_ANNUITY_MIN` | Nhỏ nhất tiền trả góp mỗi kỳ (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.08 | 0.036 | 0.006 | 70% |
| 62 | `PREVG_12M_CASH_CREDIT_APP_RATIO_MAX` | Lớn nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, quyết định trong 12 tháng gần nhất) | 0.08 | 0.036 | 0.086 | 77% |
| 63 | `PREVG_24M_REF_AMT_ANNUITY_MIN` | Nhỏ nhất tiền trả góp mỗi kỳ (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.08 | 0.050 | 0.012 | 80% |
| 64 | `PREVG_24M_REF_AMT_CREDIT_MAX` | Lớn nhất số tiền được duyệt (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.07 | 0.059 | 0.009 | 78% |
| 65 | `PREVG_24M_REV_AMT_APPLICATION_MEAN` | Trung bình số tiền xin vay (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.07 | 0.032 | 0.064 | 77% |
| 66 | `PREVG_ALL_CASH_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, toàn bộ lịch sử) | 0.07 | 0.029 | 0.002 | 51% |
| 67 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.07 | 0.056 | 0.006 | 70% |
| 68 | `PREVG_24M_REV_AMT_CREDIT_MIN` | Nhỏ nhất số tiền được duyệt (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.07 | 0.033 | 0.081 | 77% |
| 69 | `PREVG_24M_ALL_CREDIT_APP_RATIO_SUM` | Tổng tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 24 tháng gần nhất) | 0.07 | 0.032 | 0.005 | 0% |
| 70 | `PREVG_ALL_REV_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ vay hạn mức, toàn bộ lịch sử) | 0.07 | 0.021 | 0.033 | 0% |
| 71 | `PREVG_24M_CASH_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay tiền mặt, quyết định trong 24 tháng gần nhất) | 0.07 | 0.029 | 0.008 | 61% |
| 72 | `PREVG_24M_REV_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.06 | 0.031 | 0.025 | 0% |
| 73 | `PREVG_24M_REF_CREDIT_APP_RATIO_SUM` | Tổng tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.06 | 0.037 | 0.005 | 0% |
| 74 | `PREVG_12M_ALL_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ, quyết định trong 12 tháng gần nhất) | 0.06 | 0.023 | 0.012 | 53% |
| 75 | `PREVG_24M_REF_DAYS_DECISION_MIN` | Nhỏ nhất ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.06 | 0.058 | 0.088 | 78% |
| 76 | `PREVG_24M_REF_AMT_CREDIT_SUM` | Tổng số tiền được duyệt (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.05 | 0.046 | 0.010 | 0% |
| 77 | `PREVG_ALL_REF_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.05 | 0.046 | 0.009 | 70% |
| 78 | `PREVG_12M_REF_AMT_CREDIT_SUM` | Tổng số tiền được duyệt (đơn vay cũ bị từ chối, quyết định trong 12 tháng gần nhất) | 0.05 | 0.021 | 0.001 | 0% |
| 79 | `PREVG_24M_REV_AMT_APPLICATION_MAX` | Lớn nhất số tiền xin vay (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.05 | 0.033 | 0.022 | 77% |
| 80 | `PREVG_ALL_REF_AMT_ANNUITY_SUM` | Tổng tiền trả góp mỗi kỳ (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.04 | 0.029 | 0.008 | 0% |
| 81 | `PREVG_24M_REF_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.04 | 0.052 | 0.008 | 80% |
| 82 | `PREVG_ALL_REF_CNT_PAYMENT_SUM` | Tổng số kỳ trả (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.04 | 0.036 | 0.006 | 0% |
| 83 | `PREVG_24M_REV_AMT_APPLICATION_MIN` | Nhỏ nhất số tiền xin vay (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.04 | 0.031 | 0.007 | 77% |
| 84 | `PREVG_24M_REV_AMT_CREDIT_MAX` | Lớn nhất số tiền được duyệt (đơn vay cũ vay hạn mức, quyết định trong 24 tháng gần nhất) | 0.04 | 0.035 | 0.033 | 77% |
| 85 | `PREVG_12M_REF_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, quyết định trong 12 tháng gần nhất) | 0.04 | 0.031 | 0.000 | 0% |
| 86 | `PREVG_ALL_REF_DAYS_DECISION_SUM` | Tổng ngày quyết định (số ngày trước ngày nộp đơn) (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.03 | 0.036 | 0.011 | 0% |
| 87 | `PREVG_ALL_REF_CNT_PAYMENT_MIN` | Nhỏ nhất số kỳ trả (đơn vay cũ bị từ chối, toàn bộ lịch sử) | 0.03 | 0.040 | 0.005 | 70% |
| 88 | `PREVG_ALL_REF_CNT` | Số đơn vay cũ bị từ chối, toàn bộ lịch sử | 0.02 | 0.045 | 0.006 | 0% |
| 89 | `PREVG_24M_REF_CNT_PAYMENT_MIN` | Nhỏ nhất số kỳ trả (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.02 | 0.045 | 0.003 | 80% |
| 90 | `PREVG_6M_REF_AMT_APPLICATION_MEAN` | Trung bình số tiền xin vay (đơn vay cũ bị từ chối, quyết định trong 6 tháng gần nhất) | 0.02 | 0.024 | 0.143 | 94% |
| 91 | `PREVG_24M_REF_CNT_PAYMENT_MAX` | Lớn nhất số kỳ trả (đơn vay cũ bị từ chối, quyết định trong 24 tháng gần nhất) | 0.02 | 0.050 | 0.005 | 80% |
| 92 | `PREVG_12M_REF_CREDIT_APP_RATIO_SUM` | Tổng tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ bị từ chối, quyết định trong 12 tháng gần nhất) | 0.01 | 0.026 | 0.000 | 0% |
| 93 | `PREVG_24M_ALL_CNT` | Số đơn vay cũ, quyết định trong 24 tháng gần nhất | 0.01 | 0.022 | 0.017 | 0% |
| 94 | `PREVG_ALL_REV_CNT` | Số đơn vay cũ vay hạn mức, toàn bộ lịch sử | 0.01 | 0.021 | 0.014 | 0% |
| 95 | `PREVG_12M_REF_CNT_PAYMENT_SUM` | Tổng số kỳ trả (đơn vay cũ bị từ chối, quyết định trong 12 tháng gần nhất) | 0.00 | 0.025 | 0.000 | 0% |
| 96 | `PREVG_ALL_REV_CREDIT_APP_RATIO_MIN` | Nhỏ nhất tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay hạn mức, toàn bộ lịch sử) | 0.00 | 0.026 | 0.005 | 81% |
| 97 | `PREVG_ALL_REV_CREDIT_APP_RATIO_MEAN` | Trung bình tỷ lệ tiền được duyệt / tiền xin (đơn vay cũ vay hạn mức, toàn bộ lịch sử) | 0.00 | 0.027 | 0.001 | 81% |

## 4. Lịch sử trả góp (installments_payments)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `INSG_24M_ALL_LATE_DAYS_MEAN` | Trung bình số ngày trả trễ (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.97 | 0.080 | 0.002 | 18% |
| 2 | `INSG_24M_ALL_DAYS_DIFF_MAX` | Lớn nhất ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.62 | 0.086 | 0.004 | 18% |
| 3 | `INSG_3M_ALL_AMT_PAYMENT_MIN` | Nhỏ nhất tiền đã trả (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.48 | 0.056 | 0.004 | 48% |
| 4 | `INSG_12M_ALL_LATE_DAYS_MEAN` | Trung bình số ngày trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.38 | 0.060 | 0.000 | 29% |
| 5 | `ANNUITY_TO_MAX_INST` | Annuity hiện tại / kỳ trả lớn nhất từng có | 0.38 | 0.023 | 0.002 | 14% |
| 6 | `INSG_24M_ALL_IS_LATE_MEAN` | Tỷ lệ trả trễ (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.37 | 0.069 | 0.002 | 18% |
| 7 | `INSG_ALL_ALL_DAYS_DIFF_SUM` | Tổng ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, toàn bộ lịch sử) | 0.37 | 0.044 | 0.020 | 0% |
| 8 | `INSG_ALL_ALL_IS_LATE_MEAN` | Tỷ lệ trả trễ (kỳ trả góp, toàn bộ lịch sử) | 0.36 | 0.054 | 0.008 | 5% |
| 9 | `INSG_24M_ALL_DAYS_DIFF_SUM` | Tổng ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.34 | 0.036 | 0.009 | 0% |
| 10 | `INSG_ALL_ALL_AMT_INSTALMENT_MAX` | Lớn nhất tiền phải trả mỗi kỳ (kỳ trả góp, toàn bộ lịch sử) | 0.31 | 0.030 | 0.013 | 5% |
| 11 | `INSG_6M_ALL_AMT_PAYMENT_MIN` | Nhỏ nhất tiền đã trả (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.31 | 0.056 | 0.003 | 40% |
| 12 | `INS_LATE_MEAN` | Số ngày trễ trung bình | 0.30 | 0.044 | 0.010 | 5% |
| 13 | `INSG_24M_ALL_AMT_PAYMENT_MIN` | Nhỏ nhất tiền đã trả (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.30 | 0.052 | 0.004 | 18% |
| 14 | `INSG_3M_ALL_DAYS_DIFF_MEAN` | Trung bình ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.27 | 0.041 | 0.004 | 48% |
| 15 | `INSG_ALL_ALL_AMT_PAYMENT_MEAN` | Trung bình tiền đã trả (kỳ trả góp, toàn bộ lịch sử) | 0.27 | 0.022 | 0.014 | 5% |
| 16 | `INSG_3M_ALL_AMT_PAYMENT_MEAN` | Trung bình tiền đã trả (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.26 | 0.032 | 0.005 | 48% |
| 17 | `INSG_12M_ALL_DAYS_DIFF_MAX` | Lớn nhất ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.25 | 0.077 | 0.007 | 29% |
| 18 | `INSG_ALL_ALL_DAYS_DIFF_MEAN` | Trung bình ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, toàn bộ lịch sử) | 0.24 | 0.038 | 0.004 | 5% |
| 19 | `INSG_12M_ALL_AMT_PAYMENT_MIN` | Nhỏ nhất tiền đã trả (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.22 | 0.050 | 0.003 | 29% |
| 20 | `INS1000_DAYS_DIFF_MEAN` | Số ngày trả so với hạn, TB theo khoản vay (âm = sớm), 1000 ngày | 0.21 | 0.037 | 0.003 | 14% |
| 21 | `INSG_ALL_ALL_AMT_PAYMENT_MIN` | Nhỏ nhất tiền đã trả (kỳ trả góp, toàn bộ lịch sử) | 0.21 | 0.035 | 0.009 | 5% |
| 22 | `INSG_24M_ALL_DAYS_DIFF_MEAN` | Trung bình ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.21 | 0.038 | 0.001 | 18% |
| 23 | `INSG_6M_ALL_DAYS_DIFF_MAX` | Lớn nhất ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.17 | 0.066 | 0.007 | 40% |
| 24 | `INS1000_DAYS_DIFF_MAX` | Số ngày trả so với hạn, khoản vay tệ nhất, 1000 ngày | 0.16 | 0.046 | 0.005 | 14% |
| 25 | `INSG_12M_ALL_DAYS_DIFF_SUM` | Tổng ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.16 | 0.029 | 0.001 | 0% |
| 26 | `INSG_ALL_ALL_DAYS_DIFF_MAX` | Lớn nhất ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, toàn bộ lịch sử) | 0.14 | 0.033 | 0.005 | 5% |
| 27 | `INSG_12M_ALL_DAYS_DIFF_MEAN` | Trung bình ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.14 | 0.034 | 0.004 | 29% |
| 28 | `INSG_12M_ALL_IS_LATE_MEAN` | Tỷ lệ trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.13 | 0.050 | 0.001 | 29% |
| 29 | `INSG_6M_ALL_IS_LATE_MEAN` | Tỷ lệ trả trễ (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.12 | 0.044 | 0.003 | 40% |
| 30 | `INSG_6M_ALL_AMT_PAYMENT_MEAN` | Trung bình tiền đã trả (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.12 | 0.025 | 0.004 | 40% |
| 31 | `INSG_24M_ALL_LATE_DAYS_SUM` | Tổng số ngày trả trễ (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.12 | 0.072 | 0.001 | 0% |
| 32 | `INSG_6M_ALL_LATE_DAYS_MEAN` | Trung bình số ngày trả trễ (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.11 | 0.047 | 0.001 | 40% |
| 33 | `INSG_ALL_ALL_IS_LATE_SUM` | Số lần trả trễ (kỳ trả góp, toàn bộ lịch sử) | 0.10 | 0.025 | 0.001 | 0% |
| 34 | `INSG_3M_ALL_DAYS_DIFF_SUM` | Tổng ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.09 | 0.028 | 0.000 | 0% |
| 35 | `INSG_12M_ALL_LATE_DAYS_SUM` | Tổng số ngày trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.09 | 0.061 | 0.001 | 0% |
| 36 | `INSG_3M_ALL_DAYS_DIFF_MAX` | Lớn nhất ngày trả − ngày đến hạn (âm = trả sớm) (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.08 | 0.057 | 0.004 | 48% |
| 37 | `INSG_3M_ALL_LATE_DAYS_MEAN` | Trung bình số ngày trả trễ (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.05 | 0.028 | 0.000 | 48% |
| 38 | `INSG_ALL_ALL_LATE_DAYS_SUM` | Tổng số ngày trả trễ (kỳ trả góp, toàn bộ lịch sử) | 0.05 | 0.031 | 0.004 | 0% |
| 39 | `INS180_LATE_MAX` | Số ngày trễ lớn nhất trong 180 ngày | 0.05 | 0.049 | 0.001 | 40% |
| 40 | `INSG_12M_ALL_LATE_DAYS_MAX` | Lớn nhất số ngày trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.04 | 0.065 | 0.002 | 29% |
| 41 | `INSG_3M_ALL_LATE_DAYS_MAX` | Lớn nhất số ngày trả trễ (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.02 | 0.030 | 0.000 | 48% |
| 42 | `INSG_3M_ALL_CNT` | Số kỳ trả góp, đến hạn trong 3 tháng gần nhất | 0.01 | 0.027 | 0.002 | 0% |
| 43 | `INSG_6M_ALL_LATE_DAYS_SUM` | Tổng số ngày trả trễ (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.01 | 0.038 | 0.000 | 0% |
| 44 | `INSG_12M_ALL_IS_LATE_MAX` | Có ít nhất 1 lần trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.01 | 0.089 | 0.000 | 29% |
| 45 | `INSG_24M_ALL_IS_LATE_SUM` | Số lần trả trễ (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.01 | 0.056 | 0.001 | 0% |
| 46 | `INSG_6M_ALL_IS_LATE_MAX` | Có ít nhất 1 lần trả trễ (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.00 | 0.081 | 0.001 | 40% |
| 47 | `INSG_3M_ALL_IS_LATE_MAX` | Có ít nhất 1 lần trả trễ (kỳ trả góp, đến hạn trong 3 tháng gần nhất) | 0.00 | 0.067 | 0.000 | 48% |
| 48 | `INSG_6M_ALL_IS_LATE_SUM` | Số lần trả trễ (kỳ trả góp, đến hạn trong 6 tháng gần nhất) | 0.00 | 0.028 | 0.000 | 0% |
| 49 | `INSG_24M_ALL_IS_LATE_MAX` | Có ít nhất 1 lần trả trễ (kỳ trả góp, đến hạn trong 24 tháng gần nhất) | 0.00 | 0.076 | 0.000 | 18% |
| 50 | `INSG_12M_ALL_IS_LATE_SUM` | Số lần trả trễ (kỳ trả góp, đến hạn trong 12 tháng gần nhất) | 0.00 | 0.045 | 0.001 | 0% |
| 51 | `INSG_ALL_ALL_IS_LATE_MAX` | Có ít nhất 1 lần trả trễ (kỳ trả góp, toàn bộ lịch sử) | 0.00 | 0.027 | 0.001 | 5% |

## 5. Khoản vay tại tổ chức khác (bureau)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `BUR_DEBT_RATIO` | Dư nợ / hạn mức các khoản đang hoạt động | 0.84 | 0.053 | 0.012 | 30% |
| 2 | `BURG_ALL_CARD_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.59 | 0.061 | 0.003 | 48% |
| 3 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 24 tháng gần nhất) | 0.50 | 0.030 | 0.024 | 42% |
| 4 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 24 tháng gần nhất) | 0.50 | 0.028 | 0.002 | 0% |
| 5 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MAX` | Lớn nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.36 | 0.061 | 0.057 | 29% |
| 6 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.35 | 0.037 | 0.005 | 26% |
| 7 | `BURG_ALL_ALL_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.35 | 0.127 | 0.011 | 14% |
| 8 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.30 | 0.046 | 0.011 | 20% |
| 9 | `BURG_ALL_ALL_DAYS_CREDIT_MAX` | Lớn nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.29 | 0.081 | 0.045 | 14% |
| 10 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MEAN` | Trung bình số tiền vay / hạn mức (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.29 | 0.054 | 0.004 | 25% |
| 11 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.28 | 0.082 | 0.003 | 0% |
| 12 | `BURG_24M_CONS_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 24 tháng gần nhất) | 0.28 | 0.024 | 0.003 | 42% |
| 13 | `BURG_ALL_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Lớn nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.25 | 0.030 | 0.007 | 62% |
| 14 | `BURG_ALL_ACTIVE_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.25 | 0.026 | 0.002 | 29% |
| 15 | `BURG_12M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất) | 0.25 | 0.033 | 0.046 | 61% |
| 16 | `BURG_24M_CONS_AMT_CREDIT_MAX_OVERDUE_MEAN` | Trung bình số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 24 tháng gần nhất) | 0.24 | 0.021 | 0.001 | 67% |
| 17 | `BURG_ALL_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Tổng dư nợ (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.23 | 0.034 | 0.003 | 0% |
| 18 | `BURG_ALL_ALL_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.23 | 0.025 | 0.007 | 14% |
| 19 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.23 | 0.055 | 0.006 | 25% |
| 20 | `BURG_ALL_ALL_AMT_CREDIT_SUM_MEAN` | Trung bình số tiền vay / hạn mức (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.23 | 0.021 | 0.003 | 14% |
| 21 | `BURG_ALL_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MEAN` | Trung bình số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.22 | 0.029 | 0.010 | 62% |
| 22 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.21 | 0.045 | 0.024 | 58% |
| 23 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_SUM` | Tổng số tiền vay / hạn mức (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.21 | 0.056 | 0.010 | 0% |
| 24 | `BURG_12M_ALL_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.20 | 0.032 | 0.056 | 51% |
| 25 | `BURG_6M_CONS_AMT_CREDIT_SUM_MEAN` | Trung bình số tiền vay / hạn mức (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 6 tháng gần nhất) | 0.20 | 0.021 | 0.047 | 79% |
| 26 | `BURG_6M_ALL_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác, mở trong 6 tháng gần nhất) | 0.19 | 0.046 | 0.055 | 73% |
| 27 | `BURG_ALL_CONS_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.19 | 0.020 | 0.006 | 20% |
| 28 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MAX` | Lớn nhất số tiền đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.18 | 0.030 | 0.000 | 55% |
| 29 | `BURG_24M_CARD_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.17 | 0.024 | 0.036 | 66% |
| 30 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.17 | 0.084 | 0.006 | 20% |
| 31 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.16 | 0.044 | 0.013 | 15% |
| 32 | `BURG_24M_ALL_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất) | 0.16 | 0.036 | 0.002 | 36% |
| 33 | `BURG_ALL_CLOSED_DAYS_CREDIT_MAX` | Lớn nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.16 | 0.049 | 0.012 | 25% |
| 34 | `BURG_24M_ACTIVE_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác đang hoạt động, mở trong 24 tháng gần nhất) | 0.16 | 0.046 | 0.006 | 41% |
| 35 | `BUR_ACTIVE_RATIO` | Tỷ lệ khoản đang hoạt động | 0.16 | 0.089 | 0.005 | 14% |
| 36 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.16 | 0.037 | 0.011 | 25% |
| 37 | `BURG_ALL_CLOSED_AMT_CREDIT_MAX_OVERDUE_MAX` | Lớn nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.16 | 0.025 | 0.027 | 52% |
| 38 | `BURG_24M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Lớn nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, mở trong 24 tháng gần nhất) | 0.16 | 0.034 | 0.006 | 71% |
| 39 | `BURG_24M_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất) | 0.16 | 0.034 | 0.004 | 36% |
| 40 | `BURG_ALL_CLOSED_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.16 | 0.083 | 0.012 | 25% |
| 41 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.15 | 0.022 | 0.042 | 29% |
| 42 | `BURG_ALL_CARD_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.13 | 0.040 | 0.033 | 44% |
| 43 | `BURG_24M_ALL_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất) | 0.13 | 0.032 | 0.003 | 34% |
| 44 | `BURG_12M_ALL_AMT_CREDIT_SUM_DEBT_MIN` | Nhỏ nhất dư nợ (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.13 | 0.022 | 0.005 | 55% |
| 45 | `BURG_ALL_ACTIVE_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.13 | 0.021 | 0.015 | 32% |
| 46 | `BURG_ALL_CARD_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.13 | 0.063 | 0.024 | 44% |
| 47 | `BURG_ALL_CARD_DAYS_CREDIT_MAX` | Lớn nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.12 | 0.060 | 0.028 | 44% |
| 48 | `BURG_12M_CONS_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất) | 0.12 | 0.020 | 0.019 | 61% |
| 49 | `BURG_12M_CONS_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất) | 0.12 | 0.024 | 0.002 | 61% |
| 50 | `BURG_ALL_ALL_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.12 | 0.081 | 0.029 | 14% |
| 51 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.12 | 0.033 | 0.020 | 58% |
| 52 | `BURG_ALL_CARD_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, toàn bộ lịch sử) | 0.12 | 0.027 | 0.045 | 51% |
| 53 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.12 | 0.069 | 0.003 | 15% |
| 54 | `BURG_24M_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Tổng dư nợ (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.11 | 0.047 | 0.000 | 0% |
| 55 | `BURG_12M_ALL_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.11 | 0.021 | 0.056 | 51% |
| 56 | `BURG_ALL_CONS_DAYS_CREDIT_MAX` | Lớn nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.11 | 0.056 | 0.045 | 20% |
| 57 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.11 | 0.066 | 0.012 | 26% |
| 58 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.11 | 0.048 | 0.002 | 17% |
| 59 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.11 | 0.039 | 0.006 | 17% |
| 60 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_MEAN` | Trung bình ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.10 | 0.059 | 0.008 | 26% |
| 61 | `BURG_12M_ALL_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.10 | 0.039 | 0.003 | 55% |
| 62 | `BURG_ALL_CLOSED_DAYS_CREDIT_SUM` | Tổng ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.10 | 0.066 | 0.006 | 0% |
| 63 | `BURG_24M_ACTIVE_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 24 tháng gần nhất) | 0.10 | 0.026 | 0.045 | 41% |
| 64 | `BURG_ALL_ACTIVE_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.10 | 0.049 | 0.025 | 29% |
| 65 | `BURG_12M_CONS_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất) | 0.10 | 0.023 | 0.004 | 64% |
| 66 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.10 | 0.054 | 0.010 | 55% |
| 67 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.10 | 0.030 | 0.005 | 23% |
| 68 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.09 | 0.035 | 0.002 | 23% |
| 69 | `BURG_12M_CONS_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất) | 0.09 | 0.024 | 0.005 | 61% |
| 70 | `BURG_ALL_ACTIVE_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.09 | 0.021 | 0.008 | 33% |
| 71 | `BURG_ALL_CONS_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.09 | 0.059 | 0.014 | 20% |
| 72 | `BURG_24M_ACTIVE_CNT` | Số khoản vay ở tổ chức khác đang hoạt động, mở trong 24 tháng gần nhất | 0.09 | 0.049 | 0.000 | 0% |
| 73 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.09 | 0.063 | 0.012 | 15% |
| 74 | `BURG_24M_ALL_DAYS_CREDIT_MEAN` | Trung bình ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất) | 0.09 | 0.027 | 0.033 | 32% |
| 75 | `BURG_6M_ACTIVE_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất) | 0.09 | 0.030 | 0.056 | 74% |
| 76 | `BURG_12M_CARD_AMT_CREDIT_SUM_MIN` | Nhỏ nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất) | 0.08 | 0.043 | 0.038 | 80% |
| 77 | `BURG_ALL_ALL_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.08 | 0.066 | 0.005 | 0% |
| 78 | `BURG_24M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất) | 0.08 | 0.041 | 0.010 | 34% |
| 79 | `BURG_6M_CONS_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 6 tháng gần nhất) | 0.08 | 0.023 | 0.061 | 79% |
| 80 | `BURG_12M_CARD_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất) | 0.08 | 0.033 | 0.056 | 80% |
| 81 | `BURG_12M_ALL_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.07 | 0.028 | 0.003 | 51% |
| 82 | `BURG_3M_ALL_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.07 | 0.027 | 0.037 | 89% |
| 83 | `BUR_ACTIVE_CNT` | Số khoản đang hoạt động | 0.07 | 0.020 | 0.002 | 0% |
| 84 | `BURG_6M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 6 tháng gần nhất) | 0.06 | 0.034 | 0.042 | 74% |
| 85 | `BURG_12M_ACTIVE_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.06 | 0.049 | 0.004 | 0% |
| 86 | `BURG_6M_ACTIVE_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất) | 0.06 | 0.033 | 0.028 | 76% |
| 87 | `BURG_ALL_ACTIVE_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, toàn bộ lịch sử) | 0.05 | 0.020 | 0.005 | 0% |
| 88 | `BURG_6M_ALL_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác, mở trong 6 tháng gần nhất) | 0.05 | 0.033 | 0.050 | 73% |
| 89 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MAX` | Lớn nhất dư nợ (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.05 | 0.029 | 0.000 | 29% |
| 90 | `BURG_12M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MIN` | Nhỏ nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.05 | 0.025 | 0.000 | 79% |
| 91 | `BURG_ALL_CLOSED_DAYS_CREDIT_ENDDATE_SUM` | Tổng ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.05 | 0.058 | 0.004 | 0% |
| 92 | `BURG_12M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MAX` | Lớn nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.04 | 0.041 | 0.005 | 79% |
| 93 | `BURG_6M_CONS_DAYS_CREDIT_ENDDATE_MIN` | Nhỏ nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác vay tiêu dùng, mở trong 6 tháng gần nhất) | 0.04 | 0.026 | 0.050 | 79% |
| 94 | `BURG_12M_ACTIVE_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.04 | 0.031 | 0.069 | 55% |
| 95 | `BURG_3M_ALL_AMT_CREDIT_SUM_MAX` | Lớn nhất số tiền vay / hạn mức (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.04 | 0.029 | 0.044 | 87% |
| 96 | `BURG_6M_ALL_AMT_CREDIT_SUM_DEBT_SUM` | Tổng dư nợ (khoản vay ở tổ chức khác, mở trong 6 tháng gần nhất) | 0.03 | 0.025 | 0.018 | 0% |
| 97 | `BURG_ALL_ALL_AMT_CREDIT_SUM_DEBT_MIN` | Nhỏ nhất dư nợ (khoản vay ở tổ chức khác, toàn bộ lịch sử) | 0.03 | 0.034 | 0.002 | 17% |
| 98 | `BURG_3M_ALL_DAYS_CREDIT_ENDDATE_MAX` | Lớn nhất ngày đáo hạn (số ngày so với ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.03 | 0.029 | 0.034 | 89% |
| 99 | `BURG_12M_CARD_AMT_CREDIT_SUM_DEBT_SUM` | Tổng dư nợ (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất) | 0.03 | 0.041 | 0.001 | 0% |
| 100 | `BURG_3M_ALL_DAYS_CREDIT_MIN` | Nhỏ nhất ngày mở khoản vay (số ngày trước ngày nộp đơn) (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.03 | 0.025 | 0.008 | 87% |
| 101 | `BURG_3M_ALL_AMT_CREDIT_SUM_DEBT_SUM` | Tổng dư nợ (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.03 | 0.022 | 0.003 | 0% |
| 102 | `BURG_24M_ALL_CNT` | Số khoản vay ở tổ chức khác, mở trong 24 tháng gần nhất | 0.02 | 0.032 | 0.002 | 0% |
| 103 | `BURG_24M_CARD_CNT` | Số khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất | 0.02 | 0.030 | 0.000 | 0% |
| 104 | `BURG_24M_ACTIVE_AMT_CREDIT_MAX_OVERDUE_MIN` | Nhỏ nhất số tiền quá hạn lớn nhất từng có (khoản vay ở tổ chức khác đang hoạt động, mở trong 24 tháng gần nhất) | 0.02 | 0.031 | 0.007 | 71% |
| 105 | `BURG_ALL_CONS_AMT_CREDIT_SUM_DEBT_MIN` | Nhỏ nhất dư nợ (khoản vay ở tổ chức khác vay tiêu dùng, toàn bộ lịch sử) | 0.01 | 0.025 | 0.001 | 23% |
| 106 | `BURG_12M_ALL_CNT` | Số khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất | 0.01 | 0.045 | 0.001 | 0% |
| 107 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MEAN` | Trung bình dư nợ (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.01 | 0.029 | 0.000 | 29% |
| 108 | `BURG_12M_ACTIVE_CNT` | Số khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất | 0.01 | 0.050 | 0.002 | 0% |
| 109 | `BURG_24M_CARD_CREDIT_DAY_OVERDUE_MIN` | Nhỏ nhất số ngày đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.00 | 0.021 | 0.000 | 66% |
| 110 | `BURG_6M_ACTIVE_CNT` | Số khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất | 0.00 | 0.039 | 0.026 | 0% |
| 111 | `BURG_3M_ACTIVE_CNT` | Số khoản vay ở tổ chức khác đang hoạt động, mở trong 3 tháng gần nhất | 0.00 | 0.026 | 0.007 | 0% |
| 112 | `BURG_12M_ALL_CREDIT_DAY_OVERDUE_MEAN` | Trung bình số ngày đang quá hạn (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.00 | 0.020 | 0.000 | 51% |
| 113 | `BURG_24M_CARD_CNT_CREDIT_PROLONG_MEAN` | Trung bình số lần gia hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.00 | 0.021 | 0.000 | 66% |
| 114 | `BURG_12M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MIN` | Nhỏ nhất số tiền đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.00 | 0.030 | 0.000 | 55% |
| 115 | `BURG_ALL_CLOSED_CNT_CREDIT_PROLONG_MEAN` | Trung bình số lần gia hạn (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.00 | 0.033 | 0.000 | 25% |
| 116 | `BURG_ALL_CLOSED_CREDIT_DAY_OVERDUE_MAX` | Lớn nhất số ngày đang quá hạn (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.00 | 0.033 | 0.000 | 25% |
| 117 | `BURG_ALL_CLOSED_CREDIT_DAY_OVERDUE_MEAN` | Trung bình số ngày đang quá hạn (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.00 | 0.033 | 0.000 | 25% |
| 118 | `BURG_12M_CARD_CNT` | Số khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất | 0.00 | 0.037 | 0.003 | 0% |
| 119 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình số tiền đang quá hạn (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.00 | 0.033 | 0.000 | 25% |
| 120 | `BURG_12M_CARD_CREDIT_DAY_OVERDUE_MAX` | Lớn nhất số ngày đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất) | 0.00 | 0.031 | 0.000 | 80% |
| 121 | `BURG_12M_CARD_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình số tiền đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 12 tháng gần nhất) | 0.00 | 0.031 | 0.000 | 80% |
| 122 | `BURG_6M_ACTIVE_AMT_CREDIT_SUM_OVERDUE_MAX` | Lớn nhất số tiền đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất) | 0.00 | 0.029 | 0.000 | 74% |
| 123 | `BURG_6M_ACTIVE_CREDIT_DAY_OVERDUE_MIN` | Nhỏ nhất số ngày đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất) | 0.00 | 0.029 | 0.000 | 74% |
| 124 | `BURG_12M_ACTIVE_CREDIT_DAY_OVERDUE_MIN` | Nhỏ nhất số ngày đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.00 | 0.030 | 0.000 | 55% |
| 125 | `BURG_12M_ACTIVE_CREDIT_DAY_OVERDUE_MAX` | Lớn nhất số ngày đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 12 tháng gần nhất) | 0.00 | 0.030 | 0.000 | 55% |
| 126 | `BURG_ALL_CLOSED_AMT_CREDIT_SUM_DEBT_MIN` | Nhỏ nhất dư nợ (khoản vay ở tổ chức khác đã đóng, toàn bộ lịch sử) | 0.00 | 0.029 | 0.000 | 29% |
| 127 | `BURG_6M_ACTIVE_CREDIT_DAY_OVERDUE_MAX` | Lớn nhất số ngày đang quá hạn (khoản vay ở tổ chức khác đang hoạt động, mở trong 6 tháng gần nhất) | 0.00 | 0.029 | 0.000 | 74% |
| 128 | `BURG_6M_ALL_CNT` | Số khoản vay ở tổ chức khác, mở trong 6 tháng gần nhất | 0.00 | 0.028 | 0.005 | 0% |
| 129 | `BURG_24M_CARD_AMT_CREDIT_SUM_OVERDUE_MIN` | Nhỏ nhất số tiền đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.00 | 0.021 | 0.000 | 66% |
| 130 | `BURG_3M_ALL_CREDIT_DAY_OVERDUE_MEAN` | Trung bình số ngày đang quá hạn (khoản vay ở tổ chức khác, mở trong 3 tháng gần nhất) | 0.00 | 0.024 | 0.000 | 87% |
| 131 | `BURG_6M_CARD_CNT` | Số khoản vay ở tổ chức khác thẻ tín dụng, mở trong 6 tháng gần nhất | 0.00 | 0.024 | 0.011 | 0% |
| 132 | `BURG_12M_CONS_CNT` | Số khoản vay ở tổ chức khác vay tiêu dùng, mở trong 12 tháng gần nhất | 0.00 | 0.021 | 0.001 | 0% |
| 133 | `BURG_24M_CARD_AMT_CREDIT_SUM_OVERDUE_MEAN` | Trung bình số tiền đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.00 | 0.021 | 0.000 | 66% |
| 134 | `BURG_24M_CARD_CREDIT_DAY_OVERDUE_MAX` | Lớn nhất số ngày đang quá hạn (khoản vay ở tổ chức khác thẻ tín dụng, mở trong 24 tháng gần nhất) | 0.00 | 0.021 | 0.000 | 66% |
| 135 | `BURG_12M_ALL_CNT_CREDIT_PROLONG_MEAN` | Trung bình số lần gia hạn (khoản vay ở tổ chức khác, mở trong 12 tháng gần nhất) | 0.00 | 0.020 | 0.000 | 51% |

## 6. Thẻ tín dụng (credit_card_balance)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CCG_3M_ALL_UTIL_MAX` | Lớn nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 1.38 | 0.087 | 0.004 | 79% |
| 2 | `CCG_24M_ALL_UTIL_MAX` | Lớn nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.30 | 0.077 | 0.011 | 74% |
| 3 | `CC_ATM_CNT_MEAN` | Số lần rút ATM TB mỗi tháng | 0.25 | 0.052 | 0.029 | 80% |
| 4 | `CCG_6M_ALL_AMT_DRAWINGS_ATM_CURRENT_MEAN` | Trung bình số tiền rút ATM (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.18 | 0.035 | 0.022 | 80% |
| 5 | `CCG_12M_ALL_CNT_DRAWINGS_CURRENT_MAX` | Lớn nhất số lần giao dịch (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.14 | 0.060 | 0.003 | 72% |
| 6 | `CCG_3M_ALL_PAY_TO_MIN_MAX` | Lớn nhất tỷ lệ tiền trả / mức tối thiểu (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.14 | 0.054 | 0.010 | 90% |
| 7 | `CCG_6M_ALL_CNT_DRAWINGS_CURRENT_MAX` | Lớn nhất số lần giao dịch (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.14 | 0.049 | 0.005 | 72% |
| 8 | `CCG_3M_ALL_CNT_DRAWINGS_CURRENT_MEAN` | Trung bình số lần giao dịch (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.13 | 0.030 | 0.000 | 72% |
| 9 | `CCG_3M_ALL_PAY_TO_MIN_MIN` | Nhỏ nhất tỷ lệ tiền trả / mức tối thiểu (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.11 | 0.055 | 0.013 | 90% |
| 10 | `CC_ATM_MONTH_RATE` | Tỷ lệ tháng có rút ATM | 0.10 | 0.054 | 0.026 | 72% |
| 11 | `CCG_12M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Lớn nhất số tiền rút ATM (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.09 | 0.038 | 0.004 | 80% |
| 12 | `CCG_ALL_ALL_UTIL_MEAN` | Trung bình tỷ lệ dùng hạn mức (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.09 | 0.067 | 0.017 | 72% |
| 13 | `CC_ATM_SHARE` | Tỷ trọng rút ATM / tổng chi tiêu thẻ | 0.09 | 0.023 | 0.014 | 81% |
| 14 | `CCG_3M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Lớn nhất số tiền rút ATM (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.08 | 0.026 | 0.008 | 80% |
| 15 | `CCG_24M_ALL_UTIL_MEAN` | Trung bình tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.08 | 0.070 | 0.009 | 74% |
| 16 | `CCG_ALL_ALL_UTIL_MAX` | Lớn nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.07 | 0.045 | 0.019 | 72% |
| 17 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_MEAN` | Trung bình số tiền rút ATM (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.07 | 0.044 | 0.009 | 80% |
| 18 | `CCG_ALL_ALL_CNT_DRAWINGS_CURRENT_MEAN` | Trung bình số lần giao dịch (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.06 | 0.060 | 0.007 | 72% |
| 19 | `CCG_ALL_ALL_AMT_BALANCE_MIN` | Nhỏ nhất dư nợ thẻ (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.06 | 0.036 | 0.004 | 72% |
| 20 | `CCG_12M_ALL_AMT_BALANCE_MEAN` | Trung bình dư nợ thẻ (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.06 | 0.054 | 0.006 | 72% |
| 21 | `CCG_24M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MEAN` | Trung bình số tiền trả thẻ (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.05 | 0.045 | 0.003 | 72% |
| 22 | `CCG_12M_ALL_PAY_TO_MIN_MIN` | Nhỏ nhất tỷ lệ tiền trả / mức tối thiểu (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.05 | 0.047 | 0.007 | 88% |
| 23 | `CCG_24M_ALL_AMT_BALANCE_MAX` | Lớn nhất dư nợ thẻ (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.05 | 0.041 | 0.006 | 72% |
| 24 | `CCG_ALL_ALL_UTIL_MIN` | Nhỏ nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.04 | 0.038 | 0.005 | 72% |
| 25 | `CCG_12M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Lớn nhất số tiền trả thẻ (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.04 | 0.034 | 0.003 | 72% |
| 26 | `CCG_6M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Lớn nhất số tiền rút ATM (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.04 | 0.034 | 0.018 | 80% |
| 27 | `CCG_3M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MIN` | Nhỏ nhất số tiền trả thẻ (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.04 | 0.025 | 0.001 | 72% |
| 28 | `CCG_24M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Lớn nhất số tiền trả thẻ (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.04 | 0.051 | 0.003 | 72% |
| 29 | `CCG_12M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Lớn nhất số tiền chi tiêu (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.03 | 0.048 | 0.003 | 72% |
| 30 | `CCG_6M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MEAN` | Trung bình số tiền trả thẻ (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.03 | 0.046 | 0.006 | 72% |
| 31 | `CCG_6M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Lớn nhất số tiền trả thẻ (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.03 | 0.047 | 0.008 | 72% |
| 32 | `CCG_24M_ALL_AMT_DRAWINGS_CURRENT_MEAN` | Trung bình số tiền chi tiêu (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.03 | 0.050 | 0.009 | 72% |
| 33 | `CCG_6M_ALL_UTIL_MIN` | Nhỏ nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.03 | 0.044 | 0.005 | 78% |
| 34 | `CCG_24M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Lớn nhất số tiền chi tiêu (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.03 | 0.047 | 0.003 | 72% |
| 35 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_SUM` | Tổng số tiền rút ATM (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.03 | 0.039 | 0.001 | 0% |
| 36 | `CCG_ALL_ALL_AMT_DRAWINGS_CURRENT_MAX` | Lớn nhất số tiền chi tiêu (tháng lịch sử thẻ, toàn bộ lịch sử) | 0.02 | 0.022 | 0.014 | 72% |
| 37 | `CCG_6M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Lớn nhất số tiền chi tiêu (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.02 | 0.033 | 0.011 | 72% |
| 38 | `CCG_6M_ALL_PAY_TO_MIN_MIN` | Nhỏ nhất tỷ lệ tiền trả / mức tối thiểu (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.02 | 0.049 | 0.011 | 89% |
| 39 | `CCG_3M_ALL_AMT_PAYMENT_TOTAL_CURRENT_MAX` | Lớn nhất số tiền trả thẻ (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.02 | 0.047 | 0.001 | 72% |
| 40 | `CCG_3M_ALL_AMT_DRAWINGS_CURRENT_MAX` | Lớn nhất số tiền chi tiêu (tháng lịch sử thẻ, trong 3 tháng gần nhất) | 0.02 | 0.047 | 0.003 | 72% |
| 41 | `CCG_24M_ALL_AMT_DRAWINGS_ATM_CURRENT_MAX` | Lớn nhất số tiền rút ATM (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.02 | 0.038 | 0.005 | 80% |
| 42 | `CCG_12M_ALL_AMT_DRAWINGS_CURRENT_SUM` | Tổng số tiền chi tiêu (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.02 | 0.038 | 0.002 | 0% |
| 43 | `CCG_12M_ALL_UTIL_MIN` | Nhỏ nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.02 | 0.026 | 0.001 | 77% |
| 44 | `CCG_24M_ALL_UTIL_MIN` | Nhỏ nhất tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 24 tháng gần nhất) | 0.01 | 0.021 | 0.002 | 74% |
| 45 | `CCG_6M_ALL_AMT_DRAWINGS_CURRENT_SUM` | Tổng số tiền chi tiêu (tháng lịch sử thẻ, trong 6 tháng gần nhất) | 0.01 | 0.039 | 0.001 | 0% |
| 46 | `CCG_12M_ALL_AMT_BALANCE_MIN` | Nhỏ nhất dư nợ thẻ (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.01 | 0.028 | 0.002 | 72% |
| 47 | `CCG_12M_ALL_CNT_DRAWINGS_CURRENT_SUM` | Tổng số lần giao dịch (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.01 | 0.044 | 0.001 | 0% |
| 48 | `CCG_12M_ALL_UTIL_SUM` | Tổng tỷ lệ dùng hạn mức (tháng lịch sử thẻ, trong 12 tháng gần nhất) | 0.01 | 0.049 | 0.001 | 0% |

## 7. Vay mua hàng trả góp (POS_CASH_balance)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `POSG_ALL_ALL_REMAIN_RATIO_MEAN` | Trung bình tỷ lệ kỳ còn lại / tổng số kỳ (tháng lịch sử POS, toàn bộ lịch sử) | 0.86 | 0.028 | 0.007 | 6% |
| 2 | `POSG_ALL_ACT_CNT` | Số tháng lịch sử POS hợp đồng đang hoạt động, toàn bộ lịch sử | 0.42 | 0.029 | 0.009 | 0% |
| 3 | `POSG_ALL_ACT_SK_DPD_DEF_MEAN` | Trung bình số ngày quá hạn (sau dung sai) (tháng lịch sử POS hợp đồng đang hoạt động, toàn bộ lịch sử) | 0.23 | 0.023 | 0.002 | 6% |
| 4 | `POS_LOAN_CNT` | Số khoản vay POS | 0.17 | 0.027 | 0.007 | 0% |
| 5 | `POS_DPD_DEF_RATE` | Tỷ lệ tháng quá hạn (sau dung sai) | 0.16 | 0.023 | 0.003 | 6% |
| 6 | `POS_DPD_DEF_MAX` | Số ngày quá hạn lớn nhất (sau dung sai) | 0.09 | 0.020 | 0.002 | 6% |
| 7 | `POSG_24M_ACT_IS_DPD_MAX` | Có ít nhất 1 lần quá hạn (tháng lịch sử POS hợp đồng đang hoạt động, trong 24 tháng gần nhất) | 0.06 | 0.041 | 0.000 | 21% |
| 8 | `POSG_12M_ACT_IS_DPD_MAX` | Có ít nhất 1 lần quá hạn (tháng lịch sử POS hợp đồng đang hoạt động, trong 12 tháng gần nhất) | 0.04 | 0.033 | 0.000 | 35% |
| 9 | `POSG_6M_ACT_IS_DPD_MAX` | Có ít nhất 1 lần quá hạn (tháng lịch sử POS hợp đồng đang hoạt động, trong 6 tháng gần nhất) | 0.04 | 0.026 | 0.000 | 49% |
| 10 | `POSG_3M_ACT_IS_DPD_MAX` | Có ít nhất 1 lần quá hạn (tháng lịch sử POS hợp đồng đang hoạt động, trong 3 tháng gần nhất) | 0.02 | 0.023 | 0.000 | 57% |

## 8. Biến phân loại

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `ORGANIZATION_TYPE` | Loại tổ chức nơi làm việc | 6.42 | – | – | – |
| 2 | `OCCUPATION_TYPE` | Nghề nghiệp | 1.27 | – | – | – |
| 3 | `CODE_GENDER` | Giới tính | 0.75 | – | – | – |
| 4 | `NAME_EDUCATION_TYPE` | Trình độ học vấn | 0.74 | – | – | – |
| 5 | `NAME_FAMILY_STATUS` | Tình trạng hôn nhân | 0.32 | – | – | – |
| 6 | `WEEKDAY_APPR_PROCESS_START` | Thứ trong tuần nộp hồ sơ | 0.14 | – | – | – |
| 7 | `NAME_INCOME_TYPE` | Loại thu nhập | 0.13 | – | – | – |
| 8 | `WALLSMATERIAL_MODE` | Vật liệu tường nhà | 0.08 | – | – | – |
| 9 | `FLAG_OWN_CAR` | Có ô tô | 0.06 | – | – | – |
| 10 | `NAME_TYPE_SUITE` | Người đi cùng khi nộp hồ sơ | 0.03 | – | – | – |
| 11 | `NAME_HOUSING_TYPE` | Loại nhà ở | 0.02 | – | – | – |
| 12 | `NAME_CONTRACT_TYPE` | Loại hợp đồng (cash / revolving) | 0.01 | – | – | – |
| 13 | `FONDKAPREMONT_MODE` | Loại quỹ sửa chữa tòa nhà | 0.01 | – | – | – |
| 14 | `FLAG_OWN_REALTY` | Có bất động sản | 0.00 | – | – | – |
| 15 | `EMERGENCYSTATE_MODE` | Tòa nhà trong tình trạng khẩn cấp | 0.00 | – | – | – |
| 16 | `HOUSETYPE_MODE` | Loại nhà | 0.00 | – | – | – |
