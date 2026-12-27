# Danh sách biến của mô hình A-score

> File tự sinh bởi `scripts/make_feature_list.py` (chạy ở cuối `m2_model.ipynb`). Không sửa tay.

- Ngày cập nhật: 2026-12-26
- Mô hình: LightGBM, train ngày 2026-12-26, 1175 cây
- Số biến: **86** (70 biến số, 16 biến phân loại)
- Gini: train 0.6694 / valid 0.5623 / OOT 0.5691

Cột: **Gain %** = tỷ trọng đóng góp trong mô hình (tổng 100%); **IV** = sức phân biệt tốt/xấu; **PSI** = lệch phân phối train vs application_test (< 0.1 là ổn định); **Miss** = tỷ lệ thiếu trên train.

## Tổng quan theo nhóm

| Nhóm | Số biến | Gain % |
|---|---|---|
| 1. Điểm tín dụng bên ngoài | 6 | 39.4 |
| 2. Hồ sơ vay hiện tại (application) | 23 | 16.0 |
| 3. Đơn vay cũ tại Home Credit (previous_application) | 11 | 10.6 |
| 4. Lịch sử trả góp (installments_payments) | 10 | 7.9 |
| 5. Khoản vay tại tổ chức khác (bureau) | 9 | 7.2 |
| 6. Thẻ tín dụng (credit_card_balance) | 7 | 3.8 |
| 7. Vay mua hàng trả góp (POS_CASH_balance) | 4 | 2.4 |
| 8. Biến phân loại | 16 | 12.8 |

## 1. Điểm tín dụng bên ngoài

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `EXT_MEAN` | Trung bình 3 điểm EXT_SOURCE | 19.19 | 0.599 | 0.012 | 0% |
| 2 | `EXT_MIN` | Điểm EXT thấp nhất | 7.22 | 0.459 | 0.016 | 0% |
| 3 | `EXT_MAX` | Điểm EXT cao nhất | 5.53 | 0.441 | 0.004 | 0% |
| 4 | `EXT_SOURCE_3` | Điểm nguồn ngoài 3 | 3.93 | 0.326 | 0.006 | 20% |
| 5 | `EXT_SOURCE_2` | Điểm nguồn ngoài 2 | 1.81 | 0.300 | 0.011 | 0% |
| 6 | `EXT_SOURCE_1` | Điểm nguồn ngoài 1 | 1.70 | 0.159 | 0.006 | 57% |

## 2. Hồ sơ vay hiện tại (application)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CREDIT_GOODS` | Số tiền vay / giá hàng hóa | 2.35 | 0.075 | 0.075 | 0% |
| 2 | `EMPLOYED_YEARS` | Số năm làm việc | 1.97 | 0.110 | 0.009 | 18% |
| 3 | `AMT_GOODS_PRICE` | Giá hàng hóa | 1.94 | 0.097 | 0.082 | 0% |
| 4 | `AMT_ANNUITY` | Số tiền trả góp mỗi kỳ | 1.67 | 0.032 | 0.033 | 0% |
| 5 | `AGE` | Tuổi | 1.43 | 0.081 | 0.001 | 0% |
| 6 | `DAYS_ID_PUBLISH` | Số ngày từ lần đổi giấy tờ tùy thân | 1.02 | 0.042 | 0.067 | 0% |
| 7 | `OWN_CAR_AGE` | Tuổi xe ô tô | 0.78 | 0.020 | 0.017 | 66% |
| 8 | `REGION_POPULATION_RELATIVE` | Mật độ dân số vùng sinh sống | 0.78 | 0.040 | 0.004 | 0% |
| 9 | `DAYS_LAST_PHONE_CHANGE` | Số ngày từ lần đổi số điện thoại | 0.70 | 0.049 | 0.051 | 0% |
| 10 | `DAYS_REGISTRATION` | Số ngày từ lần đổi đăng ký cư trú | 0.56 | 0.030 | 0.002 | 0% |
| 11 | `YEARS_BEGINEXPLUATATION_AVG` | Tòa nhà nơi ở: số năm đã đưa vào sử dụng | 0.40 | 0.031 | 0.003 | 49% |
| 12 | `REGION_RATING_CLIENT_W_CITY` | Xếp hạng vùng có tính thành phố (1–3) | 0.36 | 0.053 | 0.002 | 0% |
| 13 | `APARTMENTS_AVG` | Tòa nhà nơi ở: diện tích căn hộ | 0.34 | 0.035 | 0.003 | 51% |
| 14 | `TOTALAREA_MODE` | Tòa nhà nơi ở: tổng diện tích | 0.33 | 0.037 | 0.003 | 48% |
| 15 | `FLAG_DOCUMENT_3` | Có nộp giấy tờ số 3 | 0.31 | 0.028 | 0.032 | 0% |
| 16 | `BASEMENTAREA_AVG` | Tòa nhà nơi ở: diện tích tầng hầm | 0.21 | 0.024 | 0.002 | 59% |
| 17 | `ENTRANCES_AVG` | Tòa nhà nơi ở: số lối vào | 0.21 | 0.029 | 0.001 | 50% |
| 18 | `NONLIVINGAREA_AVG` | Tòa nhà nơi ở: diện tích không để ở | 0.20 | 0.023 | 0.000 | 55% |
| 19 | `FLOORSMAX_AVG` | Tòa nhà nơi ở: số tầng tối đa | 0.14 | 0.039 | 0.004 | 50% |
| 20 | `ELEVATORS_AVG` | Tòa nhà nơi ở: số thang máy | 0.12 | 0.033 | 0.003 | 53% |
| 21 | `REG_CITY_NOT_LIVE_CITY` | Thành phố đăng ký khác nơi sống | 0.10 | 0.022 | 0.000 | 0% |
| 22 | `REG_CITY_NOT_WORK_CITY` | Thành phố đăng ký khác nơi làm việc | 0.02 | 0.032 | 0.000 | 0% |
| 23 | `DAYS_EMPLOYED_ANOM` | Cờ DAYS_EMPLOYED = 365243 (hưu trí / không đi làm) | 0.02 | 0.029 | 0.001 | 0% |

## 3. Đơn vay cũ tại Home Credit (previous_application)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `PREV_PAY_RATIO_MEAN` | TB (tổng phải trả / tiền vay) các khoản đã duyệt | 2.45 | 0.055 | 0.002 | 6% |
| 2 | `PREV_CREDIT_APP_RATIO_MEAN` | TB (tiền được duyệt / tiền xin vay) | 1.67 | 0.068 | 0.003 | 6% |
| 3 | `PREV_REFUSED_RATE` | Tỷ lệ đơn bị từ chối | 1.31 | 0.068 | 0.003 | 5% |
| 4 | `PREV_FIRST_DAYS` | Đơn đầu tiên cách đây bao nhiêu ngày | 1.08 | 0.043 | 0.029 | 5% |
| 5 | `PREV_RATE_LAST` | Lãi suất năm ước lượng của khoản được duyệt gần nhất | 0.93 | 0.067 | 0.016 | 6% |
| 6 | `PREV_RATE_MIN` | Lãi suất năm ước lượng thấp nhất | 0.86 | 0.066 | 0.015 | 6% |
| 7 | `PREV_CREDIT_APP_RATIO_MIN` | Tỷ lệ tiền được duyệt / tiền xin thấp nhất | 0.75 | 0.045 | 0.008 | 6% |
| 8 | `PREV_RATE_MEAN` | Lãi suất năm ước lượng trung bình | 0.59 | 0.057 | 0.011 | 6% |
| 9 | `PREV_APPROVED_RATE` | Tỷ lệ đơn được duyệt | 0.57 | 0.064 | 0.014 | 5% |
| 10 | `PREV365_REFUSED_CNT` | Số đơn bị từ chối trong 1 năm gần nhất | 0.20 | 0.031 | 0.000 | 0% |
| 11 | `PREV_REFUSED_CNT` | Số đơn bị từ chối | 0.16 | 0.045 | 0.006 | 0% |

## 4. Lịch sử trả góp (installments_payments)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `ANNUITY_TO_MAX_INST` | Annuity hiện tại / kỳ trả lớn nhất từng có | 1.16 | 0.023 | 0.002 | 14% |
| 2 | `INS180_LATE_MAX` | Số ngày trễ lớn nhất trong 180 ngày | 1.07 | 0.049 | 0.001 | 40% |
| 3 | `INS_LATE_RATE` | Tỷ lệ kỳ trả trễ | 1.05 | 0.054 | 0.008 | 5% |
| 4 | `INS1000_DAYS_DIFF_MEAN` | Số ngày trả so với hạn, TB theo khoản vay (âm = sớm), 1000 ngày | 0.96 | 0.037 | 0.003 | 14% |
| 5 | `INS_LATE_MEAN` | Số ngày trễ trung bình | 0.92 | 0.044 | 0.010 | 5% |
| 6 | `INS_INST_MAX` | Kỳ trả lớn nhất từng có | 0.90 | 0.024 | 0.011 | 14% |
| 7 | `INS1000_DAYS_DIFF_MAX` | Số ngày trả so với hạn, khoản vay tệ nhất, 1000 ngày | 0.82 | 0.046 | 0.005 | 14% |
| 8 | `INS180_LATE_RATE` | Tỷ lệ kỳ trả trễ trong 180 ngày | 0.54 | 0.044 | 0.003 | 40% |
| 9 | `INS_LATE_MAX` | Số ngày trễ lớn nhất | 0.33 | 0.031 | 0.005 | 5% |
| 10 | `INS180_CNT` | Số kỳ đến hạn trong 180 ngày | 0.17 | 0.026 | 0.006 | 0% |

## 5. Khoản vay tại tổ chức khác (bureau)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `BUR_DEBT_RATIO` | Dư nợ / hạn mức các khoản đang hoạt động | 1.68 | 0.053 | 0.012 | 30% |
| 2 | `BUR_LAST_DAYS` | Khoản gần nhất mở cách đây bao nhiêu ngày | 1.33 | 0.081 | 0.045 | 14% |
| 3 | `BUR_MAX_ENDDATE` | Ngày đáo hạn xa nhất | 1.08 | 0.044 | 0.013 | 15% |
| 4 | `BUR_ACTIVE_RATIO` | Tỷ lệ khoản đang hoạt động | 0.90 | 0.089 | 0.005 | 14% |
| 5 | `BUR365_CREDIT_SUM` | Tổng hạn mức mở trong 1 năm | 0.84 | 0.024 | 0.002 | 0% |
| 6 | `BUR_FIRST_DAYS` | Khoản đầu tiên mở cách đây bao nhiêu ngày | 0.68 | 0.081 | 0.029 | 14% |
| 7 | `BUR_ACTIVE_CNT` | Số khoản đang hoạt động | 0.37 | 0.020 | 0.002 | 0% |
| 8 | `BUR730_CNT` | Số khoản mở trong 2 năm | 0.21 | 0.032 | 0.002 | 0% |
| 9 | `BUR365_CNT` | Số khoản mở trong 1 năm | 0.06 | 0.044 | 0.001 | 0% |

## 6. Thẻ tín dụng (credit_card_balance)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `CC6M_UTIL_MEAN` | Tỷ lệ sử dụng hạn mức TB trong 6 tháng | 1.38 | 0.073 | 0.014 | 78% |
| 2 | `CC_ATM_CNT_MEAN` | Số lần rút ATM TB mỗi tháng | 1.11 | 0.052 | 0.029 | 80% |
| 3 | `CC_UTIL_MAX` | Tỷ lệ sử dụng hạn mức lớn nhất | 0.38 | 0.045 | 0.019 | 72% |
| 4 | `CC_UTIL_MEAN` | Tỷ lệ sử dụng hạn mức TB | 0.35 | 0.067 | 0.017 | 72% |
| 5 | `CC_ATM_MONTH_RATE` | Tỷ lệ tháng có rút ATM | 0.26 | 0.054 | 0.026 | 72% |
| 6 | `CC_BALANCE_MEAN` | Dư nợ thẻ TB | 0.17 | 0.044 | 0.015 | 72% |
| 7 | `CC_ATM_SHARE` | Tỷ trọng rút ATM / tổng chi tiêu thẻ | 0.14 | 0.023 | 0.014 | 81% |

## 7. Vay mua hàng trả góp (POS_CASH_balance)

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `POS_MONTH_CNT` | Số tháng có lịch sử POS | 1.28 | 0.028 | 0.010 | 0% |
| 2 | `POS_LOAN_CNT` | Số khoản vay POS | 0.47 | 0.027 | 0.007 | 0% |
| 3 | `POS_DPD_DEF_MAX` | Số ngày quá hạn lớn nhất (sau dung sai) | 0.36 | 0.020 | 0.002 | 6% |
| 4 | `POS_DPD_DEF_RATE` | Tỷ lệ tháng quá hạn (sau dung sai) | 0.33 | 0.023 | 0.003 | 6% |

## 8. Biến phân loại

| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |
|---|---|---|---|---|---|---|
| 1 | `ORGANIZATION_TYPE` | Loại tổ chức nơi làm việc | 7.50 | – | – | – |
| 2 | `OCCUPATION_TYPE` | Nghề nghiệp | 1.95 | – | – | – |
| 3 | `CODE_GENDER` | Giới tính | 0.95 | – | – | – |
| 4 | `NAME_EDUCATION_TYPE` | Trình độ học vấn | 0.90 | – | – | – |
| 5 | `NAME_FAMILY_STATUS` | Tình trạng hôn nhân | 0.45 | – | – | – |
| 6 | `WEEKDAY_APPR_PROCESS_START` | Thứ trong tuần nộp hồ sơ | 0.35 | – | – | – |
| 7 | `NAME_INCOME_TYPE` | Loại thu nhập | 0.20 | – | – | – |
| 8 | `FLAG_OWN_CAR` | Có ô tô | 0.14 | – | – | – |
| 9 | `WALLSMATERIAL_MODE` | Vật liệu tường nhà | 0.13 | – | – | – |
| 10 | `NAME_HOUSING_TYPE` | Loại nhà ở | 0.07 | – | – | – |
| 11 | `NAME_TYPE_SUITE` | Người đi cùng khi nộp hồ sơ | 0.05 | – | – | – |
| 12 | `NAME_CONTRACT_TYPE` | Loại hợp đồng (cash / revolving) | 0.03 | – | – | – |
| 13 | `FONDKAPREMONT_MODE` | Loại quỹ sửa chữa tòa nhà | 0.01 | – | – | – |
| 14 | `FLAG_OWN_REALTY` | Có bất động sản | 0.01 | – | – | – |
| 15 | `EMERGENCYSTATE_MODE` | Tòa nhà trong tình trạng khẩn cấp | 0.01 | – | – | – |
| 16 | `HOUSETYPE_MODE` | Loại nhà | 0.00 | – | – | – |
