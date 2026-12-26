# Mốc 1 – Ghi chú

## 1. Target

`TARGET = 1`: khách hàng gặp khó khăn trả nợ – trễ hạn quá X ngày ở ít nhất một trong Y kỳ trả góp đầu tiên. `TARGET = 0`: các trường hợp còn lại. Bad rate 8,07% (24.825 / 307.511).

Đây là định nghĩa **early default**, phù hợp cho A-score (dự báo tại thời điểm nộp đơn).

Hạn chế khi không có ngày giải ngân: không biết X, Y và độ dài cửa sổ quan sát; không dựng được vintage; không chia được tập theo thời gian thật.

## 2. Cách chia tập

- Bỏ 4 dòng `CODE_GENDER = XNA` → còn 307.507 hồ sơ
- **OOT** = 20% hồ sơ có `SK_ID_CURR` lớn nhất (> 384.696). Giả định: mã hồ sơ cấp tăng dần theo thời gian
- 80% còn lại chia ngẫu nhiên 60 / 20 / 20, `stratify` theo TARGET, `random_state = 42`

| Tập | Số dòng | Bad rate |
|---|---|---|
| train | 147.603 | 8,11% |
| valid | 49.201 | 8,11% |
| test | 49.201 | 8,11% |
| oot | 61.502 | 7,94% |
| application_test (Kaggle) | 48.744 | – |

Hạn chế: không kiểm chứng được `SK_ID_CURR` có theo thời gian hay không → kiểm tra lại bằng PSI Train so với OOT ở Mốc 2.

## 3. Kiểm tra

- Số dòng bằng bảng application (307.507 / 48.744), `SK_ID_CURR` không trùng, không có giá trị inf
- AUC đơn biến: cao nhất `EXT_MEAN` 0,717 → không có dấu hiệu leakage
- `bureau_balance` phủ 30% khách ở train nhưng 87% ở application_test → cân nhắc loại `BB_*`, `HAS_BB` ở Mốc 2

## 4. Danh sách feature

### Cột gốc application (87 cột, mô tả theo HomeCredit_columns_description)

Đã bỏ: các cột `_MODE` / `_MEDI` trùng với `_AVG`, `DAYS_BIRTH` (thay bằng `AGE`), `DAYS_EMPLOYED` (thay bằng `EMPLOYED_YEARS`), `FLAG_EMP_PHONE` (≈ `DAYS_EMPLOYED_ANOM`), `OBS_60_CNT_SOCIAL_CIRCLE`, `DEF_60_CNT_SOCIAL_CIRCLE` (trùng bản _30).

| Biến | Mô tả |
|---|---|
| `NAME_CONTRACT_TYPE` | Identification if loan is cash or revolving |
| `CODE_GENDER` | Gender of the client |
| `FLAG_OWN_CAR` | Flag if the client owns a car |
| `FLAG_OWN_REALTY` | Flag if client owns a house or flat |
| `CNT_CHILDREN` | Number of children the client has |
| `AMT_INCOME_TOTAL` | Income of the client |
| `AMT_CREDIT` | Credit amount of the loan |
| `AMT_ANNUITY` | Loan annuity |
| `AMT_GOODS_PRICE` | For consumer loans it is the price of the goods for which the loan is given |
| `NAME_TYPE_SUITE` | Who was accompanying client when he was applying for the loan |
| `NAME_INCOME_TYPE` | Clients income type (businessman, working, maternity leave,) |
| `NAME_EDUCATION_TYPE` | Level of highest education the client achieved |
| `NAME_FAMILY_STATUS` | Family status of the client |
| `NAME_HOUSING_TYPE` | What is the housing situation of the client (renting, living with parents, ...) |
| `REGION_POPULATION_RELATIVE` | Normalized population of region where client lives (higher number means the client lives in more populated region) |
| `DAYS_REGISTRATION` | How many days before the application did client change his registration |
| `DAYS_ID_PUBLISH` | How many days before the application did client change the identity document with which he applied for the loan |
| `OWN_CAR_AGE` | Age of client's car |
| `FLAG_MOBIL` | Did client provide mobile phone (1=YES, 0=NO) |
| `FLAG_WORK_PHONE` | Did client provide home phone (1=YES, 0=NO) |
| `FLAG_CONT_MOBILE` | Was mobile phone reachable (1=YES, 0=NO) |
| `FLAG_PHONE` | Did client provide home phone (1=YES, 0=NO) |
| `FLAG_EMAIL` | Did client provide email (1=YES, 0=NO) |
| `OCCUPATION_TYPE` | What kind of occupation does the client have |
| `CNT_FAM_MEMBERS` | How many family members does client have |
| `REGION_RATING_CLIENT` | Our rating of the region where client lives (1,2,3) |
| `REGION_RATING_CLIENT_W_CITY` | Our rating of the region where client lives with taking city into account (1,2,3) |
| `WEEKDAY_APPR_PROCESS_START` | On which day of the week did the client apply for the loan |
| `HOUR_APPR_PROCESS_START` | Approximately at what hour did the client apply for the loan |
| `REG_REGION_NOT_LIVE_REGION` | Flag if client's permanent address does not match contact address (1=different, 0=same, at region level) |
| `REG_REGION_NOT_WORK_REGION` | Flag if client's permanent address does not match work address (1=different, 0=same, at region level) |
| `LIVE_REGION_NOT_WORK_REGION` | Flag if client's contact address does not match work address (1=different, 0=same, at region level) |
| `REG_CITY_NOT_LIVE_CITY` | Flag if client's permanent address does not match contact address (1=different, 0=same, at city level) |
| `REG_CITY_NOT_WORK_CITY` | Flag if client's permanent address does not match work address (1=different, 0=same, at city level) |
| `LIVE_CITY_NOT_WORK_CITY` | Flag if client's contact address does not match work address (1=different, 0=same, at city level) |
| `ORGANIZATION_TYPE` | Type of organization where client works |
| `EXT_SOURCE_1` | Normalized score from external data source |
| `EXT_SOURCE_2` | Normalized score from external data source |
| `EXT_SOURCE_3` | Normalized score from external data source |
| `APARTMENTS_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `BASEMENTAREA_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `YEARS_BEGINEXPLUATATION_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `YEARS_BUILD_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `COMMONAREA_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `ELEVATORS_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `ENTRANCES_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `FLOORSMAX_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `FLOORSMIN_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `LANDAREA_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `LIVINGAPARTMENTS_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `LIVINGAREA_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `NONLIVINGAPARTMENTS_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `NONLIVINGAREA_AVG` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `FONDKAPREMONT_MODE` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `HOUSETYPE_MODE` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `TOTALAREA_MODE` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `WALLSMATERIAL_MODE` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `EMERGENCYSTATE_MODE` | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| `OBS_30_CNT_SOCIAL_CIRCLE` | How many observation of client's social surroundings with observable 30 DPD (days past due) default |
| `DEF_30_CNT_SOCIAL_CIRCLE` | How many observation of client's social surroundings defaulted on 30 DPD (days past due) |
| `DAYS_LAST_PHONE_CHANGE` | How many days before application did client change phone |
| `FLAG_DOCUMENT_2` | Did client provide document 2 |
| `FLAG_DOCUMENT_3` | Did client provide document 3 |
| `FLAG_DOCUMENT_4` | Did client provide document 4 |
| `FLAG_DOCUMENT_5` | Did client provide document 5 |
| `FLAG_DOCUMENT_6` | Did client provide document 6 |
| `FLAG_DOCUMENT_7` | Did client provide document 7 |
| `FLAG_DOCUMENT_8` | Did client provide document 8 |
| `FLAG_DOCUMENT_9` | Did client provide document 9 |
| `FLAG_DOCUMENT_10` | Did client provide document 10 |
| `FLAG_DOCUMENT_11` | Did client provide document 11 |
| `FLAG_DOCUMENT_12` | Did client provide document 12 |
| `FLAG_DOCUMENT_13` | Did client provide document 13 |
| `FLAG_DOCUMENT_14` | Did client provide document 14 |
| `FLAG_DOCUMENT_15` | Did client provide document 15 |
| `FLAG_DOCUMENT_16` | Did client provide document 16 |
| `FLAG_DOCUMENT_17` | Did client provide document 17 |
| `FLAG_DOCUMENT_18` | Did client provide document 18 |
| `FLAG_DOCUMENT_19` | Did client provide document 19 |
| `FLAG_DOCUMENT_20` | Did client provide document 20 |
| `FLAG_DOCUMENT_21` | Did client provide document 21 |
| `AMT_REQ_CREDIT_BUREAU_HOUR` | Number of enquiries to Credit Bureau about the client one hour before application |
| `AMT_REQ_CREDIT_BUREAU_DAY` | Number of enquiries to Credit Bureau about the client one day before application (excluding one hour before application) |
| `AMT_REQ_CREDIT_BUREAU_WEEK` | Number of enquiries to Credit Bureau about the client one week before application (excluding one day before application) |
| `AMT_REQ_CREDIT_BUREAU_MON` | Number of enquiries to Credit Bureau about the client one month before application (excluding one week before application) |
| `AMT_REQ_CREDIT_BUREAU_QRT` | Number of enquiries to Credit Bureau about the client 3 month before application (excluding one month before application) |
| `AMT_REQ_CREDIT_BUREAU_YEAR` | Number of enquiries to Credit Bureau about the client one day year (excluding last 3 months before application) |

### Làm sạch application (3.1)

| Biến | Mô tả |
|---|---|
| `AGE` | Tuổi (năm) = -DAYS_BIRTH / 365,25 |
| `EMPLOYED_YEARS` | Số năm làm việc; NaN nếu DAYS_EMPLOYED = 365243 |
| `DAYS_EMPLOYED_ANOM` | Cờ DAYS_EMPLOYED = 365243 (hưu trí / thất nghiệp) |

### Feature từ application (3.2)

| Biến | Mô tả |
|---|---|
| `CREDIT_INCOME` | Số tiền vay / thu nhập năm |
| `ANNUITY_INCOME` | Tiền trả góp / thu nhập năm |
| `CREDIT_GOODS` | Số tiền vay / giá trị hàng hóa |
| `CREDIT_TERM` | Tiền trả góp / số tiền vay (nghịch đảo kỳ hạn) |
| `INCOME_PER_PERSON` | Thu nhập / số thành viên gia đình |
| `EXT_MEAN` | Trung bình EXT_SOURCE_1/2/3 |
| `EXT_MIN` | Nhỏ nhất của EXT_SOURCE_1/2/3 |
| `EXT_MAX` | Lớn nhất của EXT_SOURCE_1/2/3 |
| `EXT_PROD` | Tích EXT_SOURCE_1/2/3 (chỉ khi đủ cả 3) |
| `EXT_NA_CNT` | Số EXT_SOURCE bị thiếu |
| `EMPLOYED_TO_AGE` | Số năm làm việc / tuổi |

### Bureau (3.3)

| Biến | Mô tả |
|---|---|
| `BUR_CNT` | Tổng số khoản vay ở TCTD khác |
| `BUR_ACTIVE_CNT` | Số khoản đang Active |
| `BUR_BAD_CNT` | Số khoản Bad debt / Sold |
| `BUR_OVERDUE_CNT` | Số khoản đang quá hạn |
| `BUR_OVERDUE_SUM` | Tổng tiền đang quá hạn |
| `BUR_MAX_DPD` | Số ngày quá hạn lớn nhất hiện tại |
| `BUR_CARD_CNT` | Số thẻ tín dụng |
| `BUR_PROLONG_SUM` | Tổng số lần gia hạn |
| `BUR_DEBT_SUM` | Tổng dư nợ các khoản Active |
| `BUR_CREDIT_SUM` | Tổng số tiền vay các khoản Active |
| `BUR_LAST_DAYS` | Số ngày từ khoản vay gần nhất |
| `BUR_FIRST_DAYS` | Số ngày từ khoản vay đầu tiên |
| `BUR_MAX_ENDDATE` | Ngày đáo hạn xa nhất |
| `BUR_ACTIVE_RATIO` | Số khoản Active / tổng số khoản |
| `BUR_DEBT_RATIO` | Dư nợ / số tiền vay (khoản Active) |
| `BUR365_CNT, BUR730_CNT` | Số khoản mở trong 1 / 2 năm gần nhất |
| `BUR365_OVERDUE_CNT, BUR730_OVERDUE_CNT` | Số khoản quá hạn trong nhóm mở 1 / 2 năm gần nhất |
| `BUR365_CREDIT_SUM, BUR730_CREDIT_SUM` | Tổng tiền vay Active mở trong 1 / 2 năm gần nhất |

### Bureau balance (3.4)

| Biến | Mô tả |
|---|---|
| `BB_MONTH_CNT` | Tổng số tháng có lịch sử trạng thái |
| `BB_LATE_CNT` | Số tháng trễ hạn (STATUS 1–5) |
| `BB_LATE30_CNT` | Số tháng trễ trên 30 ngày (STATUS 2–5) |
| `BB_LATE_RATE` | Tỷ lệ tháng trễ hạn |

### Installments (3.5)

| Biến | Mô tả |
|---|---|
| `INS_CNT` | Số kỳ trả góp đã đến hạn |
| `INS_LATE_RATE` | Tỷ lệ kỳ trả trễ |
| `INS_LATE30_CNT` | Số kỳ trễ trên 30 ngày |
| `INS_LATE_MAX` | Số ngày trễ lớn nhất |
| `INS_LATE_MEAN` | Số ngày trễ trung bình / kỳ |
| `INS_UNDERPAY_RATE` | Tỷ lệ kỳ trả thiếu |
| `INS_UNDERPAY_SUM` | Tổng tiền trả thiếu |
| `INS_PAID_RATIO` | Tổng đã trả / tổng phải trả |
| `INS180_CNT` | Số kỳ đến hạn trong 180 ngày gần nhất |
| `INS180_LATE_RATE` | Tỷ lệ kỳ trễ trong 180 ngày gần nhất |
| `INS180_LATE_MAX` | Số ngày trễ lớn nhất trong 180 ngày gần nhất |
| `INS180_UNDERPAY_SUM` | Tiền trả thiếu trong 180 ngày gần nhất |

### Previous application (3.6)

| Biến | Mô tả |
|---|---|
| `PREV_CNT` | Số đơn vay trước đây |
| `PREV_APPROVED_CNT, PREV_APPROVED_RATE` | Số / tỷ lệ đơn được duyệt |
| `PREV_REFUSED_CNT, PREV_REFUSED_RATE` | Số / tỷ lệ đơn bị từ chối |
| `PREV_CANCELED_CNT` | Số đơn khách tự hủy |
| `PREV_ACTIVE_CNT` | Số khoản được duyệt chưa đến hạn cuối |
| `PREV_HIGH_YIELD_CNT` | Số khoản nhóm lãi suất cao |
| `PREV_CREDIT_APP_RATIO_MEAN, _MIN` | Số tiền được duyệt / số tiền xin |
| `PREV_DOWN_PAYMENT_RATIO_MEAN` | Tỷ lệ trả trước trung bình |
| `PREV_AMT_CREDIT_MEAN` | Số tiền vay trung bình |
| `PREV_AMT_ANNUITY_MEAN` | Tiền trả góp trung bình |
| `PREV_CNT_PAYMENT_MEAN` | Số kỳ trả góp trung bình |
| `PREV_LAST_DAYS` | Số ngày từ đơn gần nhất |
| `PREV_FIRST_DAYS` | Số ngày từ đơn đầu tiên |
| `PREV365_CNT` | Số đơn trong 1 năm gần nhất |
| `PREV365_REFUSED_CNT` | Số lần bị từ chối trong 1 năm gần nhất |

### POS_CASH (3.7)

| Biến | Mô tả |
|---|---|
| `POS_MONTH_CNT` | Số tháng có dữ liệu |
| `POS_LOAN_CNT` | Số khoản vay POS / tiền mặt |
| `POS_COMPLETED_CNT` | Số tháng trạng thái Completed |
| `POS_DPD_MAX, POS_DPD_MEAN` | Số ngày quá hạn lớn nhất / trung bình |
| `POS_DPD_RATE` | Tỷ lệ tháng có quá hạn |
| `POS_DPD_DEF_MAX, POS_DPD_DEF_RATE` | Quá hạn có tính phạt: lớn nhất / tỷ lệ tháng |
| `POS_INST_FUTURE_MEAN` | Số kỳ còn phải trả trung bình |
| `POS_LAST_MONTH` | Tháng gần nhất có dữ liệu |
| `POS6M_DPD_MAX, POS6M_DPD_RATE` | Quá hạn trong 6 tháng gần nhất |

### Credit card (3.7)

| Biến | Mô tả |
|---|---|
| `CC_MONTH_CNT` | Số tháng có dữ liệu thẻ |
| `CC_UTIL_MEAN, CC_UTIL_MAX` | Dư nợ / hạn mức: trung bình / lớn nhất |
| `CC_BALANCE_MEAN` | Dư nợ trung bình |
| `CC_LIMIT_MAX` | Hạn mức lớn nhất |
| `CC_ATM_DRAW_SUM` | Tổng tiền rút ATM |
| `CC_ATM_MONTH_RATE` | Tỷ lệ tháng có rút ATM |
| `CC_ATM_CNT_MEAN` | Số lần rút ATM trung bình / tháng |
| `CC_ATM_SHARE` | Tiền rút ATM / tổng chi tiêu thẻ |
| `CC_BELOW_MIN_RATE` | Tỷ lệ tháng trả dưới mức tối thiểu |
| `CC_DPD_MAX, CC_DPD_RATE, CC_DPD_DEF_MAX` | Quá hạn thẻ |
| `CC6M_UTIL_MEAN` | Dư nợ / hạn mức trong 6 tháng gần nhất |
| `CC6M_ATM_DRAW_SUM` | Tiền rút ATM trong 6 tháng gần nhất |
| `CC6M_BELOW_MIN_RATE` | Tỷ lệ tháng trả dưới tối thiểu trong 6 tháng |

### Cờ có dữ liệu (3.8)

| Biến | Mô tả |
|---|---|
| `HAS_BUREAU, HAS_BB, HAS_INST, HAS_PREV, HAS_POS, HAS_CC` | 1 nếu khách có dữ liệu ở bảng tương ứng |
