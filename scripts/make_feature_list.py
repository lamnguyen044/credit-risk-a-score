# Sinh docs/feature_list.md từ mô hình đã lưu (models/) và bảng chọn biến (features/).
# Chạy ở cuối m2_model.ipynb:  %run ../scripts/make_feature_list.py
# Thêm biến mới trong FE -> thêm 1 dòng mô tả vào DESC bên dưới (biến tổng hợp hàng loạt *G_ tự sinh mô tả từ tên).

import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

root = Path(__file__).resolve().parent.parent

meta = json.load(open(root / "models" / "model_meta.json", encoding="utf-8"))
model = joblib.load(root / "models" / "lgbm_a_score.pkl")
prof = pd.read_csv(root / "features" / "selected_features.csv", index_col=0)

feats = meta["features"]
cats = meta["cat_features"]

gain = pd.Series(model.booster_.feature_importance("gain"), index=feats)
gain = gain / gain.sum() * 100

DESC = {
    "EXT_MEAN": "Điểm tín dụng trung bình của khách, lấy từ 3 nguồn bên ngoài",
    "EXT_MIN": "Điểm thấp nhất trong 3 điểm tín dụng bên ngoài (nguồn đánh giá khách xấu nhất)",
    "EXT_MAX": "Điểm cao nhất trong 3 điểm tín dụng bên ngoài (nguồn đánh giá khách tốt nhất)",
    "EXT_PROD": "Nhân 3 điểm tín dụng bên ngoài với nhau: chỉ cao khi cả 3 nguồn đều đánh giá tốt",
    "EXT_SOURCE_1": "Điểm tín dụng do nguồn bên ngoài thứ 1 chấm",
    "EXT_SOURCE_2": "Điểm tín dụng do nguồn bên ngoài thứ 2 chấm",
    "EXT_SOURCE_3": "Điểm tín dụng do nguồn bên ngoài thứ 3 chấm",
    "CREDIT_GOODS": "Số tiền vay gấp mấy lần giá món hàng định mua (1 = vay đúng bằng giá hàng; 1,2 = vay nhiều hơn giá hàng 20%)",
    "CREDIT_INCOME": "Số tiền vay bằng mấy năm thu nhập của khách",
    "ANNUITY_INCOME": "Tiền trả góp mỗi kỳ chiếm bao nhiêu phần thu nhập năm (càng cao, gánh nặng trả nợ càng lớn)",
    "CREDIT_TERM": "Mỗi kỳ trả bao nhiêu phần của số tiền vay (càng cao, thời gian vay càng ngắn)",
    "INCOME_PER_PERSON": "Thu nhập năm chia đều cho mỗi người trong gia đình",
    "EMPLOYED_YEARS": "Khách đã làm công việc hiện tại được bao nhiêu năm",
    "EMPLOYED_TO_AGE": "Thời gian làm công việc hiện tại chiếm bao nhiêu phần tuổi đời",
    "AGE": "Tuổi của khách",
    "AMT_GOODS_PRICE": "Giá món hàng mà khách vay tiền để mua",
    "AMT_CREDIT": "Số tiền khách vay lần này",
    "AMT_ANNUITY": "Số tiền khách phải trả mỗi kỳ cho khoản vay lần này",
    "AMT_INCOME_TOTAL": "Thu nhập một năm của khách",
    "DAYS_ID_PUBLISH": "Khách đổi giấy tờ tùy thân lần gần nhất cách đây bao nhiêu ngày",
    "DAYS_LAST_PHONE_CHANGE": "Khách đổi số điện thoại lần gần nhất cách đây bao nhiêu ngày",
    "DAYS_REGISTRATION": "Khách thay đổi thông tin đăng ký lần gần nhất cách đây bao nhiêu ngày",
    "DAYS_EMPLOYED_ANOM": "Khách không có số ngày đi làm hợp lệ, thường là người nghỉ hưu hoặc không đi làm (1 = đúng, 0 = không)",
    "REGION_POPULATION_RELATIVE": "Nơi khách sống đông dân đến mức nào (càng cao càng đông)",
    "REGION_RATING_CLIENT": "Home Credit xếp hạng khu vực khách sống là 1, 2 hay 3",
    "REGION_RATING_CLIENT_W_CITY": "Home Credit xếp hạng khu vực khách sống là 1, 2 hay 3, có xét thêm thành phố",
    "REG_CITY_NOT_LIVE_CITY": "Khách đang sống ở thành phố khác với địa chỉ thường trú (1 = khác, 0 = giống)",
    "REG_CITY_NOT_WORK_CITY": "Khách làm việc ở thành phố khác với địa chỉ thường trú (1 = khác, 0 = giống)",
    "OWN_CAR_AGE": "Ô tô của khách đã bao nhiêu năm tuổi (trống nếu không có xe)",
    "FLAG_DOCUMENT_3": "Khách có nộp giấy tờ số 3 không (1 = có, 0 = không; bộ dữ liệu không nói đó là giấy tờ gì)",
    "APARTMENTS_AVG": "Căn hộ trong tòa nhà khách ở rộng hay hẹp",
    "BASEMENTAREA_AVG": "Tầng hầm của tòa nhà khách ở rộng hay hẹp",
    "ELEVATORS_AVG": "Tòa nhà khách ở có nhiều hay ít thang máy",
    "ENTRANCES_AVG": "Tòa nhà khách ở có nhiều hay ít lối vào",
    "FLOORSMAX_AVG": "Tòa nhà khách ở cao hay thấp (số tầng)",
    "LIVINGAREA_AVG": "Phần diện tích để ở trong tòa nhà của khách lớn hay nhỏ",
    "NONLIVINGAREA_AVG": "Phần diện tích không dùng để ở trong tòa nhà của khách lớn hay nhỏ",
    "TOTALAREA_MODE": "Tổng diện tích tòa nhà khách ở lớn hay nhỏ",
    "YEARS_BEGINEXPLUATATION_AVG": "Tòa nhà khách ở được đưa vào sử dụng lâu hay mới",
    "PREV_PAY_RATIO_MEAN": "Ở các khoản vay cũ được duyệt, khách phải trả lại tổng cộng gấp mấy lần số tiền vay, tính trung bình (1,2 = vay 10 triệu, trả 12 triệu)",
    "PREV_RATE_LAST": "Lãi suất một năm của khoản vay được duyệt gần đây nhất (ước tính)",
    "PREV_RATE_MIN": "Lãi suất một năm thấp nhất trong các khoản vay cũ được duyệt (ước tính)",
    "PREV_RATE_MAX": "Lãi suất một năm cao nhất trong các khoản vay cũ được duyệt (ước tính)",
    "PREV_RATE_MEAN": "Lãi suất một năm trung bình của các khoản vay cũ được duyệt (ước tính)",
    "PREV_CREDIT_APP_RATIO_MEAN": "Trung bình, số tiền vay ghi trên đơn cũ bằng mấy lần số tiền khách xin (dưới 1 = ít hơn số xin)",
    "PREV_CREDIT_APP_RATIO_MIN": "Ở đơn cũ bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số tiền khách xin",
    "PREV_REFUSED_RATE": "Trong các đơn vay cũ, bao nhiêu phần bị từ chối (0,25 = cứ 4 đơn thì 1 đơn bị từ chối)",
    "PREV_REFUSED_CNT": "Khách từng bị từ chối bao nhiêu đơn vay",
    "PREV_APPROVED_RATE": "Trong các đơn vay cũ, bao nhiêu phần được duyệt (0,75 = cứ 4 đơn thì 3 đơn được duyệt)",
    "PREV_FIRST_DAYS": "Đơn vay đầu tiên của khách tại Home Credit cách đây bao nhiêu ngày (khách quen lâu hay mới)",
    "PREV_LAST_DAYS": "Đơn vay cũ gần đây nhất cách đây bao nhiêu ngày",
    "PREV365_REFUSED_CNT": "Trong 1 năm gần nhất, khách bị từ chối bao nhiêu đơn vay",
    "ANNUITY_TO_PREV_MEAN": "Tiền trả góp lần này gấp mấy lần mức trung bình của các đơn cũ",
    "CREDIT_TO_PREV_MEAN": "Số tiền vay lần này gấp mấy lần mức trung bình của các đơn cũ",
    "ANNUITY_TO_MAX_INST": "Tiền trả góp lần này gấp mấy lần kỳ trả lớn nhất khách từng phải trả (trên 1 = nặng hơn mọi kỳ trước đây)",
    "INS_INST_MAX": "Kỳ trả góp lớn nhất khách từng phải trả là bao nhiêu tiền",
    "INS_LATE_RATE": "Trong các kỳ trả góp cũ, bao nhiêu phần bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ)",
    "INS_LATE_MEAN": "Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0), xét mọi kỳ từ trước đến nay",
    "INS_LATE_MAX": "Lần trả trễ nặng nhất từ trước đến nay là bao nhiêu ngày",
    "INS_UNDERPAY_SUM": "Cộng mọi kỳ cũ, khách đã trả thiếu tổng cộng bao nhiêu tiền",
    "INS_UNDERPAY_RATE": "Trong các kỳ trả góp cũ, bao nhiêu phần bị trả thiếu tiền",
    "INS180_LATE_MAX": "Trong 180 ngày gần nhất, lần trả trễ nặng nhất là bao nhiêu ngày",
    "INS180_LATE_RATE": "Trong 180 ngày gần nhất, bao nhiêu phần số kỳ bị trả trễ",
    "INS180_CNT": "Trong 180 ngày gần nhất, khách có bao nhiêu kỳ phải trả",
    "INS1000_DAYS_DIFF_MEAN": "Trong 1.000 ngày gần nhất, khách thường trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ). Tính trung bình từng khoản vay trước, rồi trung bình các khoản",
    "INS1000_DAYS_DIFF_MAX": "Trong 1.000 ngày gần nhất, ở khoản vay khách trả chậm nhất, trung bình mỗi kỳ trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ)",
    "INS1000_PAY_DIFF_MEAN": "Trong 1.000 ngày gần nhất, trung bình mỗi kỳ khách trả dư hay thiếu bao nhiêu tiền (âm = trả thiếu)",
    "INS1000_PAY_DIFF_MIN": "Trong 1.000 ngày gần nhất, ở khoản vay khách trả thiếu nhiều nhất, trung bình mỗi kỳ dư hay thiếu bao nhiêu tiền (âm = trả thiếu)",
    "BUR_DEBT_RATIO": "Ở các khoản vay đang còn hiệu lực tại nơi khác, khách còn nợ bao nhiêu phần so với tổng số tiền đã vay (0,8 = còn nợ 80%)",
    "BUR_LAST_DAYS": "Khoản vay mới nhất ở nơi khác được mở cách đây bao nhiêu ngày",
    "BUR_FIRST_DAYS": "Khoản vay đầu tiên ở nơi khác được mở cách đây bao nhiêu ngày",
    "BUR_MAX_ENDDATE": "Khoản vay kết thúc muộn nhất ở nơi khác còn bao nhiêu ngày nữa mới hết hạn (âm = đã hết hạn)",
    "BUR_ACTIVE_RATIO": "Trong các khoản vay ở nơi khác, bao nhiêu phần đang còn hiệu lực (0,5 = một nửa chưa đóng)",
    "BUR_ACTIVE_CNT": "Khách đang có bao nhiêu khoản vay còn hiệu lực ở nơi khác",
    "BUR365_CREDIT_SUM": "Các khoản vay còn hiệu lực mở ở nơi khác trong 1 năm gần nhất có tổng số tiền bao nhiêu",
    "BUR365_CNT": "Trong 1 năm gần nhất, khách mở bao nhiêu khoản vay ở nơi khác",
    "BUR730_CNT": "Trong 2 năm gần nhất, khách mở bao nhiêu khoản vay ở nơi khác",
    "CC6M_UTIL_MEAN": "Trong 6 tháng gần nhất, khách thường dùng bao nhiêu phần hạn mức thẻ (0,9 = dùng 90%, gần cạn thẻ)",
    "CC_UTIL_MEAN": "Từ trước đến nay, khách thường dùng bao nhiêu phần hạn mức thẻ (0,9 = dùng 90%, gần cạn thẻ)",
    "CC_UTIL_MAX": "Tháng dùng thẻ nhiều nhất, khách dùng bao nhiêu phần hạn mức",
    "CC_ATM_CNT_MEAN": "Trung bình mỗi tháng khách dùng thẻ tín dụng rút tiền mặt ở ATM mấy lần",
    "CC_ATM_MONTH_RATE": "Trong các tháng có thẻ, bao nhiêu phần số tháng khách có rút tiền mặt ở ATM (0,5 = cứ 2 tháng thì 1 tháng có rút)",
    "CC_ATM_SHARE": "Trong tổng số tiền khách tiêu từ thẻ, bao nhiêu phần là rút tiền mặt ở ATM (1 = chỉ dùng thẻ để rút tiền mặt)",
    "CC_BALANCE_MEAN": "Trung bình mỗi tháng khách nợ thẻ bao nhiêu tiền",
    "POS_MONTH_CNT": "Khách có bao nhiêu tháng dữ liệu trả góp (cộng qua mọi khoản vay)",
    "POS_LOAN_CNT": "Khách từng có bao nhiêu khoản vay trả góp tại Home Credit",
    "POS_DPD_DEF_MAX": "Lần quá hạn nặng nhất là bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể)",
    "POS_DPD_DEF_RATE": "Trong các tháng có khoản trả góp, bao nhiêu phần số tháng bị quá hạn (bỏ qua các món nợ nhỏ không đáng kể)",
    "ORGANIZATION_TYPE": "Khách làm việc ở loại cơ quan, công ty nào (trường học, ngân hàng, xây dựng...)",
    "OCCUPATION_TYPE": "Khách làm nghề gì (tài xế, kế toán, lao động phổ thông...)",
    "CODE_GENDER": "Khách là nam hay nữ",
    "NAME_EDUCATION_TYPE": "Khách học đến bậc nào",
    "NAME_FAMILY_STATUS": "Khách độc thân, đã kết hôn, ly hôn...",
    "WEEKDAY_APPR_PROCESS_START": "Khách nộp hồ sơ vào thứ mấy trong tuần",
    "NAME_INCOME_TYPE": "Thu nhập của khách đến từ đâu (đi làm, lương hưu, kinh doanh...)",
    "FLAG_OWN_CAR": "Khách có ô tô không",
    "FLAG_OWN_REALTY": "Khách có sở hữu nhà hoặc căn hộ không",
    "WALLSMATERIAL_MODE": "Tường tòa nhà khách ở làm bằng gì (gạch, gỗ, tấm bê tông...)",
    "NAME_HOUSING_TYPE": "Khách ở nhà riêng, nhà thuê, ở cùng bố mẹ...",
    "NAME_TYPE_SUITE": "Ai đi cùng khách khi nộp hồ sơ (đi một mình, vợ chồng, con cái...)",
    "NAME_CONTRACT_TYPE": "Khách xin vay tiền mặt hay vay theo hạn mức (rút và trả nhiều lần)",
    "FONDKAPREMONT_MODE": "Tòa nhà khách ở dùng loại quỹ sửa chữa nào",
    "EMERGENCYSTATE_MODE": "Tòa nhà khách ở có bị xếp vào tình trạng nguy hiểm, khẩn cấp không",
    "HOUSETYPE_MODE": "Khách ở kiểu nhà nào (chung cư, nhà liền kề...)",
}


# Biến tổng hợp hàng loạt (m1 mục 3.7c, 3.7d) có tên dạng <BẢNG>_<CỬA SỔ>_<NHÓM>_<CỘT>_<PHÉP>,
# ví dụ BURG_24M_CARD_AMT_CREDIT_SUM_DEBT_MEAN -> mô tả được sinh tự động:
# câu mô tả lấy ở GRID_TEXT (theo cột và phép tính), phần "Xét" lấy ở GRID_SCOPE và GRID_WIN.
GRID_WIN = {"3M": "3 tháng gần nhất", "6M": "6 tháng gần nhất", "12M": "12 tháng gần nhất",
            "24M": "24 tháng gần nhất"}
GRID_WHEN = {"BURG": "mở trong", "PREVG": "có kết quả trong", "INSG": "đến hạn trong",
             "POSG": "trong", "CCG": "trong"}
GRID_SCOPE = {
    "BURG_ALL": "mọi khoản vay ở nơi khác",
    "BURG_ACTIVE": "khoản vay còn hiệu lực ở nơi khác",
    "BURG_CLOSED": "khoản vay đã đóng ở nơi khác",
    "BURG_CONS": "khoản vay tiêu dùng ở nơi khác",
    "BURG_CARD": "thẻ tín dụng ở nơi khác",
    "BURG_CAR": "khoản vay mua ô tô ở nơi khác",
    "BURG_MORT": "khoản vay mua nhà ở nơi khác",
    "BURG_MICRO": "khoản vay nhỏ ở nơi khác",
    "PREVG_ALL": "mọi đơn vay cũ",
    "PREVG_APPR": "đơn vay cũ được duyệt",
    "PREVG_REF": "đơn vay cũ bị từ chối",
    "PREVG_CASH": "đơn vay tiền mặt cũ",
    "PREVG_CONS": "đơn vay mua hàng trả góp cũ",
    "PREVG_REV": "đơn vay theo hạn mức cũ",
    "INSG_ALL": "các kỳ trả góp",
    "POSG_ALL": "các tháng có khoản trả góp",
    "POSG_ACT": "các tháng mà khoản trả góp còn hiệu lực",
    "CCG_ALL": "các tháng có thẻ tín dụng",
}
GRID_CNT = {
    "BURG": "Khách có bao nhiêu khoản vay loại này",
    "PREVG": "Khách có bao nhiêu đơn vay loại này",
    "INSG": "Khách có bao nhiêu kỳ phải trả",
    "POSG": "Khách có bao nhiêu tháng như vậy (cộng qua mọi khoản vay)",
    "CCG": "Khách có bao nhiêu tháng dùng thẻ",
}
GRID_TEXT = {
    "AMT_CREDIT_SUM": {
        "SUM": "Cộng tất cả các khoản, khách đã vay bao nhiêu tiền",
        "MIN": "Khoản vay nhỏ nhất là bao nhiêu tiền",
        "MAX": "Khoản vay lớn nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi khoản khách vay bao nhiêu tiền"},
    "AMT_CREDIT_SUM_DEBT": {
        "SUM": "Cộng tất cả các khoản, khách còn nợ bao nhiêu tiền",
        "MIN": "Khoản còn nợ ít nhất thì còn nợ bao nhiêu tiền",
        "MAX": "Khoản còn nợ nhiều nhất thì còn nợ bao nhiêu tiền",
        "MEAN": "Trung bình mỗi khoản khách còn nợ bao nhiêu tiền"},
    "AMT_CREDIT_SUM_OVERDUE": {
        "SUM": "Cộng tất cả các khoản, khách đang quá hạn chưa trả bao nhiêu tiền",
        "MIN": "Ở khoản đang quá hạn ít tiền nhất, số tiền quá hạn là bao nhiêu (trên 0 = khoản nào cũng đang quá hạn)",
        "MAX": "Ở khoản đang quá hạn nhiều tiền nhất, số tiền quá hạn là bao nhiêu (0 = không quá hạn khoản nào)",
        "MEAN": "Trung bình mỗi khoản đang quá hạn chưa trả bao nhiêu tiền"},
    "AMT_CREDIT_MAX_OVERDUE": {
        "SUM": "Lấy số tiền quá hạn cao nhất từng có của mỗi khoản rồi cộng lại",
        "MIN": "Lấy số tiền quá hạn cao nhất từng có của mỗi khoản, rồi chọn khoản có số này nhỏ nhất (trên 0 = khoản nào cũng từng quá hạn)",
        "MAX": "Số tiền quá hạn cao nhất khách từng để xảy ra ở một khoản vay",
        "MEAN": "Lấy số tiền quá hạn cao nhất từng có của mỗi khoản rồi tính trung bình"},
    "CREDIT_DAY_OVERDUE": {
        "SUM": "Cộng số ngày đang quá hạn của tất cả các khoản",
        "MIN": "Khoản đang quá hạn ít ngày nhất là bao nhiêu ngày (trên 0 = khoản nào cũng đang quá hạn)",
        "MAX": "Khoản đang quá hạn lâu nhất là bao nhiêu ngày (0 = không quá hạn khoản nào)",
        "MEAN": "Trung bình mỗi khoản đang quá hạn bao nhiêu ngày"},
    "CNT_CREDIT_PROLONG": {
        "SUM": "Khách đã xin gia hạn nợ tổng cộng bao nhiêu lần",
        "MIN": "Khoản được gia hạn ít nhất là bao nhiêu lần",
        "MAX": "Khoản được gia hạn nhiều nhất là bao nhiêu lần",
        "MEAN": "Trung bình mỗi khoản được gia hạn nợ bao nhiêu lần"},
    "DAYS_CREDIT": {
        "SUM": "Cộng số ngày từ lúc mở mỗi khoản đến nay (càng nhiều khoản và khoản càng cũ thì tổng càng lớn)",
        "MIN": "Khoản vay cũ nhất được mở cách đây bao nhiêu ngày",
        "MAX": "Khoản vay mới nhất được mở cách đây bao nhiêu ngày",
        "MEAN": "Trung bình các khoản vay được mở cách đây bao nhiêu ngày"},
    "DAYS_CREDIT_ENDDATE": {
        "SUM": "Cộng số ngày còn lại đến lúc hết hạn của tất cả các khoản (khoản đã hết hạn tính số âm)",
        "MIN": "Khoản hết hạn sớm nhất còn bao nhiêu ngày (âm = đã hết hạn từ trước)",
        "MAX": "Khoản hết hạn muộn nhất còn bao nhiêu ngày, tức là khách còn vướng nợ đến bao giờ (âm = đã hết hạn từ trước)",
        "MEAN": "Trung bình mỗi khoản còn bao nhiêu ngày nữa thì hết hạn (âm = đã hết hạn từ trước)"},
    "AMT_APPLICATION": {
        "SUM": "Cộng tất cả các đơn, khách đã xin vay bao nhiêu tiền",
        "MIN": "Đơn xin vay ít nhất là bao nhiêu tiền",
        "MAX": "Đơn xin vay nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi đơn khách xin vay bao nhiêu tiền"},
    "AMT_CREDIT": {
        "SUM": "Cộng số tiền vay cuối cùng ghi trên tất cả các đơn",
        "MIN": "Số tiền vay cuối cùng ghi trên đơn nhỏ nhất",
        "MAX": "Số tiền vay cuối cùng ghi trên đơn lớn nhất",
        "MEAN": "Trung bình số tiền vay cuối cùng ghi trên mỗi đơn"},
    "AMT_ANNUITY": {
        "SUM": "Cộng tiền trả góp mỗi kỳ của tất cả các đơn",
        "MIN": "Đơn có tiền trả góp thấp nhất thì mỗi kỳ trả bao nhiêu",
        "MAX": "Đơn có tiền trả góp cao nhất thì mỗi kỳ trả bao nhiêu",
        "MEAN": "Trung bình mỗi đơn có tiền trả góp một kỳ là bao nhiêu"},
    "AMT_DOWN_PAYMENT": {
        "SUM": "Cộng tất cả các đơn, khách đã trả trước bao nhiêu tiền",
        "MIN": "Đơn trả trước ít nhất là bao nhiêu tiền",
        "MAX": "Đơn trả trước nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi đơn khách trả trước bao nhiêu tiền"},
    "CNT_PAYMENT": {
        "SUM": "Cộng số kỳ phải trả của tất cả các đơn",
        "MIN": "Đơn vay ngắn nhất kéo dài bao nhiêu kỳ trả góp",
        "MAX": "Đơn vay dài nhất kéo dài bao nhiêu kỳ trả góp",
        "MEAN": "Trung bình mỗi đơn kéo dài bao nhiêu kỳ trả góp"},
    "CREDIT_APP_RATIO": {
        "SUM": "Lấy số tiền vay ghi trên đơn chia cho số tiền khách xin, rồi cộng các đơn lại (càng nhiều đơn thì tổng càng lớn)",
        "MIN": "Ở đơn bị cắt giảm nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (0,8 = chỉ bằng 80% số xin)",
        "MAX": "Ở đơn được tăng nhiều nhất, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1,1 = nhiều hơn số xin 10%)",
        "MEAN": "Trung bình, số tiền vay ghi trên đơn bằng mấy lần số khách xin (1 = đúng bằng số xin, dưới 1 = ít hơn)"},
    "DAYS_DECISION": {
        "SUM": "Cộng số ngày từ lúc có kết quả mỗi đơn đến nay (càng nhiều đơn và đơn càng cũ thì tổng càng lớn)",
        "MIN": "Đơn cũ nhất có kết quả cách đây bao nhiêu ngày",
        "MAX": "Đơn gần đây nhất có kết quả cách đây bao nhiêu ngày",
        "MEAN": "Trung bình các đơn có kết quả cách đây bao nhiêu ngày"},
    "LATE_DAYS": {
        "SUM": "Cộng tất cả các kỳ, khách đã trả trễ bao nhiêu ngày",
        "MIN": "Kỳ trả tốt nhất vẫn trễ bao nhiêu ngày (0 = có kỳ không trễ)",
        "MAX": "Lần trả trễ nặng nhất là bao nhiêu ngày (0 = chưa từng trễ)",
        "MEAN": "Trung bình mỗi kỳ khách trả trễ bao nhiêu ngày (kỳ trả đúng hạn hoặc sớm tính là 0)"},
    "DAYS_DIFF": {
        "SUM": "Cộng số ngày trả sớm hoặc trễ của tất cả các kỳ (càng âm = càng hay trả sớm)",
        "MIN": "Lần trả sớm nhất là trước hạn bao nhiêu ngày (âm = trả sớm)",
        "MAX": "Lần trả chậm nhất so với hạn là bao nhiêu ngày (dương = trả trễ; âm = ngay cả lần chậm nhất vẫn trả trước hạn)",
        "MEAN": "Trung bình khách trả sớm hay trễ bao nhiêu ngày (âm = trả sớm, dương = trả trễ)"},
    "IS_LATE": {
        "SUM": "Khách trả trễ bao nhiêu kỳ",
        "MIN": "Kỳ nào khách cũng trả trễ (1 = đúng, 0 = không)",
        "MAX": "Khách có trả trễ lần nào không (1 = có, 0 = không)",
        "MEAN": "Bao nhiêu phần số kỳ bị trả trễ (0,1 = cứ 10 kỳ thì trễ 1 kỳ)"},
    "UNDERPAY": {
        "SUM": "Cộng tất cả các kỳ, khách đã trả thiếu bao nhiêu tiền",
        "MIN": "Kỳ trả thiếu ít nhất là thiếu bao nhiêu tiền",
        "MAX": "Kỳ trả thiếu nhiều nhất là thiếu bao nhiêu tiền",
        "MEAN": "Trung bình mỗi kỳ khách trả thiếu bao nhiêu tiền"},
    "PAY_RATIO": {
        "SUM": "Lấy số tiền đã trả chia cho số tiền phải trả ở mỗi kỳ, rồi cộng các kỳ lại",
        "MIN": "Ở kỳ trả thiếu nhiều nhất, khách trả được bao nhiêu phần số phải trả (1 = trả đủ)",
        "MAX": "Ở kỳ trả dư nhiều nhất, khách trả gấp mấy lần số phải trả (1 = trả đủ)",
        "MEAN": "Trung bình mỗi kỳ khách trả được bao nhiêu phần số phải trả (1 = trả đủ)"},
    "AMT_INSTALMENT": {
        "SUM": "Cộng tất cả các kỳ, khách phải trả bao nhiêu tiền",
        "MIN": "Kỳ phải trả ít nhất là bao nhiêu tiền",
        "MAX": "Kỳ phải trả nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi kỳ khách phải trả bao nhiêu tiền"},
    "AMT_PAYMENT": {
        "SUM": "Cộng tất cả các kỳ, khách đã thực trả bao nhiêu tiền",
        "MIN": "Kỳ khách trả ít tiền nhất là bao nhiêu tiền",
        "MAX": "Kỳ khách trả nhiều tiền nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi kỳ khách thực trả bao nhiêu tiền"},
    "SK_DPD": {
        "SUM": "Cộng số ngày quá hạn ghi nhận ở mỗi tháng",
        "MIN": "Tháng ít quá hạn nhất là bao nhiêu ngày",
        "MAX": "Tháng quá hạn nặng nhất là bao nhiêu ngày",
        "MEAN": "Trung bình mỗi tháng khách đang quá hạn bao nhiêu ngày"},
    "SK_DPD_DEF": {
        "SUM": "Cộng số ngày quá hạn ghi nhận ở mỗi tháng (bỏ qua các món nợ nhỏ không đáng kể)",
        "MIN": "Tháng ít quá hạn nhất là bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể)",
        "MAX": "Tháng quá hạn nặng nhất là bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể)",
        "MEAN": "Trung bình mỗi tháng khách đang quá hạn bao nhiêu ngày (bỏ qua các món nợ nhỏ không đáng kể)"},
    "IS_DPD": {
        "SUM": "Khách bị quá hạn bao nhiêu tháng",
        "MIN": "Tháng nào khách cũng bị quá hạn (1 = đúng, 0 = không)",
        "MAX": "Khách có tháng nào bị quá hạn không (1 = có, 0 = không)",
        "MEAN": "Bao nhiêu phần số tháng khách bị quá hạn"},
    "CNT_INSTALMENT": {
        "SUM": "Cộng tổng số kỳ của khoản vay ghi nhận ở mỗi tháng",
        "MIN": "Khoản vay ngắn nhất có bao nhiêu kỳ trả góp",
        "MAX": "Khoản vay dài nhất có bao nhiêu kỳ trả góp",
        "MEAN": "Trung bình khoản vay có bao nhiêu kỳ trả góp"},
    "CNT_INSTALMENT_FUTURE": {
        "SUM": "Cộng số kỳ còn phải trả ghi nhận ở mỗi tháng",
        "MIN": "Lúc còn ít nhất, khách còn phải trả bao nhiêu kỳ",
        "MAX": "Lúc còn nhiều nhất, khách còn phải trả bao nhiêu kỳ",
        "MEAN": "Trung bình mỗi tháng khách còn phải trả bao nhiêu kỳ"},
    "REMAIN_RATIO": {
        "SUM": "Lấy số kỳ còn phải trả chia cho tổng số kỳ ở mỗi tháng, rồi cộng các tháng lại",
        "MIN": "Lúc còn ít nhất, khách còn phải trả bao nhiêu phần số kỳ (0 = đã trả hết)",
        "MAX": "Lúc còn nhiều nhất, khách còn phải trả bao nhiêu phần số kỳ (1 = chưa trả kỳ nào)",
        "MEAN": "Trung bình khách còn phải trả bao nhiêu phần số kỳ (1 = chưa trả kỳ nào, 0 = đã trả hết)"},
    "AMT_BALANCE": {
        "SUM": "Cộng số tiền nợ thẻ của mỗi tháng",
        "MIN": "Tháng nợ thẻ ít nhất là bao nhiêu tiền",
        "MAX": "Tháng nợ thẻ nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi tháng khách nợ thẻ bao nhiêu tiền"},
    "UTIL": {
        "SUM": "Lấy phần hạn mức thẻ đã dùng ở mỗi tháng rồi cộng lại (càng nhiều tháng và dùng càng nhiều thì càng lớn)",
        "MIN": "Tháng dùng thẻ ít nhất, khách dùng bao nhiêu phần hạn mức (cao = tháng nào cũng nợ thẻ nhiều)",
        "MAX": "Tháng dùng thẻ nhiều nhất, khách dùng bao nhiêu phần hạn mức (1 = dùng hết hạn mức)",
        "MEAN": "Trung bình mỗi tháng khách dùng bao nhiêu phần hạn mức thẻ (0,9 = dùng 90%, gần cạn thẻ)"},
    "AMT_DRAWINGS_CURRENT": {
        "SUM": "Khách đã tiêu từ thẻ tổng cộng bao nhiêu tiền (gồm cả rút tiền mặt)",
        "MIN": "Tháng tiêu thẻ ít nhất là bao nhiêu tiền (gồm cả rút tiền mặt)",
        "MAX": "Tháng tiêu thẻ nhiều nhất là bao nhiêu tiền (gồm cả rút tiền mặt)",
        "MEAN": "Trung bình mỗi tháng khách tiêu từ thẻ bao nhiêu tiền (gồm cả rút tiền mặt)"},
    "AMT_DRAWINGS_ATM_CURRENT": {
        "SUM": "Khách đã dùng thẻ rút tiền mặt ở ATM tổng cộng bao nhiêu tiền",
        "MIN": "Tháng rút tiền mặt ở ATM ít nhất là bao nhiêu tiền",
        "MAX": "Tháng rút tiền mặt ở ATM nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi tháng khách dùng thẻ rút bao nhiêu tiền mặt ở ATM"},
    "AMT_PAYMENT_TOTAL_CURRENT": {
        "SUM": "Khách đã trả nợ thẻ tổng cộng bao nhiêu tiền",
        "MIN": "Tháng trả nợ thẻ ít nhất là bao nhiêu tiền",
        "MAX": "Tháng trả nợ thẻ nhiều nhất là bao nhiêu tiền",
        "MEAN": "Trung bình mỗi tháng khách trả nợ thẻ bao nhiêu tiền"},
    "PAY_TO_MIN": {
        "SUM": "Lấy số tiền trả thẻ chia cho mức tối thiểu phải trả ở mỗi tháng, rồi cộng các tháng lại",
        "MIN": "Ở tháng trả kém nhất, khách trả gấp mấy lần mức tối thiểu phải trả (dưới 1 = trả không đủ mức tối thiểu)",
        "MAX": "Ở tháng trả tốt nhất, khách trả gấp mấy lần mức tối thiểu phải trả (1 = vừa đủ mức tối thiểu)",
        "MEAN": "Trung bình khách trả thẻ gấp mấy lần mức tối thiểu phải trả (1 = vừa đủ mức tối thiểu)"},
    "CNT_DRAWINGS_CURRENT": {
        "SUM": "Khách đã dùng thẻ tổng cộng bao nhiêu lần",
        "MIN": "Tháng dùng thẻ ít lần nhất là bao nhiêu lần",
        "MAX": "Tháng dùng thẻ nhiều lần nhất là bao nhiêu lần",
        "MEAN": "Trung bình mỗi tháng khách dùng thẻ bao nhiêu lần"},
}

GROUP_INTRO = {
    "1": "Điểm do các tổ chức bên ngoài chấm cho khách, nằm trong khoảng 0 đến 1. Điểm càng cao thì khách càng ít rủi ro.",
    "2": "Thông tin khách khai khi nộp đơn lần này: khoản vay, công việc, nơi ở. "
         "Các biến về tòa nhà đã được quy về thang 0 đến 1, nên chỉ dùng để so sánh cao hay thấp, không phải số mét vuông hay số tầng thật.",
    "3": "Khách đã từng nộp đơn vay ở Home Credit như thế nào: xin bao nhiêu, được duyệt hay bị từ chối, từ bao giờ.",
    "4": "Khách trả các kỳ góp cũ ở Home Credit ra sao: đúng hạn hay trễ, đủ hay thiếu tiền.",
    "5": "Khách vay ở ngân hàng, tổ chức khác ra sao, theo dữ liệu của trung tâm tín dụng. Trong bảng gọi tắt là \"nơi khác\".",
    "6": "Khách dùng thẻ tín dụng của Home Credit ra sao: tiêu bao nhiêu, nợ bao nhiêu, trả bao nhiêu mỗi tháng.",
    "7": "Tình trạng từng tháng của các khoản vay trả góp và vay tiền mặt cũ ở Home Credit.",
    "8": "Thông tin dạng lựa chọn (không phải con số), ví dụ nghề nghiệp hay giới tính.",
}


def grid_desc(c):
    if c.split("_")[0] not in GRID_WHEN:
        return None
    table, win, seg, tail = c.split("_", 3)
    if win == "ALL":
        period = "từ trước đến nay"
    else:
        period = f"{GRID_WHEN[table]} {GRID_WIN[win]}"
    if tail == "CNT":
        text = GRID_CNT[table]
    else:
        col, agg = tail.rsplit("_", 1)
        if col not in GRID_TEXT or f"{table}_{seg}" not in GRID_SCOPE:
            return None
        text = GRID_TEXT[col][agg]
    return f"{text}. *Xét: {GRID_SCOPE[f'{table}_{seg}']}, {period}*"


def group_of(c):
    if c in cats:
        return "8. Biến phân loại"
    if c.startswith("EXT_"):
        return "1. Điểm tín dụng bên ngoài"
    if c.startswith("PREV") or c in ("ANNUITY_TO_PREV_MEAN", "CREDIT_TO_PREV_MEAN"):
        return "3. Đơn vay cũ tại Home Credit (previous_application)"
    if c.startswith("INS") or c == "ANNUITY_TO_MAX_INST":
        return "4. Lịch sử trả góp (installments_payments)"
    if c.startswith("BUR"):
        return "5. Khoản vay tại tổ chức khác (bureau)"
    if c.startswith("CC"):
        return "6. Thẻ tín dụng (credit_card_balance)"
    if c.startswith("POS"):
        return "7. Vay mua hàng trả góp (POS_CASH_balance)"
    return "2. Hồ sơ vay hiện tại (application)"


def fmt(x, nd):
    if pd.isna(x):
        return "–"
    return f"{x:.{nd}f}"


tbl = pd.DataFrame({"gain": gain})
tbl["group"] = [group_of(c) for c in tbl.index]
tbl["desc"] = [DESC.get(c) or grid_desc(c) or "⚠️ chưa có mô tả" for c in tbl.index]
tbl["IV"] = prof["IV"].reindex(tbl.index)
tbl["PSI"] = prof["PSI_APP_TEST"].reindex(tbl.index)
tbl["missing"] = prof["missing"].reindex(tbl.index)

lines = []
lines.append("# Danh sách biến của mô hình A-score")
lines.append("")
lines.append("> File tự sinh bởi `scripts/make_feature_list.py` (chạy ở cuối `m2_model.ipynb`). Không sửa tay.")
lines.append("")
lines.append(f"- Ngày cập nhật: {date.today()}")
lines.append(f"- Mô hình: {meta['model']}, train ngày {meta['train_date']}, {meta['best_iteration']} cây")
lines.append(f"- Số biến: **{len(feats)}** ({len(meta['num_features'])} biến số, {len(cats)} biến phân loại)")
g = meta["gini"]
lines.append(f"- Gini: train {g['train']} / valid {g['valid']} / OOT {g['oot']}")
lines.append("")
lines.append("## Cách đọc")
lines.append("")
lines.append("**Các cột trong bảng**")
lines.append("")
lines.append("- **Gain %**: biến đóng góp bao nhiêu phần vào mô hình, cộng tất cả các biến là 100%. Càng cao càng quan trọng.")
lines.append("- **IV**: một mình biến đó phân biệt khách trả tốt và khách vỡ nợ tốt đến đâu. Càng cao càng tốt.")
lines.append("- **PSI**: dữ liệu của biến có thay đổi nhiều giữa lúc train và tập application_test không. Dưới 0.1 là ổn định.")
lines.append("- **Miss**: bao nhiêu phần trăm khách không có thông tin này (tính trên tập train).")
lines.append("")
lines.append("**Các quy ước trong phần ý nghĩa**")
lines.append("")
lines.append("- *\"Cách đây\"* và *\"gần nhất\"* đều tính lùi từ ngày khách nộp đơn vay lần này.")
lines.append("- Biến có chữ `DAYS` nói về thời điểm trong quá khứ được lưu bằng **số âm**: -30 nghĩa là cách đây 30 ngày. "
             "Vì vậy với các biến này, `MAX` là lần gần đây nhất, `MIN` là lần lâu nhất.")
lines.append("- *\"Xét: ...\"* cho biết biến được tính trên những khoản vay (hoặc kỳ trả, hoặc tháng) nào và trong khoảng thời gian nào.")
lines.append("")
lines.append("**Cách đọc tên biến dài**, ví dụ `BURG_12M_CARD_AMT_CREDIT_SUM_DEBT_SUM`")
lines.append("")
lines.append("| Phần của tên | Nghĩa |")
lines.append("|---|---|")
lines.append("| `BURG` | Dữ liệu lấy từ đâu: `BURG` vay ở nơi khác, `PREVG` đơn vay cũ, `INSG` các kỳ trả góp, `POSG` tình trạng trả góp từng tháng, `CCG` thẻ tín dụng |")
lines.append("| `12M` | Khoảng thời gian: `3M`, `6M`, `12M`, `24M` là số tháng gần nhất, `ALL` là từ trước đến nay |")
lines.append("| `CARD` | Loại được xét: ở đây là thẻ tín dụng. `ALL` là tất cả, `ACTIVE` / `ACT` còn hiệu lực, `CLOSED` đã đóng, `APPR` được duyệt, `REF` bị từ chối, `CONS` vay tiêu dùng / mua hàng trả góp, `CASH` vay tiền mặt, `REV` vay theo hạn mức |")
lines.append("| `AMT_CREDIT_SUM_DEBT` | Thông tin được đo: ở đây là số tiền còn nợ |")
lines.append("| `SUM` | Cách tính: `SUM` cộng lại, `MEAN` trung bình, `MAX` lớn nhất, `MIN` nhỏ nhất, `CNT` đếm số lượng |")
lines.append("")
lines.append("Ghép lại: *tổng số tiền khách còn nợ ở các thẻ tín dụng mở tại nơi khác trong 12 tháng gần nhất*.")
lines.append("")

lines.append("## Tổng quan theo nhóm")
lines.append("")
lines.append("| Nhóm | Số biến | Gain % |")
lines.append("|---|---|---|")
summary = tbl.groupby("group")["gain"].agg(["count", "sum"]).sort_index()
for grp, row in summary.iterrows():
    lines.append(f"| {grp} | {int(row['count'])} | {row['sum']:.1f} |")
lines.append("")

for grp in sorted(tbl["group"].unique()):
    sub = tbl[tbl["group"] == grp].sort_values("gain", ascending=False)
    lines.append(f"## {grp}")
    lines.append("")
    lines.append(GROUP_INTRO[grp[0]])
    lines.append("")
    lines.append("| # | Biến | Ý nghĩa | Gain % | IV | PSI | Miss |")
    lines.append("|---|---|---|---|---|---|---|")
    i = 1
    for c, r in sub.iterrows():
        miss = "–" if pd.isna(r["missing"]) else f"{r['missing']:.0%}"
        lines.append(f"| {i} | `{c}` | {r['desc']} | {r['gain']:.2f} | {fmt(r['IV'], 3)} | {fmt(r['PSI'], 3)} | {miss} |")
        i += 1
    lines.append("")

no_desc = [c for c in feats if c not in DESC and grid_desc(c) is None]
if no_desc:
    lines.append("## ⚠️ Biến chưa có mô tả")
    lines.append("")
    lines.append("Thêm mô tả cho các biến này vào `DESC` trong `scripts/make_feature_list.py`:")
    lines.append("")
    for c in no_desc:
        lines.append(f"- `{c}`")
    lines.append("")

out = root / "docs" / "feature_list.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print("Đã ghi", out, "-", len(feats), "biến")
if no_desc:
    print("Biến chưa có mô tả:", no_desc)
