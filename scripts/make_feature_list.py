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
    # Điểm tín dụng bên ngoài
    "EXT_MEAN": "Trung bình 3 điểm EXT_SOURCE",
    "EXT_MIN": "Điểm EXT thấp nhất",
    "EXT_MAX": "Điểm EXT cao nhất",
    "EXT_PROD": "Tích 3 điểm EXT_SOURCE",
    "EXT_SOURCE_1": "Điểm nguồn ngoài 1",
    "EXT_SOURCE_2": "Điểm nguồn ngoài 2",
    "EXT_SOURCE_3": "Điểm nguồn ngoài 3",
    # Hồ sơ vay hiện tại
    "CREDIT_GOODS": "Số tiền vay / giá hàng hóa",
    "CREDIT_INCOME": "Số tiền vay / thu nhập năm",
    "ANNUITY_INCOME": "Tiền trả góp / thu nhập năm",
    "CREDIT_TERM": "Tiền trả góp / số tiền vay (nghịch đảo kỳ hạn)",
    "INCOME_PER_PERSON": "Thu nhập / số thành viên gia đình",
    "EMPLOYED_YEARS": "Số năm làm việc",
    "EMPLOYED_TO_AGE": "Số năm làm việc / tuổi",
    "AGE": "Tuổi",
    "AMT_GOODS_PRICE": "Giá hàng hóa",
    "AMT_CREDIT": "Số tiền vay",
    "AMT_ANNUITY": "Số tiền trả góp mỗi kỳ",
    "AMT_INCOME_TOTAL": "Thu nhập năm",
    "DAYS_ID_PUBLISH": "Số ngày từ lần đổi giấy tờ tùy thân",
    "DAYS_LAST_PHONE_CHANGE": "Số ngày từ lần đổi số điện thoại",
    "DAYS_REGISTRATION": "Số ngày từ lần đổi đăng ký cư trú",
    "DAYS_EMPLOYED_ANOM": "Cờ DAYS_EMPLOYED = 365243 (hưu trí / không đi làm)",
    "REGION_POPULATION_RELATIVE": "Mật độ dân số vùng sinh sống",
    "REGION_RATING_CLIENT": "Xếp hạng vùng (1–3)",
    "REGION_RATING_CLIENT_W_CITY": "Xếp hạng vùng có tính thành phố (1–3)",
    "REG_CITY_NOT_LIVE_CITY": "Thành phố đăng ký khác nơi sống",
    "REG_CITY_NOT_WORK_CITY": "Thành phố đăng ký khác nơi làm việc",
    "OWN_CAR_AGE": "Tuổi xe ô tô",
    "FLAG_DOCUMENT_3": "Có nộp giấy tờ số 3",
    "APARTMENTS_AVG": "Tòa nhà nơi ở: diện tích căn hộ",
    "BASEMENTAREA_AVG": "Tòa nhà nơi ở: diện tích tầng hầm",
    "ELEVATORS_AVG": "Tòa nhà nơi ở: số thang máy",
    "ENTRANCES_AVG": "Tòa nhà nơi ở: số lối vào",
    "FLOORSMAX_AVG": "Tòa nhà nơi ở: số tầng tối đa",
    "LIVINGAREA_AVG": "Tòa nhà nơi ở: diện tích ở",
    "NONLIVINGAREA_AVG": "Tòa nhà nơi ở: diện tích không để ở",
    "TOTALAREA_MODE": "Tòa nhà nơi ở: tổng diện tích",
    "YEARS_BEGINEXPLUATATION_AVG": "Tòa nhà nơi ở: số năm đã đưa vào sử dụng",
    # previous_application
    "PREV_PAY_RATIO_MEAN": "TB (tổng phải trả / tiền vay) các khoản đã duyệt",
    "PREV_RATE_LAST": "Lãi suất năm ước lượng của khoản được duyệt gần nhất",
    "PREV_RATE_MIN": "Lãi suất năm ước lượng thấp nhất",
    "PREV_RATE_MAX": "Lãi suất năm ước lượng cao nhất",
    "PREV_RATE_MEAN": "Lãi suất năm ước lượng trung bình",
    "PREV_CREDIT_APP_RATIO_MEAN": "TB (tiền được duyệt / tiền xin vay)",
    "PREV_CREDIT_APP_RATIO_MIN": "Tỷ lệ tiền được duyệt / tiền xin thấp nhất",
    "PREV_REFUSED_RATE": "Tỷ lệ đơn bị từ chối",
    "PREV_REFUSED_CNT": "Số đơn bị từ chối",
    "PREV_APPROVED_RATE": "Tỷ lệ đơn được duyệt",
    "PREV_FIRST_DAYS": "Đơn đầu tiên cách đây bao nhiêu ngày",
    "PREV_LAST_DAYS": "Đơn gần nhất cách đây bao nhiêu ngày",
    "PREV365_REFUSED_CNT": "Số đơn bị từ chối trong 1 năm gần nhất",
    "ANNUITY_TO_PREV_MEAN": "Annuity hiện tại / annuity TB các đơn cũ",
    "CREDIT_TO_PREV_MEAN": "Số tiền vay hiện tại / tiền vay TB các đơn cũ",
    # installments_payments
    "ANNUITY_TO_MAX_INST": "Annuity hiện tại / kỳ trả lớn nhất từng có",
    "INS_INST_MAX": "Kỳ trả lớn nhất từng có",
    "INS_LATE_RATE": "Tỷ lệ kỳ trả trễ",
    "INS_LATE_MEAN": "Số ngày trễ trung bình",
    "INS_LATE_MAX": "Số ngày trễ lớn nhất",
    "INS_UNDERPAY_SUM": "Tổng số tiền trả thiếu",
    "INS_UNDERPAY_RATE": "Tỷ lệ kỳ trả thiếu",
    "INS180_LATE_MAX": "Số ngày trễ lớn nhất trong 180 ngày",
    "INS180_LATE_RATE": "Tỷ lệ kỳ trả trễ trong 180 ngày",
    "INS180_CNT": "Số kỳ đến hạn trong 180 ngày",
    "INS1000_DAYS_DIFF_MEAN": "Số ngày trả so với hạn, TB theo khoản vay (âm = sớm), 1000 ngày",
    "INS1000_DAYS_DIFF_MAX": "Số ngày trả so với hạn, khoản vay tệ nhất, 1000 ngày",
    "INS1000_PAY_DIFF_MEAN": "Tiền trả − tiền phải trả, TB theo khoản vay, 1000 ngày",
    "INS1000_PAY_DIFF_MIN": "Tiền trả − tiền phải trả, khoản vay thiếu nhiều nhất, 1000 ngày",
    # bureau
    "BUR_DEBT_RATIO": "Dư nợ / hạn mức các khoản đang hoạt động",
    "BUR_LAST_DAYS": "Khoản gần nhất mở cách đây bao nhiêu ngày",
    "BUR_FIRST_DAYS": "Khoản đầu tiên mở cách đây bao nhiêu ngày",
    "BUR_MAX_ENDDATE": "Ngày đáo hạn xa nhất",
    "BUR_ACTIVE_RATIO": "Tỷ lệ khoản đang hoạt động",
    "BUR_ACTIVE_CNT": "Số khoản đang hoạt động",
    "BUR365_CREDIT_SUM": "Tổng hạn mức mở trong 1 năm",
    "BUR365_CNT": "Số khoản mở trong 1 năm",
    "BUR730_CNT": "Số khoản mở trong 2 năm",
    # credit_card_balance
    "CC6M_UTIL_MEAN": "Tỷ lệ sử dụng hạn mức TB trong 6 tháng",
    "CC_UTIL_MEAN": "Tỷ lệ sử dụng hạn mức TB",
    "CC_UTIL_MAX": "Tỷ lệ sử dụng hạn mức lớn nhất",
    "CC_ATM_CNT_MEAN": "Số lần rút ATM TB mỗi tháng",
    "CC_ATM_MONTH_RATE": "Tỷ lệ tháng có rút ATM",
    "CC_ATM_SHARE": "Tỷ trọng rút ATM / tổng chi tiêu thẻ",
    "CC_BALANCE_MEAN": "Dư nợ thẻ TB",
    # POS_CASH_balance
    "POS_MONTH_CNT": "Số tháng có lịch sử POS",
    "POS_LOAN_CNT": "Số khoản vay POS",
    "POS_DPD_DEF_MAX": "Số ngày quá hạn lớn nhất (sau dung sai)",
    "POS_DPD_DEF_RATE": "Tỷ lệ tháng quá hạn (sau dung sai)",
    # Biến phân loại
    "ORGANIZATION_TYPE": "Loại tổ chức nơi làm việc",
    "OCCUPATION_TYPE": "Nghề nghiệp",
    "CODE_GENDER": "Giới tính",
    "NAME_EDUCATION_TYPE": "Trình độ học vấn",
    "NAME_FAMILY_STATUS": "Tình trạng hôn nhân",
    "WEEKDAY_APPR_PROCESS_START": "Thứ trong tuần nộp hồ sơ",
    "NAME_INCOME_TYPE": "Loại thu nhập",
    "FLAG_OWN_CAR": "Có ô tô",
    "FLAG_OWN_REALTY": "Có bất động sản",
    "WALLSMATERIAL_MODE": "Vật liệu tường nhà",
    "NAME_HOUSING_TYPE": "Loại nhà ở",
    "NAME_TYPE_SUITE": "Người đi cùng khi nộp hồ sơ",
    "NAME_CONTRACT_TYPE": "Loại hợp đồng (cash / revolving)",
    "FONDKAPREMONT_MODE": "Loại quỹ sửa chữa tòa nhà",
    "EMERGENCYSTATE_MODE": "Tòa nhà trong tình trạng khẩn cấp",
    "HOUSETYPE_MODE": "Loại nhà",
}


# Biến tổng hợp hàng loạt (m1 mục 3.7c, 3.7d) có tên dạng <BẢNG>_<CỬA SỔ>_<NHÓM>_<CỘT>_<PHÉP>,
# ví dụ BURG_24M_CARD_AMT_CREDIT_SUM_DEBT_MEAN -> mô tả được sinh tự động từ tên.
GRID_TABLE = {
    # tiền tố: (đơn vị đếm, mốc thời gian của cửa sổ)
    "BURG_": ("khoản vay ở tổ chức khác", "mở trong"),
    "PREVG_": ("đơn vay cũ", "quyết định trong"),
    "INSG_": ("kỳ trả góp", "đến hạn trong"),
    "POSG_": ("tháng lịch sử POS", "trong"),
    "CCG_": ("tháng lịch sử thẻ", "trong"),
}
GRID_WIN = {"3M": "3 tháng gần nhất", "6M": "6 tháng gần nhất", "12M": "12 tháng gần nhất",
            "24M": "24 tháng gần nhất", "ALL": "toàn bộ lịch sử"}
GRID_SEG = {"ALL": "", "ACTIVE": "đang hoạt động", "CLOSED": "đã đóng", "CONS": "vay tiêu dùng",
            "CARD": "thẻ tín dụng", "CAR": "vay mua ô tô", "MORT": "vay thế chấp", "MICRO": "vay nhỏ",
            "APPR": "được duyệt", "REF": "bị từ chối", "CASH": "vay tiền mặt", "REV": "vay hạn mức",
            "ACT": "hợp đồng đang hoạt động"}
GRID_COL = {
    "AMT_CREDIT_SUM_DEBT": "dư nợ", "AMT_CREDIT_SUM_OVERDUE": "số tiền đang quá hạn",
    "AMT_CREDIT_MAX_OVERDUE": "số tiền quá hạn lớn nhất từng có", "AMT_CREDIT_SUM": "số tiền vay / hạn mức",
    "CREDIT_DAY_OVERDUE": "số ngày đang quá hạn", "CNT_CREDIT_PROLONG": "số lần gia hạn",
    "DAYS_CREDIT_ENDDATE": "ngày đáo hạn (số ngày so với ngày nộp đơn)",
    "DAYS_CREDIT": "ngày mở khoản vay (số ngày trước ngày nộp đơn)",
    "AMT_APPLICATION": "số tiền xin vay", "AMT_CREDIT": "số tiền được duyệt",
    "AMT_ANNUITY": "tiền trả góp mỗi kỳ", "AMT_DOWN_PAYMENT": "tiền trả trước", "CNT_PAYMENT": "số kỳ trả",
    "CREDIT_APP_RATIO": "tỷ lệ tiền được duyệt / tiền xin", "DAYS_DECISION": "ngày quyết định (số ngày trước ngày nộp đơn)",
    "LATE_DAYS": "số ngày trả trễ", "DAYS_DIFF": "ngày trả − ngày đến hạn (âm = trả sớm)",
    "IS_LATE": "trả trễ", "UNDERPAY": "số tiền trả thiếu", "PAY_RATIO": "tỷ lệ tiền trả / tiền phải trả",
    "AMT_INSTALMENT": "tiền phải trả mỗi kỳ", "AMT_PAYMENT": "tiền đã trả",
    "SK_DPD_DEF": "số ngày quá hạn (sau dung sai)", "SK_DPD": "số ngày quá hạn", "IS_DPD": "quá hạn",
    "CNT_INSTALMENT_FUTURE": "số kỳ còn lại", "CNT_INSTALMENT": "tổng số kỳ", "REMAIN_RATIO": "tỷ lệ kỳ còn lại / tổng số kỳ",
    "AMT_BALANCE": "dư nợ thẻ", "UTIL": "tỷ lệ dùng hạn mức", "AMT_DRAWINGS_ATM_CURRENT": "số tiền rút ATM",
    "AMT_DRAWINGS_CURRENT": "số tiền chi tiêu", "AMT_PAYMENT_TOTAL_CURRENT": "số tiền trả thẻ",
    "PAY_TO_MIN": "tỷ lệ tiền trả / mức tối thiểu", "CNT_DRAWINGS_CURRENT": "số lần giao dịch",
}
GRID_AGG = {"SUM": "Tổng", "MIN": "Nhỏ nhất", "MAX": "Lớn nhất", "MEAN": "Trung bình"}
GRID_FLAG_AGG = {"SUM": "Số lần", "MAX": "Có ít nhất 1 lần", "MEAN": "Tỷ lệ", "MIN": "Lần nào cũng"}


def grid_desc(c):
    for prefix in GRID_TABLE:
        if c.startswith(prefix):
            unit, when = GRID_TABLE[prefix]
            win, seg, tail = c[len(prefix):].split("_", 2)
            seg_txt = GRID_SEG.get(seg, seg)
            scope = f"{unit} {seg_txt}".strip()
            if win == "ALL":
                period = "toàn bộ lịch sử"
            else:
                period = f"{when} {GRID_WIN[win]}"
            if tail == "CNT":
                return f"Số {scope}, {period}"
            col, agg = tail.rsplit("_", 1)
            if col.startswith("IS_"):
                return f"{GRID_FLAG_AGG[agg]} {GRID_COL.get(col, col)} ({scope}, {period})"
            return f"{GRID_AGG[agg]} {GRID_COL.get(col, col)} ({scope}, {period})"
    return None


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
lines.append("Cột: **Gain %** = tỷ trọng đóng góp trong mô hình (tổng 100%); **IV** = sức phân biệt tốt/xấu; "
             "**PSI** = lệch phân phối train vs application_test (< 0.1 là ổn định); **Miss** = tỷ lệ thiếu trên train.")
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
