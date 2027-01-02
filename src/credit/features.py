"""Feature engineering dùng chung cho train (m1), batch (Buổi 6) và API (Buổi 7).

Cách dùng:
    app  = read_table("data", "application_test")
    hist = history_features("data", keep=FEATURES)      # bảng lịch sử, 1 dòng / khách
    X    = build_features(app, hist)                    # 1 dòng / hồ sơ
"""
import gc
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- đọc dữ liệu
def downcast(df):
    """float64 -> float32, giống hàm read() trong m1."""
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    return df


def read_table(data_dir, name, usecols=None, ids=None):
    """Đọc 1 bảng csv; ids: chỉ giữ các SK_ID_CURR này (chấm một phần khách)."""
    df = downcast(pd.read_csv(f"{data_dir}/{name}.csv", usecols=usecols))
    if ids is not None:
        df = df[df["SK_ID_CURR"].isin(ids)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- 3.1 – 3.2 application
def clean_application(df, is_train=False):
    df = downcast(df.copy())

    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["AGE"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", np.nan)
    df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    df["NAME_INCOME_TYPE"] = df["NAME_INCOME_TYPE"].replace(
        ["Maternity leave", "Unemployed", "Businessman", "Student"], "Others")

    if is_train:
        df = df[df["CODE_GENDER"] != "XNA"].reset_index(drop=True)

    # Bỏ cột _MODE/_MEDI (trùng _AVG), trừ cột _MODE không có bản _AVG
    drop = [c for c in df.columns
            if c.endswith("_MEDI")
            or (c.endswith("_MODE") and c.replace("_MODE", "_AVG") in df.columns)]
    drop += ["DAYS_BIRTH", "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
             "DAYS_EMPLOYED", "FLAG_EMP_PHONE"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    return df


def app_features(df):
    df = df.copy()
    df["CREDIT_INCOME"]     = df["AMT_CREDIT"]  / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME"]    = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_GOODS"]      = df["AMT_CREDIT"]  / df["AMT_GOODS_PRICE"]
    df["CREDIT_TERM"]       = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_MEAN"]   = ext.mean(axis=1)
    df["EXT_MIN"]    = ext.min(axis=1)
    df["EXT_MAX"]    = ext.max(axis=1)
    df["EXT_PROD"]   = ext.prod(axis=1, min_count=3)
    df["EXT_NA_CNT"] = ext.isna().sum(axis=1)

    df["EMPLOYED_TO_AGE"] = df["EMPLOYED_YEARS"] / df["AGE"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


# ---------------------------------------------------------------- 3.3 bureau -> BUR_*
def agg_bureau(b, prefix="BUR_"):
    b = b.copy()
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["IS_BAD"] = b["CREDIT_ACTIVE"].isin(["Bad debt", "Sold"]).astype(int)
    b["IS_OVERDUE"] = (b["AMT_CREDIT_SUM_OVERDUE"] > 0).astype(int)
    b["IS_CARD"] = (b["CREDIT_TYPE"] == "Credit card").astype(int)
    b["ACTIVE_DEBT"] = b["AMT_CREDIT_SUM_DEBT"].where(b["IS_ACTIVE"] == 1)
    b["ACTIVE_CREDIT"] = b["AMT_CREDIT_SUM"].where(b["IS_ACTIVE"] == 1)

    g = b.groupby("SK_ID_CURR").agg(
        CNT         = ("SK_ID_BUREAU", "count"),
        ACTIVE_CNT  = ("IS_ACTIVE", "sum"),
        BAD_CNT     = ("IS_BAD", "sum"),
        OVERDUE_CNT = ("IS_OVERDUE", "sum"),
        OVERDUE_SUM = ("AMT_CREDIT_SUM_OVERDUE", "sum"),
        MAX_DPD     = ("CREDIT_DAY_OVERDUE", "max"),
        CARD_CNT    = ("IS_CARD", "sum"),
        PROLONG_SUM = ("CNT_CREDIT_PROLONG", "sum"),
        DEBT_SUM    = ("ACTIVE_DEBT", "sum"),
        CREDIT_SUM  = ("ACTIVE_CREDIT", "sum"),
        LAST_DAYS   = ("DAYS_CREDIT", "max"),
        FIRST_DAYS  = ("DAYS_CREDIT", "min"),
        MAX_ENDDATE = ("DAYS_CREDIT_ENDDATE", "max"),
    )
    g["ACTIVE_RATIO"] = g["ACTIVE_CNT"] / g["CNT"]
    g["DEBT_RATIO"]   = (g["DEBT_SUM"] / g["CREDIT_SUM"]).replace([np.inf, -np.inf], np.nan)
    return g.add_prefix(prefix)


def bureau_features(bureau):
    bur_all = agg_bureau(bureau, "BUR_")
    bur_365 = agg_bureau(bureau[bureau["DAYS_CREDIT"] >= -365], "BUR365_")[
        ["BUR365_CNT", "BUR365_OVERDUE_CNT", "BUR365_CREDIT_SUM"]]
    bur_730 = agg_bureau(bureau[bureau["DAYS_CREDIT"] >= -730], "BUR730_")[
        ["BUR730_CNT", "BUR730_OVERDUE_CNT", "BUR730_CREDIT_SUM"]]
    return bur_all.join(bur_365, how="left").join(bur_730, how="left").reset_index()


# ---------------------------------------------------------------- 3.4 bureau_balance -> BB_*
def bureau_balance_features(bb, bureau_keys):
    bb = bb.copy()
    bb["IS_LATE"]   = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int)
    bb["IS_LATE30"] = bb["STATUS"].isin(["2", "3", "4", "5"]).astype(int)

    bb_loan = bb.groupby("SK_ID_BUREAU").agg(
        MONTH_CNT  = ("MONTHS_BALANCE", "count"),
        LATE_CNT   = ("IS_LATE", "sum"),
        LATE30_CNT = ("IS_LATE30", "sum"),
    ).reset_index()
    bb_loan = bb_loan.merge(bureau_keys, on="SK_ID_BUREAU", how="inner")

    g = bb_loan.groupby("SK_ID_CURR").agg(
        MONTH_CNT  = ("MONTH_CNT", "sum"),
        LATE_CNT   = ("LATE_CNT", "sum"),
        LATE30_CNT = ("LATE30_CNT", "sum"),
    )
    g["LATE_RATE"] = g["LATE_CNT"] / g["MONTH_CNT"]
    return g.add_prefix("BB_").reset_index()


# ---------------------------------------------------------------- 3.5 installments -> INS_*
def installment_level(ins):
    """Gộp các lần trả của cùng 1 kỳ thành 1 dòng / kỳ trả góp."""
    return ins.groupby(["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"], as_index=False).agg(
        DAYS_INSTALMENT    = ("DAYS_INSTALMENT", "min"),
        AMT_INSTALMENT     = ("AMT_INSTALMENT", "max"),
        DAYS_ENTRY_PAYMENT = ("DAYS_ENTRY_PAYMENT", "max"),
        AMT_PAYMENT        = ("AMT_PAYMENT", "sum"),
    )


def agg_installments(ins, prefix="INS_"):
    k = installment_level(ins)
    k["LATE_DAYS"]   = (k["DAYS_ENTRY_PAYMENT"] - k["DAYS_INSTALMENT"]).clip(lower=0)
    k["IS_LATE"]     = (k["LATE_DAYS"] > 0).astype(int)
    k["IS_LATE30"]   = (k["LATE_DAYS"] > 30).astype(int)
    k["UNDERPAY"]    = (k["AMT_INSTALMENT"] - k["AMT_PAYMENT"]).clip(lower=0)
    k["IS_UNDERPAY"] = (k["UNDERPAY"] > 1).astype(int)

    g = k.groupby("SK_ID_CURR").agg(
        CNT           = ("NUM_INSTALMENT_NUMBER", "count"),
        LATE_RATE     = ("IS_LATE", "mean"),
        LATE30_CNT    = ("IS_LATE30", "sum"),
        LATE_MAX      = ("LATE_DAYS", "max"),
        LATE_MEAN     = ("LATE_DAYS", "mean"),
        UNDERPAY_RATE = ("IS_UNDERPAY", "mean"),
        UNDERPAY_SUM  = ("UNDERPAY", "sum"),
        PAY_SUM       = ("AMT_PAYMENT", "sum"),
        INST_SUM      = ("AMT_INSTALMENT", "sum"),
    )
    g["PAID_RATIO"] = (g["PAY_SUM"] / g["INST_SUM"]).replace([np.inf, -np.inf], np.nan)
    g = g.drop(columns=["PAY_SUM", "INST_SUM"])
    return g.add_prefix(prefix)


def installment_features(ins):
    ins_all = agg_installments(ins, "INS_")
    ins_180 = agg_installments(ins[ins["DAYS_INSTALMENT"] >= -180], "INS180_")[
        ["INS180_CNT", "INS180_LATE_RATE", "INS180_LATE_MAX", "INS180_UNDERPAY_SUM"]]
    return ins_all.join(ins_180, how="left").reset_index()


# ---------------------------------------------------------------- 3.6 previous_application -> PREV_*
def agg_prev(p, prefix="PREV_"):
    p = p.copy()
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        p[c] = p[c].replace(365243, np.nan)

    p["IS_APPROVED"]   = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    p["IS_REFUSED"]    = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["IS_CANCELED"]   = (p["NAME_CONTRACT_STATUS"] == "Canceled").astype(int)
    p["IS_HIGH_YIELD"] = (p["NAME_YIELD_GROUP"] == "high").astype(int)
    p["IS_ACTIVE"]     = ((p["IS_APPROVED"] == 1) & (p["DAYS_LAST_DUE_1ST_VERSION"] > 0)).astype(int)

    p["CREDIT_APP_RATIO"]   = (p["AMT_CREDIT"] / p["AMT_APPLICATION"]).replace([np.inf, -np.inf], np.nan)
    p["DOWN_PAYMENT_RATIO"] = (p["AMT_DOWN_PAYMENT"] / p["AMT_APPLICATION"]).replace([np.inf, -np.inf], np.nan)

    g = p.groupby("SK_ID_CURR").agg(
        CNT                     = ("SK_ID_PREV", "count"),
        APPROVED_CNT            = ("IS_APPROVED", "sum"),
        REFUSED_CNT             = ("IS_REFUSED", "sum"),
        CANCELED_CNT            = ("IS_CANCELED", "sum"),
        ACTIVE_CNT              = ("IS_ACTIVE", "sum"),
        HIGH_YIELD_CNT          = ("IS_HIGH_YIELD", "sum"),
        CREDIT_APP_RATIO_MEAN   = ("CREDIT_APP_RATIO", "mean"),
        CREDIT_APP_RATIO_MIN    = ("CREDIT_APP_RATIO", "min"),
        DOWN_PAYMENT_RATIO_MEAN = ("DOWN_PAYMENT_RATIO", "mean"),
        AMT_CREDIT_MEAN         = ("AMT_CREDIT", "mean"),
        AMT_ANNUITY_MEAN        = ("AMT_ANNUITY", "mean"),
        CNT_PAYMENT_MEAN        = ("CNT_PAYMENT", "mean"),
        LAST_DAYS               = ("DAYS_DECISION", "max"),
        FIRST_DAYS              = ("DAYS_DECISION", "min"),
    )
    g["REFUSED_RATE"]  = g["REFUSED_CNT"]  / g["CNT"]
    g["APPROVED_RATE"] = g["APPROVED_CNT"] / g["CNT"]
    return g.add_prefix(prefix)


def prev_features(prev):
    prev_all = agg_prev(prev, "PREV_")
    prev_365 = agg_prev(prev[prev["DAYS_DECISION"] >= -365], "PREV365_")[
        ["PREV365_CNT", "PREV365_REFUSED_CNT"]]
    return prev_all.join(prev_365, how="left").reset_index()


# ---------------------------------------------------------------- 3.7 POS -> POS_*, credit card -> CC_*
def agg_pos(p, prefix="POS_"):
    p = p.copy()
    p["IS_DPD"]       = (p["SK_DPD"] > 0).astype(int)
    p["IS_DPD_DEF"]   = (p["SK_DPD_DEF"] > 0).astype(int)
    p["IS_COMPLETED"] = (p["NAME_CONTRACT_STATUS"] == "Completed").astype(int)

    g = p.groupby("SK_ID_CURR").agg(
        MONTH_CNT        = ("MONTHS_BALANCE", "count"),
        LOAN_CNT         = ("SK_ID_PREV", "nunique"),
        COMPLETED_CNT    = ("IS_COMPLETED", "sum"),
        DPD_MAX          = ("SK_DPD", "max"),
        DPD_MEAN         = ("SK_DPD", "mean"),
        DPD_RATE         = ("IS_DPD", "mean"),
        DPD_DEF_MAX      = ("SK_DPD_DEF", "max"),
        DPD_DEF_RATE     = ("IS_DPD_DEF", "mean"),
        INST_FUTURE_MEAN = ("CNT_INSTALMENT_FUTURE", "mean"),
        LAST_MONTH       = ("MONTHS_BALANCE", "max"),
    )
    return g.add_prefix(prefix)


def pos_features(pos):
    pos_all = agg_pos(pos, "POS_")
    pos_6m = agg_pos(pos[pos["MONTHS_BALANCE"] >= -6], "POS6M_")[["POS6M_DPD_MAX", "POS6M_DPD_RATE"]]
    return pos_all.join(pos_6m, how="left").reset_index()


def agg_cc(c, prefix="CC_"):
    c = c.copy()
    c["UTIL"]         = (c["AMT_BALANCE"] / c["AMT_CREDIT_LIMIT_ACTUAL"]).replace([np.inf, -np.inf], np.nan)
    c["IS_ATM"]       = (c["AMT_DRAWINGS_ATM_CURRENT"] > 0).astype(int)
    c["IS_BELOW_MIN"] = ((c["AMT_INST_MIN_REGULARITY"] > 0) &
                         (c["AMT_PAYMENT_TOTAL_CURRENT"] < c["AMT_INST_MIN_REGULARITY"])).astype(int)
    c["IS_DPD"]       = (c["SK_DPD"] > 0).astype(int)

    g = c.groupby("SK_ID_CURR").agg(
        MONTH_CNT      = ("MONTHS_BALANCE", "count"),
        UTIL_MEAN      = ("UTIL", "mean"),
        UTIL_MAX       = ("UTIL", "max"),
        BALANCE_MEAN   = ("AMT_BALANCE", "mean"),
        LIMIT_MAX      = ("AMT_CREDIT_LIMIT_ACTUAL", "max"),
        ATM_DRAW_SUM   = ("AMT_DRAWINGS_ATM_CURRENT", "sum"),
        DRAW_SUM       = ("AMT_DRAWINGS_CURRENT", "sum"),
        ATM_MONTH_RATE = ("IS_ATM", "mean"),
        ATM_CNT_MEAN   = ("CNT_DRAWINGS_ATM_CURRENT", "mean"),
        BELOW_MIN_RATE = ("IS_BELOW_MIN", "mean"),
        DPD_MAX        = ("SK_DPD", "max"),
        DPD_RATE       = ("IS_DPD", "mean"),
        DPD_DEF_MAX    = ("SK_DPD_DEF", "max"),
    )
    g["ATM_SHARE"] = (g["ATM_DRAW_SUM"] / g["DRAW_SUM"]).replace([np.inf, -np.inf], np.nan)
    g = g.drop(columns=["DRAW_SUM"])
    return g.add_prefix(prefix)


def cc_features(cc):
    cc_all = agg_cc(cc, "CC_")
    cc_6m = agg_cc(cc[cc["MONTHS_BALANCE"] >= -6], "CC6M_")[
        ["CC6M_UTIL_MEAN", "CC6M_ATM_DRAW_SUM", "CC6M_BELOW_MIN_RATE"]]
    return cc_all.join(cc_6m, how="left").reset_index()


# ---------------------------------------------------------------- 3.7b lãi suất và hành vi trả nợ
def rate_features(prev):
    p = prev[(prev["NAME_CONTRACT_STATUS"] == "Approved")
             & (prev["AMT_CREDIT"] > 0)
             & (prev["CNT_PAYMENT"] > 0)
             & (prev["AMT_ANNUITY"] > 0)].copy()
    p["PAY_RATIO"] = p["AMT_ANNUITY"] * p["CNT_PAYMENT"] / p["AMT_CREDIT"]
    p["RATE_YEAR"] = (p["PAY_RATIO"] - 1) / (p["CNT_PAYMENT"] / 12)

    g = p.groupby("SK_ID_CURR").agg(
        PREV_RATE_MEAN      = ("RATE_YEAR", "mean"),
        PREV_RATE_MAX       = ("RATE_YEAR", "max"),
        PREV_RATE_MIN       = ("RATE_YEAR", "min"),
        PREV_PAY_RATIO_MEAN = ("PAY_RATIO", "mean"),
    )
    # Giữ đúng cách sort của m1 (quicksort). Khi 2 đơn trùng DAYS_DECISION, đơn được chọn
    # phụ thuộc thứ tự dòng, nên phải tính trên toàn bộ bảng (ids=None) mới khớp 100% với m1.
    # Lần train lại sau nên đổi thành sort_values(["DAYS_DECISION", "SK_ID_PREV"]).
    last = p.sort_values("DAYS_DECISION").groupby("SK_ID_CURR").tail(1).set_index("SK_ID_CURR")
    g["PREV_RATE_LAST"] = last["RATE_YEAR"]
    return g.reset_index()


def ins_diff_features(ins):
    k = installment_level(ins)
    k["PAY_DIFF"]  = k["AMT_PAYMENT"] - k["AMT_INSTALMENT"]
    k["DAYS_DIFF"] = k["DAYS_ENTRY_PAYMENT"] - k["DAYS_INSTALMENT"]

    k1000 = k[k["DAYS_INSTALMENT"] > -1000]
    loan = k1000.groupby(["SK_ID_CURR", "SK_ID_PREV"]).agg(
        PAY_DIFF  = ("PAY_DIFF", "mean"),
        DAYS_DIFF = ("DAYS_DIFF", "mean"),
    ).reset_index()

    g = loan.groupby("SK_ID_CURR").agg(
        INS1000_PAY_DIFF_MEAN  = ("PAY_DIFF", "mean"),
        INS1000_PAY_DIFF_MIN   = ("PAY_DIFF", "min"),
        INS1000_DAYS_DIFF_MEAN = ("DAYS_DIFF", "mean"),
        INS1000_DAYS_DIFF_MAX  = ("DAYS_DIFF", "max"),
    )
    g["INS_INST_MAX"] = k.groupby("SK_ID_CURR")["AMT_INSTALMENT"].max()
    return g.reset_index()


# ---------------------------------------------------------------- 3.7c – 3.7d tổng hợp hàng loạt
def grid_agg(df, time_col, windows, segs, cols, prefix, keep=None, to_float32=True):
    """Giống grid_agg trong m1 nhưng không chọn biến: chỉ giữ các cột có trong keep.
    keep=None giữ tất cả (rất nặng với bureau)."""
    blocks = []
    for wname, start in windows:
        if start is None:
            w = df
        else:
            w = df[df[time_col] >= start]

        for sname, seg_col, seg_val in segs:
            name_start = f"{prefix}{wname}_{sname}_"
            if keep is not None and not any(c.startswith(name_start) for c in keep):
                continue

            if seg_col is None:
                s = w
            else:
                s = w[w[seg_col] == seg_val]

            g = s.groupby("SK_ID_CURR")[cols].agg(["sum", "min", "max", "mean"])
            g.columns = [f"{c}_{a}".upper() for c, a in g.columns]
            g.insert(0, "CNT", s.groupby("SK_ID_CURR").size())
            g = g.add_prefix(name_start)
            if to_float32:
                g = g.astype("float32")
            if keep is not None:
                g = g[[c for c in g.columns if c in keep]]
            if g.shape[1] > 0:
                blocks.append(g)

    if len(blocks) == 0:
        return pd.DataFrame({"SK_ID_CURR": pd.Series(dtype="int64")})
    return pd.concat(blocks, axis=1).copy().reset_index()   # copy: gom bộ nhớ, tránh PerformanceWarning


def bureau_grid(bureau, keep=None):
    b = bureau.copy()
    b["TYPE"] = b["CREDIT_TYPE"].map({
        "Consumer credit": "CONS", "Credit card": "CARD", "Car loan": "CAR",
        "Mortgage": "MORT", "Microloan": "MICRO"})
    return grid_agg(
        b, "DAYS_CREDIT",
        windows=[("3M", -90), ("6M", -180), ("12M", -360), ("24M", -720), ("ALL", None)],
        segs=[("ALL", None, None),
              ("ACTIVE", "CREDIT_ACTIVE", "Active"),
              ("CLOSED", "CREDIT_ACTIVE", "Closed"),
              ("CONS", "TYPE", "CONS"), ("CARD", "TYPE", "CARD"), ("CAR", "TYPE", "CAR"),
              ("MORT", "TYPE", "MORT"), ("MICRO", "TYPE", "MICRO")],
        cols=["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_MAX_OVERDUE",
              "CREDIT_DAY_OVERDUE", "CNT_CREDIT_PROLONG", "DAYS_CREDIT", "DAYS_CREDIT_ENDDATE"],
        prefix="BURG_", keep=keep, to_float32=False)   # m1 không ép float32 cho BURG_


def prev_grid(prev, keep=None):
    p = prev.copy()
    p["CREDIT_APP_RATIO"] = (p["AMT_CREDIT"] / p["AMT_APPLICATION"]).replace([np.inf, -np.inf], np.nan)
    return grid_agg(
        p, "DAYS_DECISION",
        windows=[("3M", -90), ("6M", -180), ("12M", -365), ("24M", -730), ("ALL", None)],
        segs=[("ALL", None, None),
              ("APPR", "NAME_CONTRACT_STATUS", "Approved"),
              ("REF", "NAME_CONTRACT_STATUS", "Refused"),
              ("CASH", "NAME_CONTRACT_TYPE", "Cash loans"),
              ("CONS", "NAME_CONTRACT_TYPE", "Consumer loans"),
              ("REV", "NAME_CONTRACT_TYPE", "Revolving loans")],
        cols=["AMT_APPLICATION", "AMT_CREDIT", "AMT_ANNUITY", "AMT_DOWN_PAYMENT",
              "CNT_PAYMENT", "CREDIT_APP_RATIO", "DAYS_DECISION"],
        prefix="PREVG_", keep=keep)


def ins_grid(ins, keep=None):
    k = installment_level(ins)
    k["LATE_DAYS"] = (k["DAYS_ENTRY_PAYMENT"] - k["DAYS_INSTALMENT"]).clip(lower=0)
    k["DAYS_DIFF"] = k["DAYS_ENTRY_PAYMENT"] - k["DAYS_INSTALMENT"]
    k["IS_LATE"]   = (k["LATE_DAYS"] > 0).astype("float32")
    k["UNDERPAY"]  = (k["AMT_INSTALMENT"] - k["AMT_PAYMENT"]).clip(lower=0)
    k["PAY_RATIO"] = (k["AMT_PAYMENT"] / k["AMT_INSTALMENT"]).replace([np.inf, -np.inf], np.nan)
    return grid_agg(
        k, "DAYS_INSTALMENT",
        windows=[("3M", -90), ("6M", -180), ("12M", -365), ("24M", -730), ("ALL", None)],
        segs=[("ALL", None, None)],
        cols=["LATE_DAYS", "DAYS_DIFF", "IS_LATE", "UNDERPAY", "PAY_RATIO", "AMT_INSTALMENT", "AMT_PAYMENT"],
        prefix="INSG_", keep=keep)


def pos_grid(pos, keep=None):
    p = pos.copy()
    p["IS_DPD"] = (p["SK_DPD"] > 0).astype("float32")
    p["REMAIN_RATIO"] = (p["CNT_INSTALMENT_FUTURE"] / p["CNT_INSTALMENT"]).replace([np.inf, -np.inf], np.nan)
    return grid_agg(
        p, "MONTHS_BALANCE",
        windows=[("3M", -3), ("6M", -6), ("12M", -12), ("24M", -24), ("ALL", None)],
        segs=[("ALL", None, None), ("ACT", "NAME_CONTRACT_STATUS", "Active")],
        cols=["SK_DPD", "SK_DPD_DEF", "IS_DPD", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "REMAIN_RATIO"],
        prefix="POSG_", keep=keep)


def cc_grid(cc, keep=None):
    c = cc.copy()
    c["UTIL"]       = (c["AMT_BALANCE"] / c["AMT_CREDIT_LIMIT_ACTUAL"]).replace([np.inf, -np.inf], np.nan)
    c["PAY_TO_MIN"] = (c["AMT_PAYMENT_TOTAL_CURRENT"] / c["AMT_INST_MIN_REGULARITY"]).replace([np.inf, -np.inf], np.nan)
    return grid_agg(
        c, "MONTHS_BALANCE",
        windows=[("3M", -3), ("6M", -6), ("12M", -12), ("24M", -24), ("ALL", None)],
        segs=[("ALL", None, None)],
        cols=["AMT_BALANCE", "UTIL", "AMT_DRAWINGS_CURRENT", "AMT_DRAWINGS_ATM_CURRENT",
              "AMT_PAYMENT_TOTAL_CURRENT", "PAY_TO_MIN", "CNT_DRAWINGS_CURRENT", "SK_DPD"],
        prefix="CCG_", keep=keep)


# ---------------------------------------------------------------- bảng lịch sử (offline / online store)
def history_features(data_dir, ids=None, keep=None):
    """Toàn bộ feature lịch sử, 1 dòng / SK_ID_CURR.
    ids : chỉ tính cho các khách này (None = tất cả). Chỉ dùng để thử nhanh:
          PREV_RATE_LAST có thể lệch ở vài khách (xem rate_features).
    keep: danh sách biến cần giữ cho phần tổng hợp hàng loạt (BURG_, PREVG_, INSG_, POSG_, CCG_)."""
    bureau = read_table(data_dir, "bureau", ids=ids, usecols=[
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_TYPE", "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG"])
    bb = pd.read_csv(f"{data_dir}/bureau_balance.csv", dtype={"STATUS": "category"})
    bb = bb[bb["SK_ID_BUREAU"].isin(bureau["SK_ID_BUREAU"])]

    parts = [bureau_features(bureau),
             bureau_balance_features(bb, bureau[["SK_ID_CURR", "SK_ID_BUREAU"]])]
    del bb; gc.collect()

    ins = read_table(data_dir, "installments_payments", ids=ids, usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"])
    parts.append(installment_features(ins))

    prev = read_table(data_dir, "previous_application", ids=ids, usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "NAME_YIELD_GROUP",
        "AMT_APPLICATION", "AMT_CREDIT", "AMT_ANNUITY", "AMT_DOWN_PAYMENT", "CNT_PAYMENT",
        "DAYS_DECISION", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE", "DAYS_TERMINATION"])
    parts.append(prev_features(prev))

    pos = read_table(data_dir, "POS_CASH_balance", ids=ids, usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"])
    parts.append(pos_features(pos))

    cc = read_table(data_dir, "credit_card_balance", ids=ids, usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT", "CNT_DRAWINGS_ATM_CURRENT",
        "CNT_DRAWINGS_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT", "AMT_INST_MIN_REGULARITY",
        "SK_DPD", "SK_DPD_DEF"])
    parts.append(cc_features(cc))

    parts.append(rate_features(prev))
    parts.append(ins_diff_features(ins))
    parts.append(bureau_grid(bureau, keep))
    parts.append(prev_grid(prev, keep))
    parts.append(ins_grid(ins, keep))
    parts.append(pos_grid(pos, keep))
    parts.append(cc_grid(cc, keep))
    del bureau, ins, prev, pos, cc; gc.collect()

    hist = parts[0]
    for p in parts[1:]:
        hist = hist.merge(p, on="SK_ID_CURR", how="outer")
    return hist


# ---------------------------------------------------------------- 3.8 ghép application + lịch sử
def combine(app_feat, hist):
    """app_feat: kết quả app_features(); hist: kết quả history_features() (hoặc vài dòng đọc từ online store)."""
    df = app_feat.merge(hist, on="SK_ID_CURR", how="left").copy()

    # Cờ có/không có lịch sử, đặt ngay sau nhóm CC_ để giữ đúng thứ tự cột như m1
    pos = df.columns.get_loc("CC6M_BELOW_MIN_RATE") + 1
    df.insert(pos,     "HAS_BUREAU", df["BUR_CNT"].notna().astype(int))
    df.insert(pos + 1, "HAS_BB",     df["BB_MONTH_CNT"].notna().astype(int))
    df.insert(pos + 2, "HAS_INST",   df["INS_CNT"].notna().astype(int))
    df.insert(pos + 3, "HAS_PREV",   df["PREV_CNT"].notna().astype(int))
    df.insert(pos + 4, "HAS_POS",    df["POS_MONTH_CNT"].notna().astype(int))
    df.insert(pos + 5, "HAS_CC",     df["CC_MONTH_CNT"].notna().astype(int))

    # Khách không có lịch sử: biến đếm / tổng = 0
    fill = [c for c in hist.columns if c != "SK_ID_CURR" and c.endswith(("_CNT", "_SUM"))]
    df[fill] = df[fill].fillna(0)
    df = df.copy()                       # gom lại bộ nhớ sau insert / fillna (tránh PerformanceWarning)

    df["ANNUITY_TO_MAX_INST"]  = df["AMT_ANNUITY"] / df["INS_INST_MAX"]
    df["ANNUITY_TO_PREV_MEAN"] = df["AMT_ANNUITY"] / df["PREV_AMT_ANNUITY_MEAN"]
    df["CREDIT_TO_PREV_MEAN"]  = df["AMT_CREDIT"]  / df["PREV_AMT_CREDIT_MEAN"]

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def build_features(app, hist, is_train=False):
    """app: application thô (csv hoặc 1 dòng từ API) -> bảng feature đầy đủ."""
    return combine(app_features(clean_application(app, is_train)), hist)
