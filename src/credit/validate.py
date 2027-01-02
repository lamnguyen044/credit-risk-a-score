"""Kiểm tra đầu vào trước khi chấm. Mỗi lỗi là một lý do để dừng job, kèm thông báo rõ sai ở đâu."""


def validate_application(app):
    """Kiểm tra dữ liệu application thô (trước khi tính feature)."""
    if "SK_ID_CURR" not in app.columns:
        raise ValueError("Thiếu cột SK_ID_CURR")
    if not app["SK_ID_CURR"].is_unique:
        n = app["SK_ID_CURR"].duplicated().sum()
        raise ValueError(f"Trùng SK_ID_CURR: {n} dòng")
    bad = app["AMT_INCOME_TOTAL"].isna() | (app["AMT_INCOME_TOTAL"] <= 0)
    if bad.any():
        raise ValueError(f"AMT_INCOME_TOTAL thiếu hoặc <= 0: {bad.sum()} hồ sơ, "
                         f"ví dụ SK_ID_CURR {app.loc[bad, 'SK_ID_CURR'].head(5).tolist()}")
    bad = app["AMT_CREDIT"].isna() | (app["AMT_CREDIT"] <= 0)
    if bad.any():
        raise ValueError(f"AMT_CREDIT thiếu hoặc <= 0: {bad.sum()} hồ sơ")
    return True


def validate_features(X, features, expected_rows=None):
    """Kiểm tra bảng feature (sau khi tính, trước khi đưa vào mô hình)."""
    missing_cols = [c for c in features if c not in X.columns]
    if missing_cols:
        raise ValueError(f"Thiếu {len(missing_cols)} cột feature, ví dụ {missing_cols[:5]}")
    # Lúc train biến thiếu nhiều nhất ~94%; > 98% nghĩa là bảng nguồn có vấn đề
    na = X[features].isna().mean()
    empty = na[na > 0.98].index.tolist()
    if len(X) >= 100 and empty:
        raise ValueError(f"Cột gần như rỗng (> 98% missing): {empty[:10]}")
    if expected_rows:
        ratio = len(X) / expected_rows
        if not 0.5 < ratio < 2:
            raise ValueError(f"Số dòng bất thường: {len(X)} (kỳ vọng khoảng {expected_rows})")
    return True
