"""PD -> điểm -> band -> quyết định, và chuẩn bị ma trận X cho mô hình.

Dùng chung cho m4 (Buổi 5), batch (Buổi 6) và API (Buổi 7).
Thang điểm, band và cut-off đọc từ models/decision_policy.json (m4 ghi ra).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.load(open(ROOT / "models" / "decision_policy.json", encoding="utf-8"))
META = json.load(open(ROOT / "models" / "model_meta.json", encoding="utf-8"))

FACTOR = POLICY["pdo"] / np.log(2)
OFFSET = POLICY["base"] - FACTOR * np.log(POLICY["base_odds"])


def to_score(p):
    """PD -> điểm nguyên, giống m4: PD kẹp trong [0.0001, 0.9999] rồi làm tròn."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.round(OFFSET + FACTOR * np.log((1 - p) / p)).astype(int)


def to_band(score):
    cuts = [-np.inf] + POLICY["band_cuts"] + [np.inf]
    return pd.cut(pd.Series(score), cuts, labels=POLICY["band_labels"], right=False).astype(str).values


def to_decision(score):
    """>= cut-off: duyệt; trong vùng xám: duyệt thủ công; thấp hơn: từ chối."""
    low, cutoff = POLICY["grey_zone"]
    score = np.asarray(score)
    return np.where(score >= cutoff, "approve",
                    np.where(score >= low, "manual_review", "reject"))


def prepare_X(df, features=None):
    """Đúng thứ tự cột của mô hình; biến phân loại -> category theo danh mục lúc train, còn lại -> số."""
    if features is None:
        features = META["features"]
    X = df.reindex(columns=features).copy()
    for c in features:
        if c in META["categories"]:
            X[c] = pd.Categorical(X[c], categories=META["categories"][c])
        elif X[c].dtype.kind not in "biuf":          # chỉ đổi cột chưa phải số
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X
