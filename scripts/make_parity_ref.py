"""Chuẩn bị dữ liệu cho parity test giữa notebook và pipeline batch.

1. tests/ref_scores.parquet : điểm của 1.000 hồ sơ tính theo đường notebook
                              (feature m1 trong features/test.parquet + mô hình m2/m3 + quy đổi m4)
2. tests/parity_input.csv   : đúng 1.000 hồ sơ đó ở dạng thô (application_train.csv, bỏ TARGET)

Sau đó:
    python scripts/score_batch.py --run-date parity --input tests/parity_input.csv
    python -m pytest -q tests/
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

# 1. Điểm tham chiếu theo đường notebook (giống m4: ép category, predict_proba, kẹp PD, quy đổi điểm)
model = joblib.load("models/calibrated_model.pkl")
meta = json.load(open("models/model_meta.json", encoding="utf-8"))
policy = json.load(open("models/decision_policy.json", encoding="utf-8"))

ref = pd.read_parquet("features/test.parquet").sample(1000, random_state=0)
for c in meta["cat_features"]:
    ref[c] = ref[c].astype("category")
p = model.predict_proba(ref[meta["features"]])[:, 1]

factor = policy["pdo"] / np.log(2)
offset = policy["base"] - factor * np.log(policy["base_odds"])
pc = np.clip(p, 1e-4, 1 - 1e-4)
score = np.round(offset + factor * np.log((1 - pc) / pc)).astype(int)

Path("tests").mkdir(exist_ok=True)
pd.DataFrame({"SK_ID_CURR": ref["SK_ID_CURR"].values, "pd": p, "score": score}) \
    .to_parquet("tests/ref_scores.parquet", index=False)

# 2. Cùng các hồ sơ đó ở dạng thô
raw = pd.read_csv("data/application_train.csv")
raw[raw["SK_ID_CURR"].isin(ref["SK_ID_CURR"])].drop(columns="TARGET") \
    .to_csv("tests/parity_input.csv", index=False)
print("Đã ghi tests/ref_scores.parquet và tests/parity_input.csv:", len(ref), "hồ sơ")
