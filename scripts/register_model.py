"""Đăng ký mô hình A-score lên MLflow và gắn alias champion.

Chạy từ bất kỳ đâu:  python scripts/register_model.py
Mỗi lần chạy tạo một version mới của model "a_score" và chuyển alias champion sang version đó.
Xem giao diện:       mlflow ui --backend-store-uri sqlite:///mlflow.db   (chạy ở thư mục gốc project)
"""
import json
import os
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from credit.scoring import META, prepare_X, to_score

model = joblib.load("models/calibrated_model.pkl")

# 1. Kết quả đánh giá trên valid / test / OOT -> models/eval_report.json
report = {"train_gini": META["gini"]["train"]}
for name in ["valid", "test", "oot"]:
    d = pd.read_parquet(f"features/{name}.parquet")
    p = model.predict_proba(prepare_X(d))[:, 1]
    auc = roc_auc_score(d["TARGET"], p)
    fpr, tpr, _ = roc_curve(d["TARGET"], p)
    report[f"{name}_auc"] = round(float(auc), 4)
    report[f"{name}_gini"] = round(float(2 * auc - 1), 4)
    report[f"{name}_ks"] = round(float((tpr - fpr).max()), 4)
    report[f"{name}_pd_mean"] = round(float(p.mean()), 4)
    report[f"{name}_bad_rate"] = round(float(d["TARGET"].mean()), 4)
    report[f"{name}_score_median"] = float(np.median(to_score(p)))
json.dump(report, open("models/eval_report.json", "w"), indent=2)
print(json.dumps(report, indent=2))

# 2. Danh sách biến phân loại lúc train, để batch / API ép kiểu giống hệt
json.dump(META["cat_features"], open("features/cat_features.json", "w"), indent=2)

# 3. Log lên MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("a_score")

params = {"algo": "lightgbm", "calibration": "platt (sigmoid, fit trên valid)",
          "n_features": len(META["features"]), "n_cat_features": len(META["cat_features"]),
          "best_iteration": META["best_iteration"], "train_date": META["train_date"]}
for k in ["learning_rate", "num_leaves", "min_child_samples", "colsample_bytree",
          "subsample", "reg_lambda"]:
    params[f"lgbm_{k}"] = META["params"][k]

with mlflow.start_run(run_name="lgbm_platt_386f") as run:
    mlflow.log_params(params)
    mlflow.log_metrics(report)
    mlflow.log_artifact("features/selected.json")
    mlflow.log_artifact("features/cat_features.json")
    mlflow.log_artifact("models/model_meta.json")
    mlflow.log_artifact("models/decision_policy.json")
    mlflow.log_artifact("models/eval_report.json")
    mlflow.log_artifact("src/credit/features.py", artifact_path="code")
    mlflow.log_artifact("src/credit/scoring.py", artifact_path="code")
    info = mlflow.sklearn.log_model(model, name="model",
                                    registered_model_name="a_score",
                                    serialization_format="cloudpickle")

# 4. Gắn alias champion cho version vừa tạo
client = mlflow.MlflowClient()
version = info.registered_model_version
client.set_registered_model_alias("a_score", "champion", version)
client.update_model_version("a_score", version,
                            description=f"LightGBM + Platt, {len(META['features'])} biến, "
                                        f"Gini OOT {report['oot_gini']}")
print(f"\nĐã đăng ký a_score version {version}, alias champion -> {version}")
