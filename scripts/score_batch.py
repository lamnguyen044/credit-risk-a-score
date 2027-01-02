"""Chấm điểm batch bằng mô hình champion trong MLflow.

Chạy ở thư mục gốc project (hoặc bất kỳ đâu):
    python scripts/score_batch.py --run-date 20270102
    python scripts/score_batch.py --run-date parity --input tests/parity_input.csv

Đầu ra:
    output/scores_<run-date>.parquet   mỗi hồ sơ 1 dòng: pd, score, band, decision, model_version, scoring_date
    logs/batch_<run-date>.log          log của lần chạy
    output/_SUCCESS_<run-date>         chỉ có khi job chạy xong
Chạy lại cùng run-date sẽ ghi đè, luôn ra đúng 1 bản.
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from credit.features import read_table, history_features, build_features
from credit.scoring import prepare_X, to_score, to_band, to_decision
from credit.validate import validate_application, validate_features

ap = argparse.ArgumentParser()
ap.add_argument("--run-date", required=True)
ap.add_argument("--input", default="data/application_test.csv")
args = ap.parse_args()

Path("output").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(f"logs/batch_{args.run_date}.log", encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.getLogger("score_batch")
t0 = time.time()

# 1. Mô hình champion: load theo alias, ghi lại số version thật
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mv = mlflow.MlflowClient().get_model_version_by_alias("a_score", "champion")
model = mlflow.sklearn.load_model("models:/a_score@champion")
FEAT = json.load(open("features/selected.json"))
log.info("Mô hình a_score@champion = version %s, %d biến", mv.version, len(FEAT))

# 2. Đọc và kiểm tra hồ sơ cần chấm
app = read_table(".", args.input.removesuffix(".csv"))
if "TARGET" in app.columns:
    app = app.drop(columns="TARGET")
validate_application(app)
log.info("Đọc %d hồ sơ từ %s", len(app), args.input)

# 3. Feature: lịch sử tính trên toàn bộ bảng rồi ghép với application (cùng code với m1)
hist = history_features("data", keep=FEAT)
X = build_features(app, hist)
validate_features(X, FEAT)
log.info("Tính xong feature: %d dòng x %d cột (%.0f giây)", X.shape[0], X.shape[1], time.time() - t0)

# 4. Chấm điểm
p = model.predict_proba(prepare_X(X, FEAT))[:, 1]
out = pd.DataFrame({"SK_ID_CURR": X["SK_ID_CURR"].values, "pd": p})
out["score"] = to_score(out["pd"])
out["band"] = to_band(out["score"])
out["decision"] = to_decision(out["score"])
out["model_version"] = str(mv.version)
out["scoring_date"] = args.run_date

# 5. Ghi kết quả (ghi đè file cùng ngày) và đánh dấu job thành công
out.to_parquet(f"output/scores_{args.run_date}.parquet", index=False)
Path(f"output/_SUCCESS_{args.run_date}").write_text(
    f"{len(out)} dòng, model version {mv.version}, {time.time() - t0:.0f} giây\n")
log.info("Ghi %d dòng vào output/scores_%s.parquet, version %s", len(out), args.run_date, mv.version)
log.info("Tỷ lệ quyết định: %s", out["decision"].value_counts(normalize=True).round(3).to_dict())
log.info("Xong sau %.0f giây", time.time() - t0)
