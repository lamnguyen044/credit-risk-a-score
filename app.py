"""A-Score API: chấm điểm real-time cho 1 hồ sơ.

Chạy (ở thư mục gốc project):
    PowerShell : $env:API_KEY="demo-key"; uvicorn app:app --port 8000
    bash       : API_KEY=demo-key uvicorn app:app --port 8000
Tài liệu tự động: http://localhost:8000/docs
"""
import json
import logging
import os
import sqlite3
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from credit.online import build_features_online
from credit.scoring import prepare_X, to_score, to_band, to_decision

API_KEY = os.environ["API_KEY"]          # không viết cứng trong code

(ROOT / "logs").mkdir(exist_ok=True)
log = logging.getLogger("a_score")
log.setLevel(logging.INFO)
if not log.handlers:
    h = logging.FileHandler(ROOT / "logs" / "api.log", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)

STATE = {}


@asynccontextmanager
async def lifespan(app):
    # Nạp mô hình, danh sách biến và kết nối DB một lần lúc khởi động
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mv = mlflow.MlflowClient().get_model_version_by_alias("a_score", "champion")
    STATE["version"] = str(mv.version)
    STATE["model"] = mlflow.sklearn.load_model("models:/a_score@champion")
    STATE["features"] = json.load(open(ROOT / "features" / "selected.json"))
    STATE["schema"] = json.load(open(ROOT / "features" / "online_schema.json"))
    STATE["db"] = sqlite3.connect(ROOT / "models" / "online_features.db", check_same_thread=False)
    log.info("startup model_version=%s n_features=%d", STATE["version"], len(STATE["features"]))
    yield
    STATE["db"].close()
    STATE.clear()


app = FastAPI(title="A-Score API", version="1.0", lifespan=lifespan)


class ScoreRequest(BaseModel):
    customer_id: int
    application: dict[str, float | int | str | None]


class ScoreResponse(BaseModel):
    request_id: str
    pd: float
    score: int
    band: str
    decision: str
    model_version: str


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, x_api_key: str = Header()):
    rid = str(uuid.uuid4())
    if x_api_key != API_KEY:
        raise HTTPException(401, "Sai API key")
    if "model" not in STATE:
        raise HTTPException(503, "API đang khởi động")

    app_data = req.application
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
        v = app_data.get(c)
        if not isinstance(v, (int, float)) or v <= 0:
            log.info("rid=%s status=422 reason=%s<=0", rid, c)
            raise HTTPException(422, f"{c} phải là số > 0")

    try:
        X = build_features_online(STATE["db"], req.customer_id, app_data, STATE["schema"])
    except ValueError as e:
        log.info("rid=%s status=422 reason=%s", rid, e)
        raise HTTPException(422, str(e))

    p = float(STATE["model"].predict_proba(prepare_X(X, STATE["features"]))[:, 1][0])
    s = int(to_score(p))
    band = str(to_band([s])[0])
    decision = str(to_decision([s])[0])

    # Log chỉ có request_id, kết quả và version: không có thông tin cá nhân
    log.info("rid=%s pd=%.4f score=%d band=%s decision=%s v=%s",
             rid, p, s, band, decision, STATE["version"])
    return ScoreResponse(request_id=rid, pd=round(p, 6), score=s, band=band,
                         decision=decision, model_version=STATE["version"])


@app.get("/health")
def health():
    ok = "model" in STATE
    return {"status": "ok" if ok else "loading", "model_version": STATE.get("version")}


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Latency-ms"] = f"{ms:.1f}"
    log.info("path=%s status=%s latency_ms=%.1f", request.url.path, response.status_code, ms)
    return response
