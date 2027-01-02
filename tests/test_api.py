"""Test API /score và /health bằng TestClient (không cần chạy uvicorn).

Cần có: mlflow.db (scripts/register_model.py), models/online_features.db (scripts/build_online_store.py)
và một file batch output/scores_<ngày>.parquet (scripts/score_batch.py) cho parity test.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["API_KEY"] = "test-key"
os.chdir(ROOT)

from fastapi.testclient import TestClient
import app as api

H = {"x-api-key": "test-key"}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:      # "with" để chạy lifespan (nạp mô hình)
        yield c


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(ROOT / "data" / "application_test.csv").sample(200, random_state=1)


def body(row):
    # to_json rồi json.loads: đổi kiểu numpy và NaN sang JSON hợp lệ
    return {"customer_id": int(row["SK_ID_CURR"]),
            "application": json.loads(row.drop("SK_ID_CURR").to_json())}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_ok(client, sample):
    r = client.post("/score", json=body(sample.iloc[0]), headers=H)
    assert r.status_code == 200
    res = r.json()
    assert 0 < res["pd"] < 1
    assert res["decision"] in ["approve", "manual_review", "reject"]
    assert "X-Latency-ms" in r.headers


def test_wrong_api_key(client, sample):
    r = client.post("/score", json=body(sample.iloc[0]), headers={"x-api-key": "sai"})
    assert r.status_code == 401


def test_negative_income(client, sample):
    b = body(sample.iloc[0])
    b["application"]["AMT_INCOME_TOTAL"] = -100
    r = client.post("/score", json=b, headers=H)
    assert r.status_code == 422


def test_text_in_number_field(client, sample):
    b = body(sample.iloc[0])
    b["application"]["EXT_SOURCE_2"] = "abc"
    r = client.post("/score", json=b, headers=H)
    assert r.status_code == 422


def test_new_customer_without_history(client, sample):
    b = body(sample.iloc[0])
    b["customer_id"] = 999999999                     # không có trong online store
    r = client.post("/score", json=b, headers=H)
    assert r.status_code == 200


def test_parity_with_batch(client, sample):
    files = [f for f in sorted((ROOT / "output").glob("scores_*.parquet")) if "parity" not in f.name]
    if not files:
        pytest.skip("Chưa có output batch: chạy scripts/score_batch.py trước")
    batch = pd.read_parquet(files[-1]).set_index("SK_ID_CURR")

    diffs = []
    for _, row in sample.iterrows():
        res = client.post("/score", json=body(row), headers=H).json()
        ref = batch.loc[int(row["SK_ID_CURR"])]
        diffs.append(abs(res["pd"] - ref["pd"]))
        assert res["score"] == ref["score"], f"Điểm lệch ở SK_ID_CURR {row['SK_ID_CURR']}"
    # API làm tròn PD đến 6 chữ số nên lệch < 1e-6 là khớp
    assert max(diffs) < 1e-6, f"PD lệch tối đa {max(diffs)}"
