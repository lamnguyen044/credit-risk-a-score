"""Đo độ trễ API với 200 request liên tiếp (API phải đang chạy).

    python scripts/latency_test.py                                   # http://localhost:8000
    python scripts/latency_test.py --url https://<app>.onrender.com --key <API_KEY>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--key", default="demo-key")
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
rows = pd.read_csv(ROOT / "data" / "application_test.csv", nrows=args.n)
H = {"x-api-key": args.key}

print(requests.get(f"{args.url}/health").json())

lat, server = [], []
for _, row in rows.iterrows():
    body = {"customer_id": int(row["SK_ID_CURR"]),
            "application": json.loads(row.drop("SK_ID_CURR").to_json())}
    t0 = time.perf_counter()
    r = requests.post(f"{args.url}/score", json=body, headers=H)
    lat.append((time.perf_counter() - t0) * 1000)
    server.append(float(r.headers["X-Latency-ms"]))
    if r.status_code != 200:
        print("Lỗi", r.status_code, r.text)

print(f"Ví dụ kết quả: {r.json()}")
for name, x in [("phía client", lat), ("phía server (X-Latency-ms)", server)]:
    print(f"{name:28s} p50 = {np.percentile(x, 50):6.1f} ms | p95 = {np.percentile(x, 95):6.1f} ms"
          f" | p99 = {np.percentile(x, 99):6.1f} ms")
