"""Tạo online feature store (SQLite) cho API chấm điểm real-time.

Feature lịch sử (bureau, previous, installments, POS, thẻ) được tính sẵn bằng đúng các hàm của
m1 / batch rồi ghi vào models/online_features.db, bảng history, index theo SK_ID_CURR.
Batch job hằng ngày chạy lại script này để cập nhật.

Kèm theo features/online_schema.json: kiểu dữ liệu của từng cột (lịch sử và application),
để API khôi phục đúng kiểu như lúc batch -> điểm API khớp điểm batch.

    python scripts/build_online_store.py        (~2 phút)
"""
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from credit.features import read_table, history_features

t0 = time.time()
FEAT = json.load(open("features/selected.json"))
hist = history_features("data", keep=FEAT)

# Chỉ lưu các cột mô hình cần, cộng các cột combine() dùng để tạo cờ HAS_* và 3 tỷ lệ
need = set(FEAT) | {"BUR_CNT", "BB_MONTH_CNT", "INS_CNT", "PREV_CNT", "POS_MONTH_CNT", "CC_MONTH_CNT",
                    "CC6M_BELOW_MIN_RATE", "INS_INST_MAX", "PREV_AMT_ANNUITY_MEAN", "PREV_AMT_CREDIT_MEAN"}
cols = ["SK_ID_CURR"] + [c for c in hist.columns if c in need]
hist = hist[cols]

app = read_table("data", "application_test")
schema = {"history": {c: str(t) for c, t in hist.dtypes.items()},
          "application": {c: str(t) for c, t in app.dtypes.items()}}
json.dump(schema, open("features/online_schema.json", "w"), indent=1)

db = Path("models/online_features.db")
db.unlink(missing_ok=True)
with sqlite3.connect(db) as con:
    hist.to_sql("history", con, index=False, chunksize=20000)
    con.execute("CREATE UNIQUE INDEX ix_id ON history(SK_ID_CURR)")

print(f"{len(hist)} khách x {len(cols) - 1} cột trong {db} "
      f"({db.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} giây)")
