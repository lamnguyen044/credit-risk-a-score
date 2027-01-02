"""Tính feature cho 1 hồ sơ lúc có request (API Buổi 7).

- Feature lịch sử: đọc 1 dòng đã tính sẵn trong online store (SQLite), trả lại đúng kiểu dữ liệu như batch.
- Feature từ đơn vay: tính lúc request bằng chính build_features() của batch -> không bị training–serving skew.
"""
import numpy as np
import pandas as pd

from credit.features import build_features


def application_frame(customer_id, application, schema):
    """dict các trường thô của hồ sơ -> DataFrame 1 dòng, đúng kiểu như đọc từ application_test.csv.
    Trường không gửi lên được coi là missing. Lỗi dữ liệu -> ValueError (API trả 422)."""
    row = {}
    for c, dtype in schema["application"].items():
        if c == "SK_ID_CURR":
            row[c] = int(customer_id)
            continue
        v = application.get(c)
        if dtype.startswith(("float", "int")):
            if v is None or v == "":
                if dtype.startswith("int"):
                    raise ValueError(f"Thiếu trường bắt buộc {c}")
                v = np.nan
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"Trường {c} phải là số, nhận được {v!r}")
        row[c] = v

    # Tạo từng cột với đúng kiểu ngay từ đầu (nhanh hơn tạo xong rồi ép kiểu)
    cols = {}
    for c, dtype in schema["application"].items():
        if dtype.startswith(("float", "int")):
            cols[c] = np.array([row[c]], dtype=dtype)
        else:
            cols[c] = pd.array([row[c]], dtype=dtype)
    return pd.DataFrame(cols)


def read_history(con, customer_id, schema):
    """1 dòng lịch sử của khách từ online store; khách mới -> bảng rỗng (merge ra NaN như batch)."""
    cur = con.execute("SELECT * FROM history WHERE SK_ID_CURR = ?", [int(customer_id)])
    names = [d[0] for d in cur.description]
    row = cur.fetchone()
    if row is None:
        hist = pd.DataFrame({c: pd.Series(dtype="float64") for c in schema["history"]})
        hist["SK_ID_CURR"] = hist["SK_ID_CURR"].astype("int64")
        return hist
    # SQLite trả REAL/INTEGER và NULL -> None; đưa về float64 (None -> NaN) rồi về đúng kiểu lúc batch
    vals = np.array(row, dtype="float64")
    return pd.DataFrame({c: vals[i:i + 1].astype(schema["history"][c]) for i, c in enumerate(names)})


def build_features_online(con, customer_id, application, schema):
    app = application_frame(customer_id, application, schema)
    hist = read_history(con, customer_id, schema)
    return build_features(app, hist)
