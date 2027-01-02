"""Parity test: điểm do pipeline batch tính từ dữ liệu thô phải bằng điểm tính theo đường notebook.

Chuẩn bị (xem scripts/make_parity_ref.py):
    python scripts/make_parity_ref.py
    python scripts/score_batch.py --run-date parity --input tests/parity_input.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_parity_with_notebook():
    ref = pd.read_parquet(ROOT / "tests" / "ref_scores.parquet")
    new = pd.read_parquet(ROOT / "output" / "scores_parity.parquet")
    m = ref.merge(new, on="SK_ID_CURR", suffixes=("_ref", "_new"))
    assert len(m) == len(ref), "Thiếu hồ sơ"
    assert np.allclose(m["pd_ref"], m["pd_new"], atol=1e-6), \
        f"PD lệch tối đa {np.abs(m['pd_ref'] - m['pd_new']).max()}"
    assert (m["score_ref"] == m["score_new"]).all(), "Điểm lệch"
