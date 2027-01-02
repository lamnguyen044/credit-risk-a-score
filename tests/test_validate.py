"""validate_application phải chặn dữ liệu sai và cho qua dữ liệu đúng."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit.validate import validate_application, validate_features


def good_app():
    return pd.DataFrame({"SK_ID_CURR": [1, 2, 3],
                         "AMT_INCOME_TOTAL": [100000.0, 150000.0, 90000.0],
                         "AMT_CREDIT": [500000.0, 300000.0, 200000.0]})


def test_good_data_passes():
    assert validate_application(good_app())


def test_negative_income():
    app = good_app()
    app.loc[1, "AMT_INCOME_TOTAL"] = -5
    with pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        validate_application(app)


def test_missing_income():
    app = good_app()
    app.loc[0, "AMT_INCOME_TOTAL"] = None
    with pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        validate_application(app)


def test_duplicate_id():
    app = good_app()
    app.loc[2, "SK_ID_CURR"] = 1
    with pytest.raises(ValueError, match="Trùng SK_ID_CURR"):
        validate_application(app)


def test_missing_feature_column():
    X = pd.DataFrame({"A": [1.0] * 200})
    with pytest.raises(ValueError, match="Thiếu"):
        validate_features(X, ["A", "B"])


def test_empty_feature_column():
    X = pd.DataFrame({"A": [1.0] * 200, "B": [None] * 200})
    with pytest.raises(ValueError, match="rỗng"):
        validate_features(X, ["A", "B"])
