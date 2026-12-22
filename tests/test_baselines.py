"""Tests for the metrics and the naive models."""
import pandas as pd
import pytest

from evaluation.metrics import mae, mase_scale, rmse, score_table
from models.naive import naive_last_week, naive_yesterday

NAN = float("nan")


def test_mae_and_rmse_by_hand():
    assert mae([10, 20, 30], [12, 20, 26]) == pytest.approx(2)
    assert rmse([10, 20, 30], [12, 20, 26]) == pytest.approx((20 / 3) ** 0.5)


def test_naive_models_and_their_fallbacks():
    rows = pd.DataFrame({"price_lag_1d": [1.0, NAN, 3.0], "price_lag_2d": [10.0, 20.0, 30.0],
                         "price_lag_7d": [70.0, 71.0, NAN]})
    assert naive_yesterday().fit(rows).predict(rows).tolist() == [1, 20, 3]
    assert naive_last_week().predict(rows).tolist() == [70, 71, 3]


def test_models_are_scored_on_the_same_hours():
    actual = pd.Series([10.0, 10.0, NAN, 10.0])
    f = pd.DataFrame({"naive_yesterday": [12.0, 14.0, 0.0, 99.0], "other": [11.0, 11.0, 0.0, NAN]})
    t = score_table(actual, f, scale=6)
    assert (t["hours"] == 2).all()
    assert t.loc["naive_yesterday", "MAE"] == 3 and t.loc["naive_yesterday", "MASE"] == 0.5
    assert t.loc["other", "MAE vs naive"] == pytest.approx(1 / 3)
    assert t.index[0] == "other"


def test_mase_scale_ignores_the_test_period():
    days = pd.date_range("2025-12-20", "2025-12-27")
    f = pd.DataFrame({"delivery_day": days, "price_gbp_mwh": 5.0, "price_lag_1d": 3.0})
    f.loc[f["delivery_day"] >= "2025-12-24", "price_gbp_mwh"] = 1000.0
    assert mase_scale(f) == 2
