"""Tests for tomorrow's forecast. Made-up data, used only for testing."""
import datetime

import numpy as np
import pandas as pd

from app.page import day_summary, slice_past_day
from data.timeutils import delivery_hours
from features.build import TARGET, feature_names
from models.forecast_tomorrow import forecast_day


def test_forecast_covers_the_day_and_ignores_its_price():
    idx = pd.date_range("2025-01-01 23:00", periods=40 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    feats = pd.DataFrame(rng.normal(100, 20, (len(idx), len(feature_names()))), columns=feature_names(), index=idx)
    feats["delivery_day"] = np.repeat(pd.date_range("2025-01-02", periods=40), 24)
    feats[TARGET] = feats["price_lag_1d"]
    day = feats["delivery_day"].max()
    known = forecast_day(feats, day)
    hidden = feats.copy()
    hidden.loc[hidden["delivery_day"] == day, TARGET] = np.nan      # the normal case: no result yet
    blind = forecast_day(hidden, day)
    assert len(blind) == 24 and blind["forecast"].notna().all()
    assert blind["forecast"].equals(known["forecast"])
    assert blind["actual"].isna().all()


def _fake_past(day_str: str, actual=100.0, lgbm=95.0, naive=110.0) -> pd.DataFrame:
    d = pd.Timestamp(day_str)
    idx = delivery_hours(d, d)
    return pd.DataFrame({
        "lightgbm": lgbm,
        "naive_yesterday": naive,
        "price_gbp_mwh": actual,
        "delivery_day": d,
    }, index=idx)


def test_past_day_summary_missing_actuals_and_clock_changes():
    normal = slice_past_day(_fake_past("2026-06-15"), datetime.date(2026, 6, 15))
    assert len(normal) == 24 and "Hour (UK)" not in normal.columns
    assert normal["Miss"].iloc[0] == 5.0
    model_mae, naive_mae, verdict = day_summary(normal)
    assert model_mae == 5.0 and naive_mae == 10.0 and "LightGBM was closer" in verdict

    missing = slice_past_day(_fake_past("2026-12-12", actual=np.nan), datetime.date(2026, 12, 12))
    assert len(missing) == 24 and missing["LightGBM forecast"].notna().all()
    assert day_summary(missing) is None

    spring = slice_past_day(_fake_past("2026-03-29"), datetime.date(2026, 3, 29))
    assert len(spring) == 23

    autumn = slice_past_day(_fake_past("2026-10-25"), datetime.date(2026, 10, 25))
    assert len(autumn) == 25 and autumn["Hour (UK)"].nunique() == 25
    assert "01:00 BST" in set(autumn["Hour (UK)"]) and "01:00 GMT" in set(autumn["Hour (UK)"])
