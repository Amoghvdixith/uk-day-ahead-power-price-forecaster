"""Tests for tomorrow's forecast. Made-up data, used only for testing."""
import numpy as np
import pandas as pd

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
