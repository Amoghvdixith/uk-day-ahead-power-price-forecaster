"""Tests for the walk-forward engine and the LightGBM model. Made-up data, used only for testing."""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from evaluation.walk_forward import walk_forward
from features.build import TARGET, feature_names
from models.lightgbm_model import LightGBMModel

SMALL = dict(n_estimators=20, num_leaves=7)


@pytest.fixture(scope="module")
def feats():
    days = pd.date_range("2025-01-01", periods=60)
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.normal(100, 20, (60 * 24, len(feature_names()))), columns=feature_names(),
                     index=pd.date_range("2024-12-31 23:00", periods=60 * 24, freq="h", tz="UTC"))
    f["delivery_day"] = np.repeat(days, 24)
    f[TARGET] = 0.7 * f["price_lag_1d"] + 0.3 * f["residual_demand_mw"] + rng.normal(0, 2, len(f))
    return f


class Recorder:
    seen = []

    def fit(self, train):
        self.first, self.last = train["delivery_day"].min(), train["delivery_day"].max()
        return self

    def predict(self, rows):
        Recorder.seen.append((self.first, self.last, rows["delivery_day"].min(), rows["delivery_day"].max()))
        return pd.Series(0.0, index=rows.index)


def test_training_always_stops_the_day_before(feats):
    Recorder.seen = []
    out = walk_forward(Recorder, feats, "2025-02-01", "2025-02-10", train_days=14, refit_every=4, jobs=1)
    assert len(out) == 240 and out.index.is_unique
    assert len(Recorder.seen) == 3
    for first, last, start, end in Recorder.seen:
        assert last == start - pd.Timedelta(days=1) and (last - first).days == 13
    assert Recorder.seen[-1][3] == pd.Timestamp("2025-02-10")


def test_future_prices_cannot_change_a_forecast(feats):
    make = partial(LightGBMModel, **SMALL)
    changed = feats.copy()
    changed.loc[changed["delivery_day"] >= "2025-02-01", TARGET] = 1e6
    a = walk_forward(make, feats, "2025-02-01", "2025-02-01", jobs=1)
    b = walk_forward(make, changed, "2025-02-01", "2025-02-01", jobs=1)
    assert a.equals(b)


def test_same_seed_same_forecast(feats):
    make = partial(LightGBMModel, **SMALL)
    a, b = (walk_forward(make, feats, "2025-02-20", "2025-02-22", jobs=j) for j in (1, 2))
    assert a.equals(b)


def test_missing_target_rows_are_skipped(feats):
    gap = feats.copy()
    gap.loc[gap["delivery_day"] == "2025-01-15", TARGET] = np.nan
    assert LightGBMModel(**SMALL).fit(gap).predict(gap).notna().all()


def test_weather_is_only_used_when_asked():
    assert "temp_fc_c" not in LightGBMModel().features
    assert "temp_fc_c" in LightGBMModel(weather=True).features
