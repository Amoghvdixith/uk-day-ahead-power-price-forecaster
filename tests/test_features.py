"""Offline tests for the features and the leakage check. Made-up data, used only for testing."""
import numpy as np
import pandas as pd
import pytest

from data import calendar_gb
from data.timeutils import cutoff_utc, delivery_hours
from features.build import FEATURES, by_day_and_hour, feature_names, make_features
from features.leakage import find_leaks, sample_days

AUTUMN, SPRING = pd.Timestamp("2025-10-26"), pd.Timestamp("2025-03-30")


@pytest.fixture(scope="module")
def table():
    idx = delivery_hours("2025-02-01", "2025-11-30")
    rng = np.random.default_rng(0)
    df = calendar_gb.build(idx)
    for col in ["price_gbp_mwh", "demand_fc_mw", "wind_fc_mw", "temp_fc_c", "wind100_fc_kmh", "solar_fc_wm2"]:
        df[col] = rng.normal(100, 10, len(idx))
    for name in ("demand_fc", "wind_fc"):
        df[f"{name}_published"] = cutoff_utc(pd.DatetimeIndex(df["delivery_day"]))
    return df


def day_rows(df, day):
    return df[df["delivery_day"] == pd.Timestamp(day)]


def test_our_features_do_not_leak(table):
    assert find_leaks(make_features, table, sample_days(table, 10)) == {}


def test_check_catches_leaky_features(table):
    """Features people often write by mistake. The check must catch each one."""
    def leaky(df):
        p = df["price_gbp_mwh"]
        return pd.DataFrame({
            "rolling_24h": p.shift(1).rolling(24).mean(),    # rolls into D itself
            "day_mean": df.groupby("delivery_day")["price_gbp_mwh"].transform("mean"),
            "tomorrow_wind": df["wind_fc_mw"].shift(-24),
            "safe": p.shift(48),
        }, index=df.index)
    assert set(find_leaks(leaky, table, [pd.Timestamp("2025-06-10")])) == {"rolling_24h", "day_mean", "tomorrow_wind"}


def test_simple_24h_lag_leaks_only_on_the_25_hour_day(table):
    def lag24(df):
        return pd.DataFrame({"lag": df["price_gbp_mwh"].shift(24)})
    assert find_leaks(lag24, table, [pd.Timestamp("2025-06-10"), SPRING, AUTUMN]) == {"lag": [AUTUMN]}


def test_check_catches_late_published_forecast(table):
    late = table.copy()
    day = pd.Timestamp("2025-06-10")
    late.loc[late["delivery_day"] == day, "wind_fc_published"] += pd.Timedelta(hours=7)
    assert "wind_fc_mw" in find_leaks(make_features, late, [day])


def test_lags_match_a_hand_lookup(table):
    f = make_features(table)
    for k in (1, 2, 7):
        want = day_rows(table, pd.Timestamp("2025-06-10") - pd.Timedelta(days=k))["price_gbp_mwh"].to_numpy()
        assert np.array_equal(day_rows(f, "2025-06-10")[f"price_lag_{k}d"], want)


def test_daily_statistics_use_the_day_before(table):
    f, before = make_features(table), day_rows(table, "2025-06-09")["price_gbp_mwh"]
    row = day_rows(f, "2025-06-10").iloc[0]
    assert row["price_d1_mean"] == pytest.approx(before.mean())
    assert row["price_d1_spread"] == pytest.approx(before.max() - before.min())
    assert row["price_d1_last"] == before.iloc[-1]


def test_clock_change_days_fit_24_hours(table):
    t = by_day_and_hour(table, "price_gbp_mwh")
    autumn, spring = day_rows(table, AUTUMN), day_rows(table, SPRING)
    assert t.loc[AUTUMN, 1] == pytest.approx(autumn.loc[autumn["hour_local"] == 1, "price_gbp_mwh"].mean())
    two = spring[spring["hour_local"].isin([0, 2])]["price_gbp_mwh"]
    assert t.loc[SPRING, 1] == pytest.approx(two.mean())
    f = make_features(table)
    assert day_rows(f, AUTUMN)["price_lag_1d"].notna().all() and len(day_rows(f, AUTUMN)) == 25


def test_missing_price_day_stays_missing(table):
    gap = table.copy()
    gap.loc[gap["delivery_day"] == "2025-06-09", "price_gbp_mwh"] = np.nan
    f = day_rows(make_features(gap), "2025-06-10")
    assert f["price_lag_1d"].isna().all() and f["price_d1_mean"].isna().all()
    assert f["price_mean_7d"].notna().all()           # six good days are enough


def test_feature_list_is_complete(table):
    assert list(make_features(table).columns) == ["delivery_day", "price_gbp_mwh", *FEATURES]
    assert len(feature_names("price", "forecast", "weather", "calendar")) == len(FEATURES)
