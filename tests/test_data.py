"""Offline tests for the data module (no internet needed). Run: python -m pytest"""
import pandas as pd
import pytest

from data import calendar_gb, prices, quality, weather
from data.elexon import latest_before_cutoff
from data.load import fill_short_gaps, half_hours_to_hours
from data.timeutils import cutoff_utc, delivery_day, delivery_hours, settlement_to_utc


def utc(*times):
    return pd.DatetimeIndex(list(times), tz="UTC")


@pytest.mark.parametrize("day,hours", [("2025-03-30", 23), ("2025-06-10", 24), ("2025-10-26", 25)])
def test_delivery_day_length(day, hours):
    idx = delivery_hours(day, day)
    assert len(idx) == hours
    assert (delivery_day(idx) == pd.Timestamp(day)).all()


def test_delivery_day_starts_at_2300_uk():
    assert delivery_hours("2025-01-10", "2025-01-10")[0] == pd.Timestamp("2025-01-09 23:00", tz="UTC")
    assert delivery_hours("2025-06-10", "2025-06-10")[0] == pd.Timestamp("2025-06-09 22:00", tz="UTC")


@pytest.mark.parametrize("day,last_period", [("2025-03-30", 46), ("2025-06-10", 48), ("2025-10-26", 50)])
def test_settlement_periods_cover_the_whole_uk_day(day, last_period):
    ts = settlement_to_utc([day] * last_period, range(1, last_period + 1))
    assert (ts[1:] - ts[:-1] == pd.Timedelta(minutes=30)).all()
    next_midnight = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize("Europe/London")
    assert ts[-1] + pd.Timedelta(minutes=30) == next_midnight


def test_cutoff_follows_uk_clock():
    got = cutoff_utc(pd.DatetimeIndex(["2025-01-10", "2025-06-10"]))
    assert list(got) == list(utc("2025-01-09 09:30", "2025-06-09 08:30"))


def test_forecast_published_after_cutoff_is_never_used():
    ts = pd.Timestamp("2025-01-10 12:00", tz="UTC")
    df = pd.DataFrame({"ts": [ts] * 3, "published": utc("2025-01-09 08:45", "2025-01-09 09:30", "2025-01-09 09:31"),
                       "value": [1, 2, 3]})
    assert latest_before_cutoff(df)["value"].tolist() == [2]
    assert latest_before_cutoff(df.iloc[2:]).empty


def test_price_parsing_sorts_and_removes_duplicates():
    raw = pd.DataFrame({"Date": ["2025-01-02", "2025-01-01", "2025-01-01"],
                        "Delivery Period": ["00:00 - 01:00", "23:00 - 00:00", "23:00 - 00:00"], "Price": [3, 1, 2]})
    s = prices.parse(raw)
    assert list(s.index) == list(utc("2025-01-01 23:00", "2025-01-02 00:00"))
    assert s.tolist() == [2, 3]


def test_price_cache_keeps_hours_neso_has_dropped():
    old = pd.Series([1.0, 2.0], index=utc("2020-01-01 00:00", "2020-01-01 01:00"))
    new = pd.Series([9.0, 3.0], index=utc("2020-01-01 01:00", "2020-01-01 02:00"))
    assert prices.merge(old, new).tolist() == [1, 9, 3]


def test_hour_with_one_half_hour_is_dropped():
    idx = utc("2025-01-01 00:00", "2025-01-01 00:30", "2025-01-01 01:00")
    df = pd.DataFrame({"value": [10.0, 20.0, 99.0], "published": idx}, index=idx)
    assert half_hours_to_hours(df)["value"].tolist() == [15]


def test_only_short_gaps_inside_a_day_are_filled():
    nan = float("nan")
    s = pd.Series([1, nan, 3, nan, nan, nan, 7, nan, 5.0])
    day = pd.Series([1] * 8 + [2])
    got = fill_short_gaps(s, day, 2)
    assert got[1] == 2                      # one-hour gap filled
    assert got[3:6].isna().all()            # three-hour gap left alone
    assert pd.isna(got[7])                  # never uses the next day's value


def test_radiation_is_moved_to_the_start_of_its_hour(monkeypatch):
    class Reply:
        def json(self):
            hourly = {"time": ["2025-06-01T11:00", "2025-06-01T12:00", "2025-06-01T13:00"],
                      "shortwave_radiation_previous_day2": [100, 200, 300]}
            return [{"hourly": hourly}]
    monkeypatch.setattr(weather, "get", lambda *a, **k: Reply())
    spec = {"variable": "shortwave_radiation", "points": [["A", 0, 0, 1]]}
    assert weather._download(spec, utc("2025-06-01 11:00", "2025-06-01 12:00")).tolist() == [200, 300]


def test_weather_mean_is_missing_if_a_place_is_missing():
    df = pd.DataFrame({"a": [1.0, None], "b": [3.0, 3.0]})
    got = weather.weighted_mean(df, [1, 3])
    assert got[0] == 2.5 and pd.isna(got[1])


def test_calendar_uses_uk_time_and_one_off_holidays():
    cal = calendar_gb.build(utc("2025-06-02 23:00", "2023-05-08 10:00", "2025-12-25 10:00").sort_values())
    assert cal["hour_local"].tolist() == [11, 0, 10]
    assert cal["is_holiday"].tolist() == [True, False, True]


def test_quality_check_catches_late_forecasts():
    idx = delivery_hours("2025-01-10", "2025-01-11")
    df = calendar_gb.build(idx)
    for col, (lo, hi) in quality.LIMITS.items():
        df[col] = (lo + hi) / 2
    df["demand_fc_published"] = df["wind_fc_published"] = pd.Timestamp("2025-01-09 08:00", tz="UTC")
    day = pd.Timestamp("2025-01-01")
    assert (quality.check(df, day)["result"] == "PASS").all()
    df.loc[idx[0], "wind_fc_published"] = pd.Timestamp("2025-01-09 16:45", tz="UTC")
    bad = quality.check(df, day)
    assert bad.loc[bad["result"] == "FAIL", "check"].tolist() == ["wind_fc_published before cutoff"]
