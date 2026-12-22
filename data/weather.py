"""Weather FORECASTS from Open-Meteo's archive of previous model runs.

We ask for "previous_day2": the forecast made two days before each hour. Even for the
last hour of tomorrow it already existed last night, so it is safe before the auction.
("previous_day1" would leak, because part of it is made after the auction closes.)
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data.timeutils import delivery_hours
from data.web import get, save
from settings import CACHE, CFG

LEAD = "_previous_day2"


def weighted_mean(values: pd.DataFrame, weights) -> pd.Series:
    """Weighted mean over places. Missing if any place is missing, so the mix never changes."""
    w = pd.Series(list(weights), index=values.columns, dtype=float)
    return values.mul(w / w.sum(), axis=1).sum(axis=1, skipna=False)


def _download(spec: dict, hours: pd.DatetimeIndex) -> pd.Series:
    points = spec["points"]
    variable = spec["variable"] + LEAD
    reply = get(CFG["sources"]["weather_api"], {
        "latitude": ",".join(str(p[1]) for p in points),
        "longitude": ",".join(str(p[2]) for p in points),
        "start_date": f"{hours[0]:%Y-%m-%d}",
        "end_date": f"{hours[-1] + pd.Timedelta(hours=1):%Y-%m-%d}",
        "hourly": variable}).json()
    frames = [pd.Series(p["hourly"][variable], dtype=float,
                        index=pd.to_datetime(p["hourly"]["time"], utc=True)) for p in reply]
    s = weighted_mean(pd.concat(frames, axis=1, keys=[p[0] for p in points]), [p[3] for p in points])
    if spec["variable"] == "shortwave_radiation":
        # Radiation is the average of the PRECEDING hour, so 13:00 describes 12:00-13:00.
        s.index = s.index - pd.Timedelta(hours=1)
    return s.reindex(hours)


def load(days: pd.DatetimeIndex, now: pd.Timestamp) -> pd.DataFrame:
    days = days[days >= pd.Timestamp(CFG["dates"]["weather_first_delivery_day"])]

    def month(period):
        path = CACHE / "weather" / f"{period}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        d = days[days.to_period("M") == period]
        hours = delivery_hours(d[0], d[-1])
        df = pd.DataFrame({name: _download(spec, hours) for name, spec in CFG["weather"].items()})
        month_end = period.to_timestamp(how="end").normalize()
        if d[-1] == month_end and now > hours[-1] and df.notna().all(axis=None):
            save(df, path)
        return df

    with ThreadPoolExecutor(3) as pool:   # polite: at most three requests at once
        return pd.concat(pool.map(month, days.to_period("M").unique())).sort_index()
