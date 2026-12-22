"""National demand and wind forecasts from Elexon, exactly as known before the auction.

Elexon republishes these forecasts many times a day. For each delivery hour we keep
only the LAST version published by the cutoff (09:30 UK time the day before).
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data.timeutils import cutoff_utc, delivery_day, settlement_to_utc
from data.web import get, save
from settings import CACHE, CFG

VALUE = {"NDF": "demand", "WINDFOR": "generation"}


def latest_before_cutoff(df: pd.DataFrame) -> pd.DataFrame:
    """df has ts, published, value. Keep the newest version allowed for each ts."""
    days = delivery_day(pd.DatetimeIndex(df["ts"]))
    allowed = df["published"].to_numpy() <= cutoff_utc(days).to_numpy()
    return (df[allowed].sort_values("published", kind="stable")
            .drop_duplicates("ts", keep="last").set_index("ts").sort_index())


def _download_month(dataset: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    start = cutoff_utc(days[:1])[0] - pd.Timedelta(days=2)
    end = cutoff_utc(days[-1:])[0]
    rows = get(f"{CFG['sources']['elexon_api']}/datasets/{dataset}/stream",
               {"publishDateTimeFrom": f"{start:%Y-%m-%dT%H:%MZ}",
                "publishDateTimeTo": f"{end:%Y-%m-%dT%H:%MZ}"}).json()
    if not rows:
        raise RuntimeError(f"Elexon returned no {dataset} data for {days[0]:%Y-%m}")
    raw = pd.DataFrame(rows)
    df = pd.DataFrame({"ts": pd.to_datetime(raw["startTime"], utc=True),
                       "published": pd.to_datetime(raw["publishTime"], utc=True),
                       "value": pd.to_numeric(raw[VALUE[dataset]], errors="coerce")})
    if "settlementPeriod" in raw:  # cross-check our own clock-change handling
        bad = settlement_to_utc(raw["settlementDate"], raw["settlementPeriod"]) != pd.DatetimeIndex(df["ts"])
        if bad.any():
            raise RuntimeError(f"{bad.sum()} {dataset} settlement periods do not match their UTC time")
    out = latest_before_cutoff(df.dropna())
    return out[delivery_day(out.index).isin(days)]


def load(dataset: str, days: pd.DatetimeIndex, now: pd.Timestamp) -> pd.DataFrame:
    """Return value + published, indexed by UTC start time. Finished months come from cache."""
    def month(group):
        name, d = group
        path = CACHE / dataset.lower() / f"{name}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        df = _download_month(dataset, d)
        month_end = (d[-1] + pd.offsets.MonthEnd(0)).normalize()
        if d[-1] == month_end and now > cutoff_utc(d[-1:])[0] + pd.Timedelta(days=1):
            save(df, path)
        return df

    groups = [(str(p), days[days.to_period("M") == p]) for p in days.to_period("M").unique()]
    with ThreadPoolExecutor(4) as pool:   # polite: at most four requests at once
        return pd.concat(pool.map(month, groups)).sort_index()
