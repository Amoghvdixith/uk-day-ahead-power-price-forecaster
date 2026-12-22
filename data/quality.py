"""Data-quality checks. FAIL = a real error, stop. WARN = known gap, read and decide."""
import pandas as pd

from data.timeutils import MARKET, cutoff_utc

# Wide sanity limits: they catch unit errors, not unusual markets.
LIMITS = {"price_gbp_mwh": (-600, 6000), "demand_fc_mw": (8_000, 65_000), "wind_fc_mw": (0, 40_000),
          "temp_fc_c": (-20, 42), "wind100_fc_kmh": (0, 200), "solar_fc_wm2": (0, 1100)}


def check(df: pd.DataFrame, weather_from: pd.Timestamp) -> pd.DataFrame:
    out = []

    def add(name, ok, detail, level="FAIL"):
        out.append({"check": name, "result": "PASS" if ok else level, "detail": detail})

    full = pd.date_range(df.index[0], df.index[-1], freq="h")
    add("one row per hour, in order", df.index.equals(full), f"{len(df):,} rows")

    n = df.groupby("delivery_day").size()
    days = pd.DatetimeIndex(n.index)
    expected = ((days + pd.Timedelta(days=1)).tz_localize(MARKET) - days.tz_localize(MARKET)) / pd.Timedelta(hours=1)
    odd = n[n != 24]
    add("hours per delivery day (23/24/25)", (n.to_numpy() == expected.to_numpy()).all(),
        f"{(odd == 23).sum()} days of 23h, {(odd == 25).sum()} days of 25h")

    for col, (lo, hi) in LIMITS.items():
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        add(f"{col} within {lo}..{hi}", bad == 0,
            f"{bad} outside; min {df[col].min():.1f}, max {df[col].max():.1f}")

    cut = pd.Series(cutoff_utc(pd.DatetimeIndex(df["delivery_day"])), index=df.index)
    for col in ["demand_fc_published", "wind_fc_published"]:
        late = int((df[col] > cut).sum())
        age = ((cut - df[col]).dt.total_seconds() / 3600).max()
        add(f"{col} before cutoff", late == 0, f"{late} late; oldest version used was {age:.1f}h old at cutoff")

    for col in LIMITS:
        part = df[df["delivery_day"] >= weather_from] if col in ("temp_fc_c", "wind100_fc_kmh", "solar_fc_wm2") else df
        gap = part[col].isna()
        listed = ", ".join(f"{d:%Y-%m-%d}" for d in part.loc[gap, "delivery_day"].unique()[:8])
        add(f"{col} missing", not gap.any(), f"{gap.sum()} hours ({gap.mean():.2%})" + (f": {listed}" if listed else ""), "WARN")
    return pd.DataFrame(out)
