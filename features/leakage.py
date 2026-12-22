"""Automatic look-ahead check.

Idea: for a delivery day D, replace everything we could NOT know at the cutoff with
random nonsense, then rebuild the features. If any feature for D changes, it was
looking at the future.

What it cannot catch: a wrong timestamp at the source, such as real weather stored as
if it were a forecast. The data module covers that by filtering on publication time and
by requesting only forecasts made two days ahead.
"""
import numpy as np
import pandas as pd

from data.timeutils import cutoff_utc
from settings import CFG

FORECASTS = ["demand_fc_mw", "wind_fc_mw", "temp_fc_c", "wind100_fc_kmh", "solar_fc_wm2"]


def hide_future(df: pd.DataFrame, day: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    """Copy of df with everything unknown at the cutoff for `day` replaced by noise."""
    out = df.copy()

    def scramble(mask, col):
        out.loc[mask, col] = rng.uniform(1e6, 2e6, int(mask.sum()))

    scramble(df["delivery_day"] >= day, "price_gbp_mwh")    # D's auction has not happened yet
    for col in FORECASTS:
        scramble(df["delivery_day"] > day, col)             # later days: versions we don't have yet
    cutoff = cutoff_utc(pd.DatetimeIndex([day]))[0]
    for name in ("demand_fc", "wind_fc"):                   # anything published too late, whatever the day
        scramble(df[f"{name}_published"] > cutoff, f"{name}_mw")
    return out


def find_leaks(make_features, df: pd.DataFrame, days) -> dict[str, list[pd.Timestamp]]:
    """Return {feature: [days where it used future data]}. An empty dict means no leak found."""
    rng = np.random.default_rng(CFG["seed"])
    leaks: dict[str, list] = {}
    for day in days:
        near = df["delivery_day"].between(day - pd.Timedelta(days=21), day + pd.Timedelta(days=8))
        part = df[near]
        row = part["delivery_day"] == day
        honest = make_features(part)[row].drop(columns=["price_gbp_mwh", "delivery_day"], errors="ignore")
        hidden = make_features(hide_future(part, day, rng))[row]
        for col in honest:
            if not honest[col].equals(hidden[col]):
                leaks.setdefault(col, []).append(day)
    return leaks


def sample_days(df: pd.DataFrame, n_random: int = 30) -> list[pd.Timestamp]:
    """Every clock-change day and the day after it, the latest day, and some random days."""
    days = pd.DatetimeIndex(df["delivery_day"].unique())
    usable = days[days >= days[0] + pd.Timedelta(days=21)]
    size = df.groupby("delivery_day").size()
    odd = pd.DatetimeIndex(size[size != 24].index)
    picks = np.random.default_rng(CFG["seed"]).choice(usable, n_random, replace=False)
    chosen = pd.DatetimeIndex(picks).union(odd).union(odd + pd.Timedelta(days=1)).union(days[-1:])
    return [d for d in chosen if d in usable]
