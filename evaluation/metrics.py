"""Forecast scores. Lower is better for all of them.

MAE           average size of the error, in GBP/MWh. The main metric.
RMSE          like MAE, but large misses (price spikes) count for more.
MASE          MAE divided by the naive model's MAE over the year BEFORE the test.
MAE vs naive  MAE divided by the naive model's MAE on the SAME test hours.
              Below 1 means the model beat "same hour yesterday" in the test.
"""
import numpy as np
import pandas as pd

from settings import CFG

NAIVE = "naive_yesterday"


def mae(actual, forecast) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))))


def rmse(actual, forecast) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(forecast)) ** 2)))


def test_rows(feats: pd.DataFrame) -> pd.DataFrame:
    e = CFG["evaluation"]
    return feats[feats["delivery_day"].between(e["test_first_day"], e["test_last_day"])]


test_rows.__test__ = False  # stops pytest from mistaking this function for a test


def mase_scale(feats: pd.DataFrame) -> float:
    """Naive MAE over the year before the test, so it never uses test data."""
    end = pd.Timestamp(CFG["evaluation"]["test_first_day"])
    start = end - pd.Timedelta(days=CFG["evaluation"]["mase_scale_days"])
    past = feats[(feats["delivery_day"] >= start) & (feats["delivery_day"] < end)]
    past = past[["price_gbp_mwh", "price_lag_1d"]].dropna()
    return mae(past["price_gbp_mwh"], past["price_lag_1d"])


def score_table(actual: pd.Series, forecasts: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Score every model on exactly the same hours: those where all of them have a value."""
    both = pd.concat([actual.rename("_actual"), forecasts], axis=1).dropna()
    y = both.pop("_actual")
    table = pd.DataFrame({"MAE": {m: mae(y, both[m]) for m in both},
                          "RMSE": {m: rmse(y, both[m]) for m in both}})
    table["MASE"] = table["MAE"] / scale
    if NAIVE in table.index:
        table["MAE vs naive"] = table["MAE"] / table.loc[NAIVE, "MAE"]
    table["hours"] = len(both)
    return table.rename_axis("model").sort_values("MAE")
