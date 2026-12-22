"""Naive baselines. Any useful model must beat these.

Every model in this project has the same two methods, so the testing code can treat
them all alike:
    fit(train)      learn from past rows (naive models have nothing to learn)
    predict(rows)   return one price per row
"""
import pandas as pd


class LagModel:
    """Forecast = an earlier price. If it is missing, use the fallback lag instead."""

    def __init__(self, name: str, lag: str, fallback: str):
        self.name, self.lag, self.fallback = name, lag, fallback

    def fit(self, train: pd.DataFrame) -> "LagModel":
        return self

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        return rows[self.lag].fillna(rows[self.fallback]).rename(self.name)


def naive_yesterday() -> LagModel:
    return LagModel("naive_yesterday", "price_lag_1d", fallback="price_lag_2d")


def naive_last_week() -> LagModel:
    return LagModel("naive_last_week", "price_lag_7d", fallback="price_lag_1d")
