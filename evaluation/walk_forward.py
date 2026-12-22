"""Walk-forward (rolling-origin) testing. No shuffling, no k-fold.

For each delivery day D: train on days up to D-1, forecast all hours of D, move on.
Prices of D-1 are allowed: they were set in the auction on D-2.
"""
import os

import pandas as pd
from joblib import Parallel, delayed

JOBS = max(1, (os.cpu_count() or 2) // 2)   # use half the processor, so the PC stays usable


def _one_block(make_model, feats, first, last, train_days):
    day = feats["delivery_day"]
    past = day < first
    if train_days:
        past &= day >= first - pd.Timedelta(days=train_days)
    train, block = feats[past], feats[day.between(first, last)]
    if train.empty or train["delivery_day"].max() >= block["delivery_day"].min():
        raise ValueError(f"Bad training window for {first:%Y-%m-%d}")
    return make_model().fit(train).predict(block)


def walk_forward(make_model, feats: pd.DataFrame, first_day, last_day,
                 train_days: int | None = None, refit_every: int = 1, jobs: int = JOBS) -> pd.Series:
    """Out-of-sample forecasts for first_day..last_day.

    make_model    a function returning a new, untrained model
    train_days    length of the training window (None = all history)
    refit_every   1 = retrain daily. 7 = retrain weekly, using a model up to 6 days old
    """
    first, last = pd.Timestamp(first_day), pd.Timestamp(last_day)
    starts = pd.date_range(first, last, freq=f"{refit_every}D")
    step = pd.Timedelta(days=refit_every - 1)
    parts = Parallel(n_jobs=jobs)(
        delayed(_one_block)(make_model, feats, s, min(s + step, last), train_days) for s in starts)
    return pd.concat(parts)
