"""Choose LightGBM's settings on the VALIDATION year (the year before the test).

Run from the project folder:   python -m models.tune_lightgbm

It answers three questions: how much history, how big a model, and does weather help?
The test year is removed before anything starts. Copy your choice into config.yaml.
"""
from functools import partial
from itertools import product

import pandas as pd
from joblib import Parallel, delayed

from evaluation.metrics import mae, rmse
from evaluation.walk_forward import JOBS, walk_forward
from features.build import TARGET, load_features
from models.lightgbm_model import LightGBMModel
from settings import CFG, REPORTS

HISTORY = [365, 730, None]     # days of training data (None = everything)
SIZES = {                      # number of trees, how much each one corrects, and leaves per tree
    "small": dict(n_estimators=300, learning_rate=0.05, num_leaves=15),
    "medium": dict(n_estimators=500, learning_rate=0.05, num_leaves=31),
    "large": dict(n_estimators=700, learning_rate=0.05, num_leaves=63),
}


def score(feats, first, last, train_days, size, weather):
    make = partial(LightGBMModel, weather=weather, **SIZES[size])
    f = walk_forward(make, feats, first, last, train_days, refit_every=28, jobs=1)  # monthly refits keep this quick
    y = feats.loc[f.index, TARGET]
    ok = y.notna()
    return {"train_days": train_days or "all", "size": size, "weather": weather,
            "MAE": mae(y[ok], f[ok]), "RMSE": rmse(y[ok], f[ok])}


def main():
    test_start = pd.Timestamp(CFG["evaluation"]["test_first_day"])
    feats = load_features()
    feats = feats[feats["delivery_day"] < test_start]          # the test year is gone from here on
    first, last = test_start - pd.Timedelta(days=365), test_start - pd.Timedelta(days=1)

    rows = Parallel(n_jobs=JOBS)(delayed(score)(feats, first, last, *option)
                                 for option in product(HISTORY, SIZES, [False, True]))
    table = pd.DataFrame(rows).sort_values("MAE")
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "lightgbm_tuning.csv", index=False)

    y = feats[feats["delivery_day"] >= first].dropna(subset=[TARGET, "price_lag_1d"])
    print(f"Validation {first:%d %b %Y} to {last:%d %b %Y}. Naive MAE: {mae(y[TARGET], y['price_lag_1d']):.2f}\n")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
