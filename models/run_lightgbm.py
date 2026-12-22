"""Walk-forward test of LightGBM over the test year, compared with the naive baselines.

Run from the project folder:   python -m models.run_lightgbm
"""
from functools import partial

import pandas as pd

from data.web import save
from evaluation.metrics import mase_scale, score_table
from evaluation.walk_forward import walk_forward
from features.build import TARGET, load_features
from models.lightgbm_model import LightGBMModel
from models.run_baselines import PREDICTIONS
from settings import CFG, REPORTS


def main():
    feats, e, c = load_features(), CFG["evaluation"], CFG["lightgbm"]
    forecasts = [pd.read_parquet(PREDICTIONS / f"{n}.parquet") for n in ("naive_yesterday", "naive_last_week")]
    for name, weather in (("lightgbm", False), ("lightgbm_weather", True)):
        print(f"Walking forward: {name} ...", flush=True)
        make = partial(LightGBMModel, weather=weather, name=name, **c["params"])
        f = walk_forward(make, feats, e["test_first_day"], e["test_last_day"], c["train_days"], c["refit_every"])
        save(f.to_frame(), PREDICTIONS / f"{name}.parquet")
        forecasts.append(f)
    forecasts = pd.concat(forecasts, axis=1)

    table = score_table(feats.loc[forecasts.index, TARGET], forecasts, mase_scale(feats))
    table.to_csv(REPORTS / "lightgbm_scores.csv")
    print("\n" + table.round(2).to_string())

    # Which inputs matter most? Shown for the last model of the test year.
    last = pd.Timestamp(e["test_last_day"])
    window = feats[(feats["delivery_day"] < last) & (feats["delivery_day"] >= last - pd.Timedelta(days=c["train_days"]))]
    top = LightGBMModel(**c["params"]).fit(window).importance()
    top.rename("share").to_csv(REPORTS / "lightgbm_importance.csv", index_label="feature")
    print("\nMost useful features (share of error reduction):\n" + top.head(8).map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
