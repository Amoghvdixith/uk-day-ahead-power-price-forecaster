"""Score the naive baselines on the test year.

Run from the project folder:   python -m models.run_baselines
"""
import pandas as pd

from data.web import save
from evaluation.metrics import mase_scale, score_table, test_rows
from features.build import TARGET, load_features
from models.naive import naive_last_week, naive_yesterday
from settings import CFG, PROCESSED, REPORTS

PREDICTIONS = PROCESSED / "predictions"


def main():
    feats = load_features()
    test = test_rows(feats)
    last = pd.Timestamp(CFG["evaluation"]["test_last_day"])
    if test.empty or test["delivery_day"].max() < last:
        raise SystemExit(f"Data stops before the test period ends ({last:%Y-%m-%d}). Update data and features first.")

    # Naive models do not learn, so one pass equals a day-by-day walk-forward.
    models = [naive_yesterday(), naive_last_week()]
    forecasts = pd.concat([m.predict(test) for m in models], axis=1)
    for name in forecasts:
        save(forecasts[[name]], PREDICTIONS / f"{name}.parquet")

    scale = mase_scale(feats)
    table = score_table(test[TARGET], forecasts, scale)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "baseline_scores.csv")

    y = test[TARGET]
    print(f"Test period: {test['delivery_day'].min():%d %b %Y} to {last:%d %b %Y} "
          f"({len(test):,} hours, {y.isna().sum()} without a price)")
    print(f"Test prices: mean {y.mean():.1f}, median {y.median():.1f}, min {y.min():.1f}, max {y.max():.1f} GBP/MWh")
    print(f"Fallback lag used: {test['price_lag_1d'].isna().sum()} h (yesterday), {test['price_lag_7d'].isna().sum()} h (last week)")
    print(f"MASE scale (naive MAE in the year before): {scale:.2f} GBP/MWh\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
