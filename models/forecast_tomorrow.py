"""Forecast every hour of tomorrow with the main LightGBM model.

Run from the project folder:   python -m models.forecast_tomorrow
"""
import pandas as pd

from data.timeutils import UK
from features.build import TARGET, load_features
from models.lightgbm_model import LightGBMModel
from settings import CFG, REPORTS


def forecast_day(feats: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Train on the days BEFORE `day` only, then forecast it, exactly as in the test."""
    c = CFG["lightgbm"]
    train = feats[(feats["delivery_day"] < day) & (feats["delivery_day"] >= day - pd.Timedelta(days=c["train_days"]))]
    rows = feats[feats["delivery_day"] == day]
    return pd.DataFrame({
        "time_uk": rows.index.tz_convert(UK).tz_localize(None),
        "forecast": LightGBMModel(**c["params"]).fit(train).predict(rows).round(2),
        "same_hour_yesterday": rows["price_lag_1d"],
        "actual": rows[TARGET],                 # empty until the auction result is published
        "inputs_complete": rows[["demand_fc_mw", "wind_fc_mw", "price_lag_1d"]].notna().all(axis=1),
    }, index=rows.index)


def main():
    feats = load_features()
    day = feats["delivery_day"].max()
    out = forecast_day(feats, day)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "forecast_tomorrow.csv")
    print(f"Forecast for delivery day {day:%A %d %B %Y} (GBP/MWh)\n")
    print(out.drop(columns="inputs_complete").to_string(index=False))
    if not out["inputs_complete"].all():
        print("\nWarning: some demand, wind or price inputs are missing, so this forecast is less reliable.")


if __name__ == "__main__":
    main()
