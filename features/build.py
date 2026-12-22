"""Turn the hourly table into model features.

Run from the project folder:   python -m features.build

The rule: to forecast delivery day D we stand at 09:30 UK time on D-1. At that moment
we know every price up to the END of D-1 (set in the auction on D-2), but no price of D.
So all price features count back in whole DELIVERY DAYS, never in "last 24 hours".
"""
import sys

import numpy as np
import pandas as pd

from data.load import load_hourly
from data.web import save
from settings import PROCESSED, ROOT

FEATURES_FILE = PROCESSED / "features.parquet"
TARGET = "price_gbp_mwh"

PRICE_D1 = "D-2, about 10:00 (auction for D-1)"
FORECAST = "D-1, 09:30 (last version before our cutoff)"
WEATHER = "End of D-2 (forecast made 2 days ahead)"
ALWAYS = "Always known"

# name: (group, meaning, when it is known for delivery day D)
FEATURES = {
    "price_lag_1d": ("price", "Price at the same UK hour, 1 day before", PRICE_D1),
    "price_lag_2d": ("price", "Price at the same UK hour, 2 days before", "D-3, about 10:00"),
    "price_lag_7d": ("price", "Price at the same UK hour, 7 days before", "D-8, about 10:00"),
    "price_hour_mean_7d": ("price", "Mean price at this UK hour over D-7 to D-1", PRICE_D1),
    "price_d1_mean": ("price", "Mean price over all hours of D-1", PRICE_D1),
    "price_d1_min": ("price", "Lowest price of D-1", PRICE_D1),
    "price_d1_max": ("price", "Highest price of D-1", PRICE_D1),
    "price_d1_spread": ("price", "Highest minus lowest price of D-1", PRICE_D1),
    "price_d1_last": ("price", "Price in the last hour of D-1 (22:00-23:00 UK)", PRICE_D1),
    "price_mean_7d": ("price", "Mean of the daily mean prices over D-7 to D-1", PRICE_D1),
    "demand_fc_mw": ("forecast", "Forecast national demand", FORECAST),
    "wind_fc_mw": ("forecast", "Forecast wind output", FORECAST),
    "residual_demand_mw": ("forecast", "Demand minus wind: what other plants must supply", FORECAST),
    "residual_day_mean": ("forecast", "Mean residual demand over delivery day D", FORECAST),
    "residual_day_max": ("forecast", "Peak residual demand on delivery day D", FORECAST),
    "residual_change_1d": ("forecast", "Residual demand minus its forecast for the same hour of D-1", FORECAST),
    "temp_fc_c": ("weather", "Forecast temperature", WEATHER),
    "wind100_fc_kmh": ("weather", "Forecast wind speed at 100 m", WEATHER),
    "solar_fc_wm2": ("weather", "Forecast solar radiation", WEATHER),
    "hour_local": ("calendar", "Hour on the UK clock, 0-23", ALWAYS),
    "weekday": ("calendar", "0 = Monday ... 6 = Sunday", ALWAYS),
    "month": ("calendar", "Month, 1-12", ALWAYS),
    "is_weekend": ("calendar", "1 on Saturday and Sunday", ALWAYS),
    "is_holiday": ("calendar", "1 on England & Wales bank holidays", ALWAYS),
    "hour_sin": ("calendar", "Hour as a circle, so 23:00 is next to 00:00 (for SARIMAX)", ALWAYS),
    "hour_cos": ("calendar", "Second half of the hour circle", ALWAYS),
    "year_sin": ("calendar", "Day of year as a circle, so December is next to January", ALWAYS),
    "year_cos": ("calendar", "Second half of the year circle", ALWAYS),
}


def feature_names(*groups: str) -> list[str]:
    """Feature names in the given groups, or all of them if no group is given."""
    return [n for n, (g, _, _) in FEATURES.items() if not groups or g in groups]


def by_day_and_hour(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Reshape to one row per delivery day and one column per UK hour (always 24).

    Autumn clock change: 01:00 happens twice, so we take the mean.
    Spring clock change: 01:00 does not exist, so we use the mean of 00:00 and 02:00.
    """
    t = df.pivot_table(index="delivery_day", columns="hour_local", values=col, aggfunc="mean", dropna=False)
    t = t.reindex(index=pd.date_range(df["delivery_day"].min(), df["delivery_day"].max()), columns=range(24))
    hours = df.groupby("delivery_day").size().reindex(t.index)
    spring = hours == 23
    t.loc[spring, 1] = (t.loc[spring, 0] + t.loc[spring, 2]) / 2
    return t


def to_hourly(table: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Look up each row's (delivery day, UK hour) in a by_day_and_hour table."""
    rows = table.index.get_indexer(df["delivery_day"])
    return table.to_numpy()[rows, df["hour_local"].to_numpy()]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the target, delivery_day and every feature. Missing inputs stay missing."""
    out = pd.DataFrame(index=df.index)
    day = df["delivery_day"]

    # Prices: shift(k) moves whole delivery days, so D only ever sees D-k.
    price = by_day_and_hour(df, TARGET)
    for k in (1, 2, 7):
        out[f"price_lag_{k}d"] = to_hourly(price.shift(k), df)
    out["price_hour_mean_7d"] = to_hourly(price.shift(1).rolling(7, min_periods=5).mean(), df)

    # A day with any missing price gives no daily statistics, rather than misleading ones.
    whole = price.dropna()
    daily = pd.DataFrame({"mean": whole.mean(axis=1), "min": whole.min(axis=1), "max": whole.max(axis=1),
                          "last": whole[22]}).reindex(price.index)
    daily["spread"] = daily["max"] - daily["min"]
    for name in ("mean", "min", "max", "spread", "last"):
        out[f"price_d1_{name}"] = day.map(daily[name].shift(1))
    out["price_mean_7d"] = day.map(daily["mean"].shift(1).rolling(7, min_periods=5).mean())

    # Forecasts for D itself. All 24 hours are published before the cutoff.
    out["demand_fc_mw"] = df["demand_fc_mw"]
    out["wind_fc_mw"] = df["wind_fc_mw"]
    out["residual_demand_mw"] = df["demand_fc_mw"] - df["wind_fc_mw"]
    residual = by_day_and_hour(df.assign(residual=out["residual_demand_mw"]), "residual")
    out["residual_day_mean"] = day.map(residual.mean(axis=1, skipna=False))
    out["residual_day_max"] = day.map(residual.max(axis=1, skipna=False))
    out["residual_change_1d"] = out["residual_demand_mw"] - to_hourly(residual.shift(1), df)
    for col in feature_names("weather"):
        out[col] = df[col]

    for col in ("hour_local", "weekday", "month", "is_weekend", "is_holiday"):
        out[col] = df[col].astype(int)
    hour = 2 * np.pi * df["hour_local"] / 24
    year = 2 * np.pi * day.dt.dayofyear / 365.25
    out["hour_sin"], out["hour_cos"] = np.sin(hour), np.cos(hour)
    out["year_sin"], out["year_cos"] = np.sin(year), np.cos(year)

    return pd.concat([df[["delivery_day", TARGET]], out[feature_names()]], axis=1)


def load_features() -> pd.DataFrame:
    """What the model modules call: read the finished features from disk."""
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("Run `python -m features.build` first.")
    return pd.read_parquet(FEATURES_FILE)


def write_feature_list():
    """Write FEATURES.md from the FEATURES table above, so the two always agree."""
    lines = ["# Feature list", "",
             "Written by `python -m features.build`. D is the delivery day we forecast. "
             "The auction closes at 09:50 UK time on D-1 and our cutoff is 09:30.", "",
             "| Feature | Group | Meaning | Known at (UK time) |", "|---|---|---|---|"]
    lines += [f"| `{n}` | {g} | {m} | {k} |" for n, (g, m, k) in FEATURES.items()]
    (ROOT / "features" / "FEATURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    from features.leakage import find_leaks, sample_days
    df = load_hourly()
    days = sample_days(df)
    leaks = find_leaks(make_features, df, days)
    if leaks:
        print("LEAKAGE FOUND, nothing saved:")
        for name, where in leaks.items():
            print(f"  {name}: {len(where)} day(s), e.g. {where[0]:%Y-%m-%d}")
        return 1
    print(f"Leakage check passed: {len(FEATURES)} features on {len(days)} delivery days, clock changes included.")

    feats = make_features(df)
    feats = feats[feats["delivery_day"] >= feats["delivery_day"].min() + pd.Timedelta(days=7)]  # lags need 7 days
    save(feats, FEATURES_FILE)
    write_feature_list()
    table = pd.DataFrame({"group": [FEATURES[n][0] for n in feature_names()],
                          "missing": [f"{feats[n].isna().mean():.1%}" for n in feature_names()],
                          "min": feats[feature_names()].min().round(1).to_numpy(),
                          "max": feats[feature_names()].max().round(1).to_numpy()}, index=feature_names())
    print("\n" + table.to_string())
    print(f"\nSaved {len(feats):,} rows -> {FEATURES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
