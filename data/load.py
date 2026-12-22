"""Download, clean and join everything into one hourly UTC table.

Run from the project folder:   python -m data.load
"""
import sys

import pandas as pd

from data import calendar_gb, elexon, prices, quality, weather
from data.timeutils import MARKET, UK, cutoff_utc, delivery_hours
from data.web import save
from settings import CFG, HOURLY_FILE, REPORTS


def half_hours_to_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Average the two half-hours. An hour with only one of them stays missing."""
    g = df.groupby(df.index.floor("h"))
    return pd.DataFrame({"value": g["value"].mean(), "published": g["published"].max()})[g.size() == 2]


def fill_short_gaps(s: pd.Series, day: pd.Series, limit: int) -> pd.Series:
    """Interpolate inside-the-day gaps of up to `limit` hours. Longer gaps stay missing."""
    gap = s.isna()
    run = gap.groupby([(gap != gap.shift()).cumsum(), day]).transform("sum")
    inside = s.groupby(day, group_keys=False).transform(lambda x: x.interpolate(limit_area="inside"))
    return s.where(~(gap & (run <= limit)), inside)


def build(now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now("UTC")
    today = now.tz_convert(MARKET).tz_localize(None).normalize()
    tomorrow = today + pd.Timedelta(days=1)
    days = pd.date_range(CFG["dates"]["first_delivery_day"], tomorrow)
    if now < cutoff_utc(days[-1:])[0]:
        print(f"Note: it is before {CFG['market']['info_cutoff_local']} UK time, so tomorrow's inputs may still be updated.")

    df = pd.DataFrame(index=delivery_hours(days[0], days[-1]))
    print("Prices (NESO) ...", flush=True)
    df["price_gbp_mwh"] = prices.load().reindex(df.index)
    print("Demand forecasts (Elexon NDF) ...", flush=True)
    demand = half_hours_to_hours(elexon.load("NDF", days, now))
    print("Wind forecasts (Elexon WINDFOR) ...", flush=True)
    wind = elexon.load("WINDFOR", days, now)
    print("Weather forecasts (Open-Meteo) ...", flush=True)
    df = df.join(weather.load(days, now))
    for name, part in {"demand_fc": demand, "wind_fc": wind}.items():
        df[f"{name}_mw"] = part["value"].astype(float).reindex(df.index)
        df[f"{name}_published"] = part["published"].reindex(df.index)
    df = df.join(calendar_gb.build(df.index))

    for col in ["demand_fc_mw", "wind_fc_mw", *CFG["weather"]]:
        raw = df[col]
        df[col] = fill_short_gaps(raw, df["delivery_day"], CFG["cleaning"]["max_fill_hours"])
        df[f"{col}_filled"] = raw.isna() & df[col].notna()
    return df


def load_hourly() -> pd.DataFrame:
    """What the other modules call: read the finished table from disk."""
    if not HOURLY_FILE.exists():
        raise FileNotFoundError("Run `python -m data.load` first.")
    return pd.read_parquet(HOURLY_FILE)


def main() -> int:
    df = build()
    report = quality.check(df, pd.Timestamp(CFG["dates"]["weather_first_delivery_day"]))
    REPORTS.mkdir(exist_ok=True)
    report.to_csv(REPORTS / "data_quality.csv", index=False)
    print("\n" + report.to_string(index=False, justify="left"))
    if (report["result"] == "FAIL").any():
        print("\nA check FAILED, so the table was not saved.")
        return 1
    save(df, HOURLY_FILE)
    local = df.index.tz_convert(UK)
    print(f"\nSaved {len(df):,} hours, {local[0]:%d %b %Y %H:%M} to {local[-1]:%d %b %Y %H:%M} UK time -> {HOURLY_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
