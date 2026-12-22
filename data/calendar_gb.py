"""Calendar columns, based on the UK clock (people follow local time, not UTC)."""
import holidays
import pandas as pd

from data.timeutils import UK, delivery_day

SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def build(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(UK)
    # England & Wales bank holidays (about 90% of the GB population).
    bank = holidays.UnitedKingdom(subdiv="ENG", years=range(local[0].year, local[-1].year + 1))
    return pd.DataFrame({
        "delivery_day": delivery_day(index),
        "hour_local": local.hour,
        "weekday": local.weekday,          # 0 = Monday
        "month": local.month,
        "season": local.month.map(SEASON),
        "is_weekend": local.weekday >= 5,
        "is_holiday": [d in bank for d in local.date],
    }, index=index)
