"""Time rules for the GB day-ahead market.

* Every timestamp in the project is the START of an hour, in UTC.
* An N2EX delivery day runs 23:00-23:00 UK time. That is midnight to midnight in
  Paris, so we read the delivery day off the Paris clock.
* Clock-change days have 23 or 25 hours (46 or 50 half-hour settlement periods).
"""
import pandas as pd

from settings import CFG

UK = "Europe/London"
MARKET = "Europe/Paris"


def delivery_day(ts_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Delivery day (a plain date) that each UTC timestamp belongs to."""
    return ts_utc.tz_convert(MARKET).tz_localize(None).normalize()


def delivery_hours(first_day, last_day) -> pd.DatetimeIndex:
    """All UTC hours in delivery days first_day..last_day (both included)."""
    start = pd.Timestamp(first_day).tz_localize(MARKET)
    end = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).tz_localize(MARKET)
    return pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                         freq="h", inclusive="left", name="ts_utc")


def cutoff_utc(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Latest moment we may use data for each delivery day: 09:30 UK time the day before."""
    hours, minutes = map(int, CFG["market"]["info_cutoff_local"].split(":"))
    # Build the clock time first, then attach the time zone, so BST is handled correctly.
    local = pd.DatetimeIndex(days) - pd.Timedelta(days=1) + pd.Timedelta(hours=hours, minutes=minutes)
    return local.tz_localize(UK).tz_convert("UTC")


def settlement_to_utc(dates, periods) -> pd.DatetimeIndex:
    """Turn settlement date + period (1..46/48/50) into the UTC start time.

    We count half-hours in UTC from UK midnight, which stays right on clock-change days.
    """
    midnight = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(UK).tz_convert("UTC")
    return midnight + pd.to_timedelta((pd.Series(periods).to_numpy() - 1) * 30, unit="min")
