"""N2EX GB day-ahead prices from the NESO data portal."""
import io

import pandas as pd

from data.web import get, save
from settings import CACHE, CFG

FILE = CACHE / "prices.parquet"


def parse(raw: pd.DataFrame) -> pd.Series:
    """Turn 'Date' + 'Delivery Period' ("22:00 - 23:00") into a UTC-indexed price series."""
    start = raw["Date"].astype(str) + " " + raw["Delivery Period"].str[:5]
    # NESO does not state the time zone. The data behaves as UTC: see DATA_DICTIONARY.md.
    ts = pd.DatetimeIndex(pd.to_datetime(start, format="%Y-%m-%d %H:%M"), name="ts_utc").tz_localize("UTC")
    s = pd.Series(pd.to_numeric(raw["Price"], errors="coerce").to_numpy(), index=ts, name="price_gbp_mwh")
    dup = s.index.duplicated(keep="last")
    if dup.any():
        print(f"  prices: dropped {dup.sum()} duplicate hours")
    return s[~dup].sort_index()


def merge(old: pd.Series, new: pd.Series) -> pd.Series:
    """Add new prices to our cache. NESO only keeps five years, so old hours must be kept."""
    both = old.dropna().index.intersection(new.dropna().index)
    changed = int((old[both] != new[both]).sum())
    if changed:
        print(f"  prices: NESO revised {changed} hours; using the new values")
    return new.combine_first(old).rename("price_gbp_mwh")


def load() -> pd.Series:
    src = CFG["sources"]
    info = get(f"{src['neso_api']}/resource_show", {"id": src["price_resource_id"]}).json()["result"]
    s = parse(pd.read_csv(io.BytesIO(get(info["url"], timeout=120).content)))
    if FILE.exists():
        s = merge(pd.read_parquet(FILE)["price_gbp_mwh"], s)
    save(s.to_frame(), FILE)
    return s
