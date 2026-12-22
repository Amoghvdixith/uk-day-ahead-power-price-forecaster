"""Small helpers for downloading and caching."""
import threading
import time

import pandas as pd
import requests

_local = threading.local()


def _session():
    """One reusable connection per thread: much faster than reconnecting each time."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def get(url, params=None, timeout=60, tries=5):
    """GET with retries. Bad requests (4xx) fail at once; busy servers are retried."""
    for attempt in range(1, tries + 1):
        try:
            r = _session().get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as err:
            problem, wait = type(err).__name__, 2 ** attempt
        else:
            if r.ok:
                return r
            if r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"{url} refused the request ({r.status_code}): {r.text[:300]}")
            # 429 = too many requests: the free weather limit resets each minute.
            problem, wait = f"HTTP {r.status_code}", 61 if r.status_code == 429 else 2 ** attempt
        if attempt < tries:
            print(f"  {problem}, retrying in {wait}s ...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{url} failed after {tries} tries (last problem: {problem})")


def save(df: pd.DataFrame, path):
    """Write parquet safely: a crash half-way cannot leave a broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)
