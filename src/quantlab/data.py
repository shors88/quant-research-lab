"""Validated, fingerprinted local snapshots of adjusted daily Yahoo prices."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate(prices):
    if prices.empty or not {"Open", "Close"}.issubset(prices.columns):
        raise ValueError("Expected nonempty Open/Close prices")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.hasnans:
        raise ValueError("Expected valid session dates")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Session dates must be unique and sorted")
    values = prices[["Open", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and positive; missing data is not filled")


def load_prices(start, end, cache_dir="data/cache", refresh=False):
    """Start inclusive, end exclusive. Existing snapshots never require network."""
    import yfinance as yf

    request = {"ticker": "SPY", "start": start, "end": end,
               "auto_adjust": True, "interval": "1d", "schema": 1}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(cache_dir)
    path = directory / f"SPY-{key}.csv"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and not refresh:
        metadata = json.loads(meta_path.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("Cache checksum mismatch; use --refresh to replace it")
        prices = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    else:
        prices = yf.download("SPY", start=start, end=end, auto_adjust=True,
                             progress=False, threads=False, multi_level_index=False)
        if prices is None or prices.empty:
            raise RuntimeError("Yahoo returned no data. Check connectivity and dates; no synthetic fallback is used.")
        prices = prices[["Open", "Close"]].copy()
        prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
        prices.index.name = "Date"
        validate(prices)
        directory.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path, float_format="%.12g")
        metadata = {**request, "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    "yfinance_version": yf.__version__,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "rows": len(prices), "first_session": str(prices.index[0].date()),
                    "last_session": str(prices.index[-1].date())}
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
        # Identical numeric precision on the first run and all cache replays.
        prices = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    validate(prices)
    if (prices.index < pd.Timestamp(start)).any() or (prices.index >= pd.Timestamp(end)).any():
        raise ValueError("Prices outside requested interval")
    return prices, metadata
