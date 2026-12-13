"""Option-chain snapshots: download, fingerprint, parse, and a synthetic chain for offline tests.

A snapshot is one moment's quotes for every listed contract on an underlying. The research source
is CBOE's free delayed-quotes feed, which carries the closing bid and ask after the close (Yahoo
often blanks quotes outside trading hours). Raw vendor files stay in the ignored local cache next
to a SHA-256 fingerprint, like the price snapshots in ``data.py``; only derived results are
published.
"""
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .volsurface import SVI, black_price

NEW_YORK = ZoneInfo("America/New_York")
EXPIRY_CLOSE = time(16, 0)  # SPY and SPX PM-settled options stop trading at the 4 p.m. ET close
CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
OCC = re.compile(r"^(?P<root>[A-Z]+?)(?P<date>\d{6})(?P<kind>[CP])(?P<strike>\d{8})$")
COLUMNS = ["expiry", "kind", "strike", "bid", "ask", "last", "volume", "open_interest"]


@dataclass
class Snapshot:
    underlying: str
    spot: float
    asof: datetime  # timezone-aware
    quotes: pd.DataFrame
    source: str
    metadata: dict = field(default_factory=dict)

    def maturity(self, expiry):
        """Year fraction (ACT/365 calendar time) from the quote time to the expiry close."""
        close = datetime.combine(expiry, EXPIRY_CLOSE, tzinfo=NEW_YORK)
        return (close - self.asof).total_seconds() / (365 * 86400)

    def summary(self):
        q = self.quotes
        return {"underlying": self.underlying, "spot": self.spot, "asof": self.asof.isoformat(),
                "source": self.source, "contracts": int(len(q)), "expiries": int(q["expiry"].nunique()),
                "two_sided_quotes": int(((q["bid"] > 0) & (q["ask"] >= q["bid"])).sum())} | self.metadata


def parse_occ(symbol):
    """'SPY261218C00600000' -> ('SPY', date(2026, 12, 18), 'call', 600.0)."""
    match = OCC.match(symbol.replace(" ", ""))
    if not match:
        raise ValueError(f"Not an OCC option symbol: {symbol!r}")
    expiry = datetime.strptime(match["date"], "%y%m%d").date()
    kind = "call" if match["kind"] == "C" else "put"
    return match["root"], expiry, kind, int(match["strike"]) / 1000


def _validated(quotes):
    quotes = quotes[COLUMNS].copy()
    for column in ["strike", "bid", "ask", "last", "volume", "open_interest"]:
        quotes[column] = pd.to_numeric(quotes[column], errors="coerce")
    quotes = quotes[np.isfinite(quotes["strike"]) & (quotes["strike"] > 0)]
    if quotes.empty:
        raise ValueError("Snapshot has no option quotes")
    if quotes.duplicated(["expiry", "kind", "strike"]).any():
        raise ValueError("Duplicate contracts in snapshot")
    return quotes.sort_values(["expiry", "kind", "strike"], ignore_index=True)


def parse_cboe(raw):
    """Parse the CBOE delayed-quotes JSON. Its timestamp is New York local time."""
    data = raw["data"]
    rows = []
    for entry in data["options"]:
        root, expiry, kind, strike = parse_occ(entry["option"])
        rows.append({"expiry": expiry, "kind": kind, "strike": strike, "bid": entry.get("bid"),
                     "ask": entry.get("ask"), "last": entry.get("last_trade_price"),
                     "volume": entry.get("volume"), "open_interest": entry.get("open_interest")})
    asof = datetime.strptime(raw["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=NEW_YORK)
    spot = float(data.get("current_price") or data["close"])
    underlying = data.get("symbol", root).lstrip("_^")
    source = "synthetic (CBOE format)" if "synthetic" in raw else "cboe-delayed-quotes"
    return Snapshot(underlying, spot, asof, _validated(pd.DataFrame(rows)), source)


def parse_yahoo(frame, meta):
    """Parse a concatenated yfinance ``option_chain`` table (columns ``expiry`` and ``kind`` added).

    Yahoo does not stamp the quotes themselves. Unless the sidecar gives ``asof``, the quote time
    is taken as the 4 p.m. New York close of the latest session with a trade in the chain: a
    snapshot taken after hours or over a weekend holds that session's closing quotes, and using
    the download time instead would understate every maturity by the days the market was shut.
    """
    quotes = pd.DataFrame({
        "expiry": pd.to_datetime(frame["expiry"]).dt.date, "kind": frame["kind"].str.rstrip("s"),
        "strike": frame["strike"], "bid": frame["bid"], "ask": frame["ask"], "last": frame["lastPrice"],
        "volume": frame["volume"], "open_interest": frame["openInterest"]})
    if meta.get("asof"):
        asof = datetime.fromisoformat(meta["asof"])
        inferred = False
    else:
        last_trade = pd.to_datetime(frame["lastTradeDate"], utc=True).max().tz_convert(NEW_YORK)
        close = datetime.combine(last_trade.date(), EXPIRY_CLOSE, tzinfo=NEW_YORK)
        downloaded = meta.get("utc_time") or meta.get("downloaded_at")
        if downloaded:
            close = min(max(close, last_trade.to_pydatetime()),
                        datetime.fromisoformat(downloaded.replace("Z", "+00:00")).astimezone(NEW_YORK))
        asof, inferred = close, True
    snapshot = Snapshot(meta.get("underlying", "SPY"), float(meta["spot"]), asof, _validated(quotes), "yahoo")
    snapshot.metadata["asof_inferred_from_last_trade"] = inferred
    return snapshot


def fetch_yahoo(symbol="SPY", cache_dir="data/cache/options", max_days=400):
    """Download every expiry within ``max_days`` from Yahoo via yfinance. Requires network."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    today = datetime.now(NEW_YORK).date()
    frames = []
    for expiry in ticker.options:
        if (date.fromisoformat(expiry) - today).days > max_days:
            continue
        chain = ticker.option_chain(expiry)
        frames += [chain.calls.assign(expiry=expiry, kind="call"), chain.puts.assign(expiry=expiry, kind="put")]
    if not frames:
        raise RuntimeError("Yahoo returned no option chain")
    now = datetime.now(timezone.utc)
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{symbol}-yahoo-{now:%Y%m%dT%H%M%S}.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    meta = {"underlying": symbol, "spot": float(ticker.fast_info["lastPrice"]), "utc_time": now.isoformat(),
            "yfinance_version": yf.__version__}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    path.with_suffix(".meta.json").write_text(json.dumps({"sha256": _fingerprint(path)}, indent=2) + "\n")
    return path


def _fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch_cboe(symbol="SPY", cache_dir="data/cache/options"):
    """Download a raw snapshot to the cache with a fingerprint sidecar. Requires network."""
    from urllib.request import Request, urlopen

    request = Request(CBOE_URL.format(symbol=symbol), headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response:
        body = response.read()
    raw = json.loads(body)
    snapshot = parse_cboe(raw)
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = snapshot.asof.strftime("%Y%m%dT%H%M%S")
    path = directory / f"{symbol.lstrip('_')}-cboe-{stamp}.json"
    path.write_bytes(body)
    meta = {"source": CBOE_URL.format(symbol=symbol), "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "sha256": _fingerprint(path), "quote_time": snapshot.asof.isoformat(), "contracts": len(snapshot.quotes)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def load_snapshot(path):
    """Load a cached snapshot (CBOE JSON, or Yahoo CSV with a JSON sidecar). If a fingerprint
    sidecar exists it must match, so a published report can be traced to its exact input."""
    path = Path(path)
    sidecar = path.with_suffix(".meta.json")
    metadata = {"file": path.name, "sha256": _fingerprint(path)}
    if sidecar.exists():
        expected = json.loads(sidecar.read_text())["sha256"]
        if expected != metadata["sha256"]:
            raise ValueError(f"Snapshot checksum mismatch for {path}")
    if path.suffix == ".json":
        snapshot = parse_cboe(json.loads(path.read_text()))
    elif path.suffix == ".csv":
        snapshot = parse_yahoo(pd.read_csv(path), json.loads(path.with_suffix(".json").read_text()))
    else:
        raise ValueError(f"Unknown snapshot format: {path}")
    snapshot.metadata.update(metadata)
    return snapshot


def latest_snapshot(cache_dir="data/cache/options", symbol="SPY"):
    directory = Path(cache_dir)
    candidates = [p for p in [*directory.glob(f"{symbol}-cboe-*.json"), *directory.glob(f"{symbol}-yahoo-*.csv")]
                  if not p.name.endswith(".meta.json")]
    if not candidates:
        raise FileNotFoundError(f"No {symbol} snapshot in {cache_dir}; run `quantlab-surface fetch` first")
    return max(candidates, key=lambda p: p.stat().st_mtime)


# ---------------------------------------------------------------------------------------------
# Synthetic chain with a known answer, for offline tests. Never used as research data.

SYNTHETIC_ASOF = datetime(2026, 1, 9, 16, 15, tzinfo=NEW_YORK)


def synthetic_surface(maturity, rho=-0.7, eta=1.0, gamma=0.5):
    """An equity-like surface free of static arbitrage by construction: an SSVI slice (Gatheral and
    Jacquier 2014) with power-law curvature phi = eta / (theta^gamma (1 + theta)^(1 - gamma)),
    which satisfies their no-arbitrage conditions because eta (1 + |rho|) <= 2. Returned in raw
    SVI form; ATM variance theta grows with T and the skew flattens with maturity."""
    theta = (0.16**2 + 0.02 * maturity) * maturity
    phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
    return SVI(theta / 2 * (1 - rho**2), theta * phi / 2, rho, -rho / phi, math.sqrt(1 - rho**2) / phi)


def synthetic_cboe(spot=600.0, rate=0.04, dividend=0.012, expiries_days=(14, 28, 63, 91, 182, 364),
                   strike_step=5.0, tick=0.01, seed=0, asof=SYNTHETIC_ASOF, american_put_premium=0.0):
    """CBOE-format JSON whose quotes are European prices from ``synthetic_surface`` with a
    realistic bid-ask spread, so the full pipeline has a known answer. ``american_put_premium``
    adds a stylized early-exercise premium, that fraction of K (1 - D) times moneyness, to
    in-the-money puts, mimicking how American puts distort put-call parity."""
    rng = np.random.default_rng(seed)
    options = []
    for days in expiries_days:
        expiry = (asof + timedelta(days=days)).date()
        maturity = (datetime.combine(expiry, EXPIRY_CLOSE, tzinfo=NEW_YORK) - asof).total_seconds() / (365 * 86400)
        forward = spot * math.exp((rate - dividend) * maturity)
        discount = math.exp(-rate * maturity)
        svi = synthetic_surface(maturity)
        width = 4 * math.sqrt(svi.w(0.0))
        for strike in np.arange(strike_step * round(forward * math.exp(-width) / strike_step),
                                forward * math.exp(0.6 * width), strike_step):
            k = math.log(strike / forward)
            vol = float(svi.vol(k, maturity))
            for kind, letter in (("call", "C"), ("put", "P")):
                price = float(black_price(forward, discount, strike, maturity, vol, kind))
                if kind == "put" and strike > forward:
                    price += american_put_premium * strike * (1 - discount) * min(strike / forward - 1, 1) * 10
                half = max(0.5 * tick, 0.02 * price, 0.02) * (1 + 0.5 * rng.random())
                bid = math.floor((price - half) / tick) * tick
                ask = math.ceil((price + half) / tick) * tick
                options.append({"option": f"SPY{expiry:%y%m%d}{letter}{round(strike * 1000):08d}",
                                "bid": round(max(bid, 0.0), 2), "ask": round(ask, 2),
                                "last_trade_price": round(price, 2), "volume": int(rng.integers(0, 5000)),
                                "open_interest": int(rng.integers(0, 50000))})
    return {"timestamp": asof.strftime("%Y-%m-%d %H:%M:%S"),
            "data": {"symbol": "SPY", "current_price": spot, "close": spot, "options": options},
            "synthetic": {"rate": rate, "dividend": dividend, "seed": seed}}
