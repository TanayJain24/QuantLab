"""Lab data: ETFs, volatility indexes, T-bill rate and the benchmark, from 2000 to the latest close.

Prices keep NaN before a fund existed; engine.py only lets a strategy see or trade a ticker once it has
ELIGIBLE_AFTER days of history on that date (point-in-time universe, no hindsight about which funds exist).
"""
import time

import numpy as np
import pandas as pd
import yfinance as yf

from .config import CACHE, DATA_START, ETFS, RATE, TRAIN, VOL_INDEXES

SNAPSHOT = CACHE / "lab_snapshot.pkl"


def _download(tickers, auto_adjust, tries=4):
    for k in range(tries):
        try:
            d = yf.download(tickers, start=DATA_START, auto_adjust=auto_adjust, progress=False, threads=False)
            if not d.empty:
                return d
        except Exception:  # yfinance cache lock etc.
            pass
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"download failed for {tickers}")


def refresh() -> dict:
    """Download everything again (used by the daily forward run). Returns the snapshot dict."""
    adj = _download(ETFS + ["VOO"], auto_adjust=True)
    raw = _download(["SPY", "QQQ"] + VOL_INDEXES + [RATE], auto_adjust=False)
    prices = {"Open": adj["Open"][ETFS].copy(), "Close": adj["Close"][ETFS].copy()}
    prices["Close"][RATE] = raw["Close"][RATE].ffill()
    prices["Open"][RATE] = prices["Close"][RATE]
    idx = prices["Close"]["SPY"].dropna().index
    prices = {k: v.reindex(idx) for k, v in prices.items()}

    # Benchmark: VOO total return, spliced onto SPY total return before VOO existed (same S&P 500 index).
    spy, voo = adj["Close"]["SPY"].reindex(idx), adj["Close"]["VOO"].reindex(idx)
    first = voo.first_valid_index()
    bench = spy.copy()
    bench.loc[first:] = voo.loc[first:] * (spy.loc[first] / voo.loc[first])
    bench = bench.ffill().rename("VOO")

    # Options inputs: raw (unadjusted) closes for strikes, vol indexes for pricing.
    vix, vix9d = raw["Close"]["^VIX"].reindex(idx).ffill(), raw["Close"]["^VIX9D"].reindex(idx)
    train_ratio = (vix9d / vix).loc[:TRAIN[1]].median()  # VIX9D starts 2011: proxy it before then
    vix9d_filled = vix9d.fillna(vix * train_ratio)
    rate = prices["Close"][RATE] / 100
    spy_vix = pd.DataFrame({"spy": raw["Close"]["SPY"].reindex(idx), "spy_tr": spy, "vix9d": vix9d_filled,
                            "vix": vix, "rate": rate}).dropna()
    market = pd.DataFrame({"SPY": raw["Close"]["SPY"].reindex(idx), "SPY_vol": vix,
                           "QQQ": raw["Close"]["QQQ"].reindex(idx), "QQQ_vol": raw["Close"]["^VXN"].reindex(idx),
                           "rate": rate}).dropna()
    snap = {"prices": prices, "bench": bench, "spy_vix": spy_vix, "market": market,
            "vix9d_proxy_ratio": float(train_ratio), "asof": str(idx[-1].date())}
    CACHE.mkdir(exist_ok=True)
    pd.to_pickle(snap, SNAPSHOT)
    return snap


def load(end: str | None = None, refresh_if_missing: bool = True) -> dict:
    """The snapshot, optionally cut at `end` (inclusive). Cutting is how splits stay sealed."""
    snap = pd.read_pickle(SNAPSHOT) if SNAPSHOT.exists() else (refresh() if refresh_if_missing else None)
    if end is None:
        return snap
    cut = dict(snap)
    cut["prices"] = {k: v.loc[:end] for k, v in snap["prices"].items()}
    for k in ("bench", "spy_vix", "market"):
        cut[k] = snap[k].loc[:end]
    return cut


def risk_free(prices) -> pd.Series:
    return prices["Close"][RATE] / 100


def first_valid(prices) -> dict:
    return {t: prices["Close"][t].first_valid_index() for t in prices["Close"].columns}


def eligible_mask(prices, min_days: int) -> pd.DataFrame:
    """True where a ticker has at least `min_days` of price history on that date."""
    have = prices["Close"].notna().cumsum()
    return (have >= min_days) & prices["Close"].notna()


def annual_returns(eq: pd.Series) -> dict:
    return {str(y): float(g.iloc[-1] / g.iloc[0] - 1) for y, g in eq.groupby(eq.index.year) if len(g) > 1}


def sharpe(eq: pd.Series, rf: pd.Series) -> float:
    r = eq.pct_change().dropna()
    if len(r) < 20 or r.std() * np.sqrt(252) < 0.005:
        return 0.0
    ex = r - rf.reindex(r.index).ffill().shift(1).fillna(0) / 252
    return float(ex.mean() / r.std() * np.sqrt(252))
