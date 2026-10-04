"""Download and cache daily price data from Yahoo Finance."""
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"


def load_prices(tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Return {"Open": df, "Close": df}, each indexed by date with one column per ticker."""
    CACHE_DIR.mkdir(exist_ok=True)
    key = f"{'_'.join(sorted(tickers))}_{start}_{end or 'today'}.pkl"
    cache = CACHE_DIR / key
    if cache.exists() and end is not None:
        return pd.read_pickle(cache)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if raw.empty:
        raise ValueError(f"No data returned for {tickers}")
    missing = [t for t in tickers if raw["Close"][t].isna().all()]
    if missing:
        raise ValueError(f"Download failed for {missing}; check the symbols or retry")
    prices = {field: raw[field][tickers].dropna(how="any") for field in ("Open", "Close")}
    common = prices["Open"].index.intersection(prices["Close"].index)
    prices = {k: v.loc[common] for k, v in prices.items()}
    pd.to_pickle(prices, cache)
    return prices


def load_benchmark(ticker: str, start: str, end: str | None = None) -> pd.Series:
    """Total-return (dividends reinvested) closing prices for a single fund like VOO."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"bench_{ticker}_{start}_{end or 'today'}.pkl"
    if cache.exists() and end is not None:
        return pd.read_pickle(cache)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    s = raw["Close"].squeeze().dropna()
    if s.empty:
        raise ValueError(f"No data returned for benchmark {ticker}")
    pd.to_pickle(s, cache)
    return s
