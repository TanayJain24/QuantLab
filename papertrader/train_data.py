"""Train / test split used by the evolution engine. Anti-overfitting rule:

    Variants are generated and SELECTED using only TRAIN data (2020-01-01 .. 2023-12-31).
    TEST data (2024-01-01 .. latest) is touched exactly once, after the final generation,
    to report how the finalists hold up on years they were never chosen on.

Strategies can't see the future (audit.py proves it), so running them on data truncated at
TRAIN_END gives exactly the same 2020-2023 results as a full run, with no way to leak
2024+ prices into selection.
"""
import pandas as pd

from .data import CACHE_DIR, load_benchmark, load_prices
from .multi_options import load_market

DATA_START = "2018-01-01"   # warm-up history for moving averages etc.
TRAIN_START = "2020-01-01"
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"
BENCHMARK = "VOO"
RATE = "^IRX"

# Every ticker a stock-engine variant may trade (data is loaded for all of them).
STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "JNJ", "WMT"]
ETFS = ["SPY", "QQQ", "TLT", "IEF", "GLD", "DBC", "UUP", "EEM", "EFA", "VNQ", "AGG", "BIL"]
ALLOWED_TICKERS = STOCKS + ETFS


SNAPSHOT = CACHE_DIR / "snapshot_all.pkl"


def _snapshot():
    """Download everything once and reuse it, so parallel runs share identical data."""
    if SNAPSHOT.exists():
        return pd.read_pickle(SNAPSHOT)
    data = (load_prices(ALLOWED_TICKERS + [RATE], DATA_START, None),
            load_market(DATA_START, None),
            load_benchmark(BENCHMARK, DATA_START, None))
    CACHE_DIR.mkdir(exist_ok=True)
    pd.to_pickle(data, SNAPSHOT)
    return data


def load_all(end: str | None = None):
    """(stock prices dict, options market frame, VOO total-return series) up to `end` (None = latest).

    Delete data_cache/snapshot_all.pkl to pull fresh data."""
    prices, market, bench = _snapshot()
    if end is not None:
        prices = {k: v.loc[:end] for k, v in prices.items()}
        market = market.loc[:end]
        bench = bench.loc[:end]
    return prices, market, bench


def load_train():
    """Data truncated at TRAIN_END. Use this, and only this, for generating and selecting variants."""
    return load_all(TRAIN_END)


def risk_free(prices) -> pd.Series:
    """Annual T-bill rate as a decimal, indexed by date."""
    return prices["Close"][RATE] / 100
