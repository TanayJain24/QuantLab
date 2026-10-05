"""Shared helpers for lab strategies. `closes` passed to decide() holds only the tickers that are
tradable today (point-in-time) plus the T-bill rate column, and ends at today's close."""
import numpy as np
import pandas as pd

from ...strategies import Strategy
from ..config import RATE

BASKETS = {
    "spy": ["SPY"],
    "sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
    "gtaa5": ["SPY", "EFA", "IEF", "DBC", "VNQ"],
    "multi8": ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP", "EEM", "EFA"],
    "all": ["SPY", "QQQ", "IWM", "MDY", "EFA", "EEM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV",
            "XLY", "TLT", "IEF", "LQD", "TIP", "GLD", "DBC", "VNQ", "UUP"],
    "macro7": ["SPY", "QQQ", "TLT", "GLD", "UUP", "DBC", "EEM"],
}


class LabStrategy(Strategy):
    family = "Lab"

    def tradable(self, closes: pd.DataFrame, tickers=None) -> list[str]:
        return [t for t in (tickers or self.universe) if t in closes.columns]

    @staticmethod
    def tbill(closes: pd.DataFrame) -> float:
        r = closes[RATE].iloc[-1] if RATE in closes.columns else 0.0
        return 0.0 if r is None or np.isnan(r) else float(r) / 100


def momentum(c: pd.DataFrame, lookback: int, skip: int = 0) -> pd.Series:
    end = len(c) - 1 - skip
    if end - lookback < 0:
        return pd.Series(dtype=float)
    return (c.iloc[end] / c.iloc[end - lookback] - 1).dropna()


def inv_vol_weights(c: pd.DataFrame, picks, window: int = 63, scale: float = 1.0) -> dict:
    vol = c[list(picks)].iloc[-window - 1:].pct_change().std()
    inv = (1 / vol.replace(0, np.nan)).dropna()
    return {t: float(scale * v / inv.sum()) for t, v in inv.items()} if len(inv) else {}


def equal(picks, scale: float = 1.0) -> dict:
    picks = list(picks)
    return {t: scale / len(picks) for t in picks} if picks else {}
